"""MoE head theo example; router top-k (mặc định, giữ phép tính hiện hành) hoặc ReLU (D035)."""
from typing import Any
import torch
from torch import nn
from src.models.heads.router import ReLURouter, TopKRouter, dense_gates

ROUTER_SELECTIONS = {"top_k", "relu"}
PROJECTION_SCOPES = {"none", "moe", "router"}
PROJECTION_ACTIVATIONS = {"tanh", "gelu", "relu", "none"}


def build_input_projection(input_dim: int, activation: str, dropout: float) -> nn.Module:
    """Projection sau pooling (D037): Linear(d, d) -> activation -> dropout.

    Tanh mặc định, giống dense layer trong head phân lớp chuẩn của RoBERTa/XLM-R.
    """
    if activation not in PROJECTION_ACTIVATIONS:
        raise ValueError(f"projection activation must be one of {sorted(PROJECTION_ACTIVATIONS)}")
    layers = [nn.Linear(input_dim, input_dim)]
    if activation != "none":
        layers.append({"tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU}[activation]())
    layers.append(nn.Dropout(float(dropout)))
    return nn.Sequential(*layers)

class MoEExpert(nn.Module):
    """Expert MLP hai layer: Linear -> activation -> dropout -> Linear."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.activation_name = activation.lower()

        if self.activation_name == "gelu":
            act_module = nn.GELU()
        elif self.activation_name == "relu":
            act_module = nn.ReLU()
        elif self.activation_name == "silu":
            act_module = nn.SiLU()
        else:
            raise ValueError(
                f"Unsupported activation '{activation}'. Supported activations: 'gelu', 'relu', 'silu'."
            )

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            act_module,
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoEHead(nn.Module):
    """Routing head của Classifier-MoE.

    1. Router nhận representation h và tính routing score của expert.
    2. Top-k chọn k expert cho mỗi example; ReLU bật mọi expert có gate dương (số lượng thay đổi).
    3. Phân phối example tới N expert MLP hai layer độc lập.
    4. Kết hợp output được chọn bằng gate: top-k dùng weight đã chuẩn hóa (mặc định) hoặc xác suất
       softmax (``normalize_weights=False``, kiểu Switch); ReLU dùng gate không chuẩn hóa.
    5. Có thể kết hợp thêm shared expert và/hoặc residual connection.
    6. Đưa representation kết hợp vào linear classification layer cuối.
    7. Tính auxiliary loss: load-balancing (top-k) hoặc L1 có cân bằng tải chưa nhân hệ số (ReLU).

    Projection tùy chọn (D037) đặt trước bước 1: ``projection_scope="moe"`` đưa h' = dropout(act(W h))
    vào router, expert, shared expert và residual; ``"router"`` chỉ đưa h' vào router, expert vẫn nhận h.
    ``"none"`` (mặc định) không tạo tham số mới, giữ nguyên hành vi trước D037.
    ``projection_input_dropout`` (D038, mặc định 0) thêm dropout trên h trước Linear như
    ``dropout → Linear → tanh → dropout`` của head gốc; không có tham số, chỉ áp dụng cho nhánh projection
    (nhánh expert của phạm vi ``router`` vẫn nhận h không dropout).

    ``aux`` luôn có ``gates`` [B, E] và ``active_mask`` [B, E]. Top-k giữ thêm ``probabilities``,
    ``top_indices``, ``routing_weights`` như trước D035. ReLU trả ``probabilities`` là gate đã
    chuẩn hóa theo hàng (hàng không có expert nào bằng 0), cùng ``l1_loss``, ``sparsity``,
    ``zero_active_fraction`` và ``fallback_mask``.
    """

    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        num_experts: int = 4,
        top_k: int | None = 2,
        expert_hidden_dim: int = 512,
        dropout: float = 0.1,
        shared_expert: bool = False,
        use_residual: bool = False,
        activation: str = "gelu",
        classifier_dropout: float = 0.0,
        router_selection: str = "top_k",
        normalize_weights: bool = True,
        target_sparsity: float | None = None,
        zero_fallback: str = "none",
        projection_scope: str = "none",
        projection_activation: str = "tanh",
        projection_dropout: float = 0.1,
        projection_input_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_labels = int(num_labels)
        self.num_experts = int(num_experts)
        self.top_k = None if top_k is None else int(top_k)
        self.expert_hidden_dim = int(expert_hidden_dim)
        self.dropout_rate = float(dropout)
        self.use_shared_expert = bool(shared_expert)
        self.use_residual = bool(use_residual)
        self.activation = str(activation).lower()
        self.classifier_dropout = nn.Dropout(float(classifier_dropout))

        if self.num_experts < 1:
            raise ValueError("num_experts must be at least 1")
        self.projection_scope = str(projection_scope)
        if self.projection_scope not in PROJECTION_SCOPES:
            raise ValueError(f"projection scope must be one of {sorted(PROJECTION_SCOPES)}")
        self.router_selection = str(router_selection)
        if self.router_selection not in ROUTER_SELECTIONS:
            raise ValueError(f"router selection must be one of {sorted(ROUTER_SELECTIONS)}")
        if self.router_selection == "top_k":
            if self.top_k is None or self.top_k < 1 or self.top_k > self.num_experts:
                raise ValueError(f"top_k ({self.top_k}) must be between 1 and num_experts ({self.num_experts})")
            self.router = TopKRouter(self.input_dim, self.num_experts, self.top_k,
                                     normalize_weights=normalize_weights)
        else:
            self.top_k = None
            if target_sparsity is None:
                raise ValueError("ReLU router requires router.target_sparsity")
            self.router = ReLURouter(self.input_dim, self.num_experts, target_sparsity,
                                     zero_fallback=zero_fallback)
        self.experts = nn.ModuleList(
            [
                MoEExpert(
                    input_dim=self.input_dim,
                    hidden_dim=self.expert_hidden_dim,
                    dropout=self.dropout_rate,
                    activation=self.activation,
                )
                for _ in range(self.num_experts)
            ]
        )

        if self.use_shared_expert:
            self.shared_expert = MoEExpert(
                input_dim=self.input_dim,
                hidden_dim=self.expert_hidden_dim,
                dropout=self.dropout_rate,
                activation=self.activation,
            )
        else:
            self.shared_expert = None

        self.classifier = nn.Linear(self.input_dim, self.num_labels)
        # Tạo sau mọi module cũ: cùng seed thì router/expert/classifier khởi tạo giống hệt khi không có projection.
        self.input_projection = (None if self.projection_scope == "none" else
                                 build_input_projection(self.input_dim, str(projection_activation).lower(),
                                                        projection_dropout))
        projection_input_dropout = float(projection_input_dropout)
        if not 0.0 <= projection_input_dropout < 1.0:
            raise ValueError("projection input_dropout must be in [0, 1)")
        if projection_input_dropout > 0 and self.input_projection is None:
            raise ValueError("projection input_dropout requires projection scope moe or router")
        # Dropout không có tham số nên không đổi state_dict; None khi tắt để giữ nguyên hành vi D037.
        self.projection_input_dropout = (nn.Dropout(projection_input_dropout)
                                         if projection_input_dropout > 0 else None)
        self.last_routing_info: dict[str, Any] = {}

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        """Thực hiện forward pass qua Classifier-MoE head.

        Args:
            h: Pooled representation tensor có shape (batch_size, input_dim).

        Returns:
            logits: Classification logits có shape (batch_size, num_labels).
            aux: Dictionary chứa auxiliary loss và routing metric.
        """
        router_input, h = self._project(h)
        if self.router_selection == "relu":
            return self._forward_relu(router_input, h)
        weights, top_indices, probabilities = self.router(router_input)

        moe_output = torch.zeros_like(h)
        for expert_id, expert in enumerate(self.experts):
            expert_mask = (top_indices == expert_id)
            if not expert_mask.any():
                continue
            sample_indices, choice_indices = expert_mask.nonzero(as_tuple=True)
            expert_out = expert(h[sample_indices])
            expert_weight = weights[sample_indices, choice_indices].unsqueeze(-1)
            # fp16 autocast: weight (softmax) là fp32, expert_out là fp16 -> tích là fp32. Khi projection đặt
            # trước expert, h (và moe_output) là fp16 nên index_add_ cần ép kiểu; cùng kiểu thì .to là no-op.
            moe_output.index_add_(0, sample_indices, (expert_out * expert_weight).to(moe_output.dtype))

        logits = self._classify(h, moe_output)
        balance_loss = self.router.load_balance_loss(probabilities, top_indices)
        gates = dense_gates(weights, top_indices, self.num_experts)
        active_mask = torch.zeros_like(gates, dtype=torch.bool).scatter(1, top_indices, True)

        self.last_routing_info = {
            "balance_loss": balance_loss.detach(),
            "probabilities": probabilities.detach(),
            "top_indices": top_indices.detach(),
        }

        aux = {
            "balance_loss": balance_loss,
            "probabilities": probabilities,
            "top_indices": top_indices,
            "routing_weights": weights,
            "gates": gates,
            "active_mask": active_mask,
        }
        return logits, aux

    def _project(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Trả (input của router, input của expert/shared/residual)."""
        if self.input_projection is None:
            return h, h
        projected = self.input_projection(h if self.projection_input_dropout is None
                                          else self.projection_input_dropout(h))
        return (projected, projected) if self.projection_scope == "moe" else (projected, h)

    def _classify(self, h: torch.Tensor, moe_output: torch.Tensor) -> torch.Tensor:
        if self.shared_expert is not None:
            moe_output = moe_output + self.shared_expert(h)
        combined = h + moe_output if self.use_residual else moe_output
        return self.classifier(self.classifier_dropout(combined))

    def _forward_relu(self, router_input: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        gates, raw_gates, active_mask, fallback = self.router(router_input)
        moe_output = torch.zeros_like(h)
        for expert_id, expert in enumerate(self.experts):
            sample_indices = active_mask[:, expert_id].nonzero(as_tuple=True)[0]
            if sample_indices.numel() == 0:
                continue
            expert_out = expert(h[sample_indices])
            expert_weight = gates[sample_indices, expert_id].unsqueeze(-1).to(expert_out.dtype)
            moe_output.index_add_(0, sample_indices, (expert_out * expert_weight).to(moe_output.dtype))

        logits = self._classify(h, moe_output)
        l1_loss = self.router.l1_loss(raw_gates)
        raw_active = raw_gates > 0
        sparsity = 1.0 - raw_active.float().mean()
        zero_active = (~raw_active.any(dim=-1)).float().mean()
        totals = gates.float().sum(dim=-1, keepdim=True)
        shares = torch.where(totals > 0, gates.float() / totals.clamp_min(1e-12), torch.zeros_like(totals))

        self.last_routing_info = {
            "l1_loss": l1_loss.detach(),
            "gates": gates.detach(),
            "sparsity": sparsity.detach(),
        }
        aux = {
            "balance_loss": l1_loss.new_zeros(()),
            "l1_loss": l1_loss,
            "sparsity": sparsity.detach(),
            "zero_active_fraction": zero_active.detach(),
            "probabilities": shares,
            "gates": gates,
            "active_mask": active_mask,
            "fallback_mask": fallback,
        }
        return logits, aux
