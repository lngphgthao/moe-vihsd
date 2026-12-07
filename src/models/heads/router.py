"""Router của MoE head: top-k (softmax) và ReLU (D035), kèm auxiliary loss tương ứng."""

import torch
import torch.nn as nn
import torch.nn.functional as F

ZERO_FALLBACKS = {"none", "argmax"}


def dense_gates(weights, top_indices, num_experts):
    """Đưa weight [B, k] của top-k về dạng dày [B, E]; expert không được chọn có gate 0."""
    gates = weights.new_zeros(weights.shape[0], num_experts)
    return gates.scatter(1, top_indices, weights)


class TopKRouter(nn.Module):
    """Route example tới top-k expert và cung cấp thống kê cân bằng.

    ``normalize_weights=True`` (mặc định, hành vi trước D035) chuẩn hóa lại weight trong tập
    expert được chọn. Với k=1 weight luôn bằng 1 nên task loss không gửi gradient tới router.
    ``normalize_weights=False`` dùng thẳng xác suất softmax của expert được chọn (gating kiểu
    Switch Transformer), nên router nhận gradient từ task loss qua weight.
    """

    def __init__(self, input_dim: int, num_experts: int, top_k: int = 1, normalize_weights: bool = True) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.normalize_weights = bool(normalize_weights)
        if self.num_experts < 1:
            raise ValueError("num_experts must be positive")
        if self.top_k < 1 or self.top_k > self.num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.projection = nn.Linear(input_dim, num_experts)

    def forward(self, inputs):
        logits = self.projection(inputs)
        probabilities = F.softmax(logits, dim=-1)
        top_values, top_indices = torch.topk(probabilities, self.top_k, dim=-1)
        if self.normalize_weights:
            weights = top_values / top_values.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        else:
            weights = top_values
        return weights, top_indices, probabilities

    def load_balance_loss(self, probabilities, top_indices):
        """Phạt phân phối probability mass và số assignment hard không đều."""
        importance = probabilities.mean(dim=0)
        hard_counts = torch.bincount(top_indices.reshape(-1), minlength=self.num_experts).float()
        load = hard_counts / hard_counts.sum().clamp_min(1.0)
        target = torch.full_like(importance, 1.0 / self.num_experts)
        importance_loss = self.num_experts * torch.sum(importance * load)
        distribution_loss = F.mse_loss(importance, target) + F.mse_loss(load, target)
        return importance_loss + self.num_experts * distribution_loss


class ReLURouter(nn.Module):
    """Router ReLU điều chỉnh từ ReMoE (Wang và cộng sự, ICLR 2025) cho MoE head (D035).

    Gate g = ReLU(W·h), không softmax, không chuẩn hóa; số expert active thay đổi theo example.
    Độ thưa được kiểm soát bằng L1 có cân bằng tải (``l1_loss``) với hệ số λ do trainer giữ
    (``AdaptiveL1Controller``). Độ thưa mục tiêu s tương ứng k = E·(1 − s) expert trung bình.

    ``zero_fallback="argmax"``: example có cả E gate bằng 0 được gán expert có logit lớn nhất với
    gate hằng 1 (không gửi gradient tới router). Mặc định "none" giữ ReLU thuần.
    """

    def __init__(self, input_dim: int, num_experts: int, target_sparsity: float,
                 zero_fallback: str = "none") -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.target_sparsity = float(target_sparsity)
        self.zero_fallback = str(zero_fallback)
        if self.num_experts < 2:
            raise ValueError("ReLU router needs num_experts >= 2")
        if not 0.0 < self.target_sparsity < 1.0:
            raise ValueError("router.target_sparsity must be in (0, 1)")
        if self.zero_fallback not in ZERO_FALLBACKS:
            raise ValueError(f"router.zero_fallback must be one of {sorted(ZERO_FALLBACKS)}")
        self.projection = nn.Linear(input_dim, num_experts)

    @property
    def expected_active(self) -> float:
        """k trong f_e của ReMoE: số expert active trung bình tương ứng độ thưa mục tiêu."""
        return self.num_experts * (1.0 - self.target_sparsity)

    def forward(self, inputs):
        """Trả về (gates dùng để kết hợp, gate ReLU thuần, mask active, mask dùng fallback)."""
        logits = self.projection(inputs)
        raw_gates = F.relu(logits)
        raw_active = raw_gates > 0
        no_expert = ~raw_active.any(dim=-1)
        gates = raw_gates
        fallback = torch.zeros_like(no_expert)
        if self.zero_fallback == "argmax" and bool(no_expert.any()):
            fallback = no_expert
            one_hot = F.one_hot(logits.argmax(dim=-1), self.num_experts).to(raw_gates.dtype)
            gates = raw_gates + one_hot * fallback.unsqueeze(-1).to(raw_gates.dtype)
        return gates, raw_gates, gates > 0, fallback

    def l1_loss(self, raw_gates):
        """L1 có cân bằng tải: mean_b Σ_e f_e · g_{b,e}, f_e = E/(k·B) · số example bật expert e.

        f_e tính trên gate ReLU thuần (không tính fallback) và không nhận gradient.
        """
        raw_gates = raw_gates.float()
        batch = raw_gates.shape[0]
        counts = (raw_gates > 0).float().sum(dim=0)
        f = (self.num_experts / (self.expected_active * max(batch, 1))) * counts
        return (raw_gates * f.detach()).sum(dim=-1).mean()
