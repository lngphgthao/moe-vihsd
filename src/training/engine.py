"""Train/validation và optimizer dùng chung cho hai head."""
from contextlib import nullcontext
import math
import os
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from src.models.factory import model_inputs_from_batch, standardize_model_output
from src.training.losses import compute_task_loss
from src.evaluation.metrics import compute_classification_metrics

PRECISIONS = {None: None, "fp16": torch.float16, "bf16": torch.bfloat16}


def resolve_precision(training, device):
    """Trả về precision thực dùng; fp16 chỉ bật trên CUDA, CPU chạy fp32."""
    precision = training.get("mixed_precision")
    if precision not in PRECISIONS:
        raise ValueError("training.mixed_precision must be null, fp16 or bf16")
    if precision == "fp16" and device.type != "cuda":
        print("mixed_precision=fp16 requires CUDA; running fp32 on this device.")
        return None
    return precision


def autocast(device, precision):
    if precision is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=PRECISIONS[precision])


def create_scheduler(optimizer, training, total_steps):
    """Linear warmup rồi linear decay về 0 theo optimizer step; null giữ LR cố định."""
    name = training.get("lr_scheduler")
    if name is None:
        return None
    if name != "linear":
        raise ValueError("training.lr_scheduler must be null or linear")
    ratio = float(training.get("warmup_ratio", 0.0))
    if not 0.0 <= ratio < 1.0:
        raise ValueError("training.warmup_ratio must be in [0, 1)")
    warmup = int(ratio * total_steps)

    def factor(step):
        if warmup and step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _non_finite(parameters):
    """Một lần đồng bộ GPU cho cả danh sách; chỉ liệt kê tên khi có lỗi."""
    parameters = [(name, p) for name, p in parameters if p.is_floating_point()]
    if not parameters:
        return []
    if torch.stack([torch.isfinite(p).all() for _, p in parameters]).all():
        return []
    return [name for name, p in parameters if not torch.isfinite(p).all()]


MAX_CONSECUTIVE_SKIPPED_STEPS = 100


class AdaptiveL1Controller:
    """Hệ số λ thích nghi cho L1 của router ReLU (D035, theo ReMoE).

    Sau mỗi bước optimizer thực sự: λ ← λ · α^{sign(s* − s)}, với s* là độ thưa mục tiêu và s là
    độ thưa của batch vừa train. Chưa đủ thưa thì λ tăng, thưa quá thì λ giảm, bằng thì giữ.
    Trainer giữ λ (D008: trainer sở hữu hệ số); head chỉ trả L1 chưa nhân hệ số.

    ``lambda_max`` (mặc định None = đúng như paper, không chặn) giới hạn trên của λ. ReMoE không có
    chặn; tùy chọn này chỉ dùng khi screening cho thấy λ tăng vượt kiểm soát.
    """

    def __init__(self, target_sparsity, alpha=1.2, lambda_init=1e-8, lambda_max=None):
        self.target = float(target_sparsity)
        self.alpha = float(alpha)
        self.value = float(lambda_init)
        self.lambda_max = None if lambda_max is None else float(lambda_max)
        self.updates = 0
        if not 0.0 < self.target < 1.0:
            raise ValueError("router.target_sparsity must be in (0, 1)")
        if not math.isfinite(self.alpha) or self.alpha <= 1.0:
            raise ValueError("routing.relu_l1.alpha must be finite and > 1")
        if not math.isfinite(self.value) or self.value <= 0.0:
            raise ValueError("routing.relu_l1.lambda_init must be finite and positive")
        if self.lambda_max is not None and not (math.isfinite(self.lambda_max) and self.lambda_max >= self.value):
            raise ValueError("routing.relu_l1.lambda_max must be finite and >= lambda_init")

    def update(self, sparsity):
        sparsity = float(sparsity)
        if sparsity < self.target:
            self.value *= self.alpha
        elif sparsity > self.target:
            self.value /= self.alpha
        if self.lambda_max is not None:
            self.value = min(self.value, self.lambda_max)
        self.updates += 1
        return self.value


def build_l1_controller(config):
    """Tạo controller khi head dùng router ReLU; kiểm tra các key liên quan cho mọi config."""
    head = config.get("model", {}).get("head", {}) or {}
    router = head.get("router", {}) or {}
    routing = config.get("routing", {}) or {}
    relu = head.get("type") == "moe" and router.get("selection") == "relu"
    settings = routing.get("relu_l1")
    if not relu:
        if settings is not None:
            raise ValueError("routing.relu_l1 only applies to model.head.router.selection=relu")
        return None
    if float(routing.get("balance_loss_coef", 0.0)) != 0.0:
        raise ValueError("ReLU router uses its own L1 regularizer; set routing.balance_loss_coef to 0")
    settings = settings or {}
    unknown = set(settings) - {"alpha", "lambda_init", "lambda_max"}
    if unknown:
        raise ValueError(f"Unknown routing.relu_l1 keys: {sorted(unknown)}")
    if router.get("target_sparsity") is None:
        raise ValueError("ReLU router requires model.head.router.target_sparsity")
    return AdaptiveL1Controller(router["target_sparsity"], alpha=settings.get("alpha", 1.2),
                                lambda_init=settings.get("lambda_init", 1e-8),
                                lambda_max=settings.get("lambda_max"))
DEADLINE_ENV = "TRAIN_DEADLINE_UNIX"


def training_deadline():
    """Mốc Unix time phải dừng train (đặt bởi run_lanes); None nếu không giới hạn."""
    import time
    value = os.environ.get(DEADLINE_ENV)
    if not value:
        return None
    deadline = float(value)
    return lambda: time.time() >= deadline


def evaluate(model, loader, device, label_names=None, precision=None):
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            with autocast(device, precision):
                logits, _ = standardize_model_output(model(**model_inputs_from_batch(batch, device)))
            logits = logits.float()
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
            total_examples += labels.numel()
            preds = logits.argmax(dim=-1).cpu().tolist()
            labs = labels.cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labs)
    cls_metrics = compute_classification_metrics(all_labels, all_preds, label_names=label_names)
    avg_loss = (total_loss / total_examples) if total_examples > 0 else 0.0
    return {
        "loss": avg_loss,
        "accuracy": cls_metrics["accuracy"],
        "macro_f1": cls_metrics["macro_f1"],
        "weighted_f1": cls_metrics["weighted_f1"],
        "per_class_f1": cls_metrics["per_class_f1"],
    }


def train_epoch(
    model, loader, optimizer, device, balance_factor, epoch, total_epochs, config,
    label_names=None, *, initial_step=0, on_evaluate=None,
    scaler=None, scheduler=None, precision=None, stop_requested=None, l1_controller=None,
):
    """Train một epoch; ``stop_requested`` trả True thì đánh giá tại bước hiện tại rồi dừng."""
    import time
    model.train()
    started = time.perf_counter()
    steps_done = 0
    stopped_early = False
    skipped_steps = 0
    consecutive_skips = 0
    total_loss = 0.0
    total_auxiliary_loss = 0.0
    total_classification_loss = 0.0
    total_balance_loss = 0.0
    total_l1_loss = 0.0
    total_weighted_l1_loss = 0.0
    total_sparsity = 0.0
    total_zero_active = 0.0
    total_active_experts = 0.0
    total_correct = 0
    total_examples = 0
    all_preds = []
    all_labels = []
    eval_frequency = config["training"].get("eval_frequency")

    def current_metrics():
        cls_metrics = compute_classification_metrics(all_labels, all_preds, label_names=label_names)
        denominator = max(total_examples, 1)
        metrics = {
            "loss": total_loss / denominator,
            "classification_loss": total_classification_loss / denominator,
            "balance_loss": total_balance_loss / denominator,
            "auxiliary_loss": total_auxiliary_loss / denominator,
            "weighted_auxiliary_loss": (
                balance_factor * total_balance_loss + total_weighted_l1_loss
            ) / denominator,
            "accuracy": cls_metrics["accuracy"],
            "macro_f1": cls_metrics["macro_f1"],
            "weighted_f1": cls_metrics["weighted_f1"],
            "per_class_f1": cls_metrics["per_class_f1"],
            "skipped_steps": skipped_steps,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "steps": steps_done,
            "examples_per_second": total_examples / max(time.perf_counter() - started, 1e-9),
            "stopped_early": stopped_early,
        }
        if l1_controller is not None:
            metrics.update({
                "l1_loss": total_l1_loss / denominator,
                "weighted_l1_loss": total_weighted_l1_loss / denominator,
                "relu_l1_lambda": l1_controller.value,
                "relu_l1_lambda_updates": l1_controller.updates,
                "target_sparsity": l1_controller.target,
                "sparsity": total_sparsity / denominator,
                "zero_active_fraction": total_zero_active / denominator,
                "active_experts_mean": total_active_experts / denominator,
            })
        return metrics

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch}/{total_epochs}",
        leave=True,
        dynamic_ncols=True,
        unit="batch",
    )
    for batch_index, batch in enumerate(progress, start=1):
        labels = batch["labels"].to(device)
        invalid_input = [
            name for name in ("input_ids", "attention_mask", "token_type_ids")
            if name in batch and not torch.isfinite(batch[name]).all()
        ]
        if invalid_input:
            raise ValueError(
                f"Non-finite input tensor at epoch={epoch} batch={batch_index}: "
                f"{', '.join(invalid_input)}"
            )
        # Tham số chỉ đổi sau optimizer step (đã kiểm tra bên dưới); kiểm tra
        # toàn bộ một lần ở batch đầu mỗi epoch, gồm weights nạp từ checkpoint.
        invalid_parameters = _non_finite(model.named_parameters()) if batch_index == 1 else []
        if invalid_parameters:
            raise ValueError(
                f"Non-finite model parameters before forward at epoch={epoch} batch={batch_index}: "
                f"{', '.join(invalid_parameters[:5])}"
            )
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, precision):
            logits, aux = standardize_model_output(model(**model_inputs_from_batch(batch, device)))
        logits = logits.float()
        if not torch.isfinite(logits).all():
            raise ValueError(
                f"Non-finite logits at epoch={epoch} batch={batch_index}; "
                f"min={logits.min().item():.6g} max={logits.max().item():.6g}"
            )
        classification_loss = compute_task_loss(logits, labels, config)
        balance_loss = aux.get("balance_loss", 0.0)
        loss = classification_loss + balance_factor * balance_loss
        l1_lambda = None
        if l1_controller is not None:
            if "l1_loss" not in aux:
                raise ValueError("ReLU L1 controller is set but the model returned no l1_loss")
            l1_lambda = l1_controller.value
            loss = loss + l1_lambda * aux["l1_loss"].float()
        if not torch.isfinite(loss):
            raise ValueError(
                f"Non-finite training loss at epoch={epoch} batch={batch_index}: "
                f"classification={float(classification_loss.detach()) if torch.isfinite(classification_loss) else 'non-finite'}, "
                f"balance={float(torch.as_tensor(balance_loss).detach()) if torch.isfinite(torch.as_tensor(balance_loss)) else 'non-finite'}"
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_taken = bool(torch.isfinite(grad_norm))
        if not step_taken:
            if scaler is None:
                raise ValueError(
                    f"Non-finite gradient norm at epoch={epoch} batch={batch_index}; "
                    "check logits, backbone precision and optimizer inputs"
                )
            # fp16 overflow: GradScaler bỏ qua step này và giảm loss scale.
            skipped_steps += 1
            consecutive_skips += 1
            if consecutive_skips >= MAX_CONSECUTIVE_SKIPPED_STEPS:
                raise ValueError(
                    f"{consecutive_skips} consecutive fp16 steps had non-finite gradients "
                    f"at epoch={epoch} batch={batch_index}"
                )
        else:
            consecutive_skips = 0
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if l1_controller is not None and step_taken:
            # λ chỉ đổi khi tham số thực sự đổi; bước fp16 bị GradScaler bỏ qua không cập nhật.
            l1_controller.update(aux["sparsity"])
        non_finite_parameters = _non_finite(
            (name, p) for name, p in model.named_parameters() if p.requires_grad
        )
        if non_finite_parameters:
            raise ValueError(
                f"Optimizer produced non-finite parameters at epoch={epoch} batch={batch_index}: "
                f"{', '.join(non_finite_parameters[:5])}"
            )
        total_loss += loss.item() * labels.size(0)
        total_classification_loss += float(classification_loss.detach()) * labels.size(0)
        total_balance_loss += float(torch.as_tensor(balance_loss).detach()) * labels.size(0)
        total_auxiliary_loss += float(torch.as_tensor(balance_loss).detach()) * labels.size(0)
        if l1_controller is not None:
            l1_value = float(aux["l1_loss"].detach())
            total_l1_loss += l1_value * labels.size(0)
            total_auxiliary_loss += l1_value * labels.size(0)
            total_weighted_l1_loss += l1_lambda * l1_value * labels.size(0)
            total_sparsity += float(aux["sparsity"]) * labels.size(0)
            total_zero_active += float(aux["zero_active_fraction"]) * labels.size(0)
            total_active_experts += float(aux["active_mask"].float().sum(-1).mean()) * labels.size(0)
        preds = logits.argmax(dim=-1).cpu().tolist()
        labs = labels.cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labs)
        total_correct += (logits.argmax(dim=-1) == labels).sum().item()
        total_examples += labels.size(0)
        progress.set_postfix(loss=f"{total_loss / total_examples:.4f}", accuracy=f"{total_correct / total_examples:.3f}")
        global_step = initial_step + batch_index
        steps_done = batch_index
        final_step = epoch == total_epochs and batch_index == len(loader)
        stop = stop_requested is not None and not final_step and stop_requested()
        if stop:
            stopped_early = True
        if eval_frequency and on_evaluate is not None and (
            global_step % eval_frequency == 0 or final_step or stop
        ):
            try:
                on_evaluate(current_metrics(), epoch, global_step)
            finally:
                model.train()
        if stop:
            break
    return current_metrics()


def apply_training_profile(config, smoke_test_override):
    training_config = config["training"]
    eval_frequency = training_config.get("eval_frequency")
    if eval_frequency is not None and (
        type(eval_frequency) is not int or eval_frequency <= 0
    ):
        raise ValueError("training.eval_frequency must be a positive integer of optimizer steps or null")
    smoke_test = training_config.get("smoke_test", False)
    if smoke_test_override is not None:
        smoke_test = smoke_test_override
    if smoke_test:
        smoke_config = training_config.get("smoke", {})
        training_config["epochs"] = smoke_config.get("epochs", 1)
        training_config["max_train_samples"] = smoke_config.get("max_train_samples", 2000)
        training_config["max_eval_samples"] = smoke_config.get("max_eval_samples", 500)
    tiny_overfit = config.get("diagnostics", {}).get("tiny_overfit", {})
    if tiny_overfit.get("enabled", False):
        training_config["epochs"] = int(tiny_overfit.get("epochs", 75))
        training_config["max_train_samples"] = int(tiny_overfit.get("samples", 150))
        training_config["train_subset_strategy"] = "stratified"
    return smoke_test


def create_optimizer_param_groups(model, training):
    """Chia tham số trainable theo tên, ưu tiên router trước head chứa nó."""
    learning_rate = float(training["learning_rate"])
    groups = {}
    for name in ("backbone", "head", "router"):
        configured_lr = None if name == "backbone" else training.get(f"{name}_learning_rate")
        group_lr = learning_rate if configured_lr is None else float(configured_lr)
        if not math.isfinite(group_lr) or group_lr < 0:
            raise ValueError(f"Invalid learning rate for {name}: {group_lr}")
        groups[name] = {
            "name": name,
            "params": [],
            "lr": group_lr,
        }
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "router" in name.split(".")[:-1]:
            group = "router"
        elif id(parameter) not in encoder_ids:
            group = "head"
        else:
            group = "backbone"
        groups[group]["params"].append(parameter)
    return [group for group in groups.values() if group["params"]]


def prepare_run_data(config, *, final=False):
    from src.data.loader import prepare_data
    data_config = {**config["dataset"], **config["training"]}
    data_config["tokenizer"] = config["model"]["backbone"]
    if not data_config.get("tokenizer_revision"):
        data_config["tokenizer_revision"] = config["model"].get("revision")
    if final:
        data_config["max_train_samples"] = None
        data_config["max_eval_samples"] = None
    return prepare_data(data_config)


def run_training(config, config_path, overrides, run_id=None, *, tracker=None):
    import time
    import traceback
    from safetensors.torch import load_file, save_file
    from src.models.factory import build_model, validate_model_config
    from src.training.diagnostics import collect_model_diagnostics
    from src.utils import set_seed
    from src.utils.artifacts import RunArtifacts, TRACKER, now, sanitized, update_tracker, write_json
    from src.utils.wandb_labels import run_labels

    validate_model_config(config["model"])
    if int(config["training"]["epochs"]) < 1:
        raise ValueError("training.epochs must be positive")
    factor = float(config.get("routing", {}).get("balance_loss_coef", 0.0))
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("routing.balance_loss_coef must be finite and non-negative")
    l1_controller = build_l1_controller(config)
    artifacts = RunArtifacts(config, run_id, config_path, overrides, tracker=tracker or TRACKER)
    wb = None
    sync_failed = False
    started = time.perf_counter()
    with artifacts.console():
        try:
            print(f"Run: {artifacts.run_id}; profile: {config['profile']}")
            set_seed(int(config["seed"]))
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            artifacts.manifest["hardware"] = {
                "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                "process_id": os.getpid(),
                "visible_gpu_count": torch.cuda.device_count() if device.type == "cuda" else 0,
            }
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            bundle = prepare_run_data(config)
            if not len(bundle.loaders["train"]) or not len(bundle.loaders["validation"]):
                raise ValueError("Training and validation loaders must be nonempty")
            if config["profile"] == "tiny_overfit":
                counts = torch.bincount(torch.as_tensor(bundle.loaders["train"].dataset["labels"]), minlength=bundle.num_labels)
                if (counts == 0).any():
                    raise ValueError("Tiny-overfit subset must contain every class")
            write_json(artifacts.path / "labels.json", {"label_names": bundle.label_names,
                       "label_mapping": {str(k): v for k, v in bundle.label_mapping.items()}})
            artifacts.manifest["data_provenance"] = bundle.provenance
            model = build_model(config["model"], num_labels=bundle.num_labels).to(device)
            initial_checkpoint = config["training"].get("initial_checkpoint")
            if initial_checkpoint:
                checkpoint_path = os.path.expanduser(str(initial_checkpoint))
                if not os.path.isfile(checkpoint_path):
                    raise FileNotFoundError(f"Initial checkpoint not found: {checkpoint_path}")
                model.load_state_dict(load_file(checkpoint_path, device=str(device)))
                artifacts.manifest["initial_checkpoint"] = os.path.abspath(checkpoint_path)
                print(f"Initialized model weights from: {checkpoint_path}")
            native_config = model.model.config if hasattr(model, "model") else model.encoder.config
            write_json(artifacts.path / "hf_config.json", native_config.to_dict())
            artifacts.manifest["model_revision"] = getattr(native_config, "_commit_hash", None)
            artifacts.manifest["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                                                "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
            precision = resolve_precision(config["training"], device)
            scaler = torch.amp.GradScaler(device.type) if precision == "fp16" else None
            artifacts.manifest["precision"] = precision or "fp32"
            groups = create_optimizer_param_groups(model, config["training"])
            artifacts.manifest["optimizer_groups"] = [{"name": g["name"], "lr": g["lr"],
                "parameters": sum(p.numel() for p in g["params"])} for g in groups]
            print("Optimizer groups:", artifacts.manifest["optimizer_groups"])
            optimizer = torch.optim.AdamW(groups, weight_decay=float(config["training"].get("weight_decay", 0.0)))
            scheduler = create_scheduler(
                optimizer, config["training"],
                int(config["training"]["epochs"]) * len(bundle.loaders["train"]),
            )
            if config.get("logging", {}).get("use_wandb", False):
                try:
                    import wandb
                    wandb_config = {**config, "run_id": artifacts.run_id}
                    name, group, tags = run_labels(wandb_config)
                    wb = wandb.init(project=config["logging"]["project"], name=name, group=group, tags=tags,
                                    config=sanitized(wandb_config), dir=str(artifacts.path),
                                    mode=config["logging"].get("mode", "online"))
                    artifacts.manifest["wandb_url"] = wb.url
                    artifacts.manifest["wandb_path"] = wb.path
                    artifacts.manifest["wandb_sync"] = "offline" if config["logging"].get("mode") == "offline" else "logging"
                except Exception as error:
                    sync_failed = True
                    print(f"W&B unavailable; local logging continues: {error}")
            else:
                print("W&B disabled for this run; artifacts are local.")
            artifacts.save_manifest()
            best_score = -math.inf
            best = {}
            step = 0
            checkpoint = artifacts.path / "checkpoints/best.safetensors"

            def validate(train_metrics, epoch, global_step):
                nonlocal best_score, best, sync_failed
                evaluation_started = time.perf_counter()
                validation = evaluate(model, bundle.loaders["validation"], device, bundle.label_names, precision)
                validation["seconds"] = time.perf_counter() - evaluation_started
                artifacts.metric("train", {**train_metrics, "balance_loss_coef": factor}, epoch, global_step)
                artifacts.metric("validation", validation, epoch, global_step)
                if not math.isfinite(validation["macro_f1"]) or not math.isfinite(validation["loss"]):
                    raise ValueError("Non-finite validation metric")
                if validation["macro_f1"] > best_score:
                    best_score = validation["macro_f1"]
                    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(checkpoint))
                    best = {"best_epoch": epoch, "best_global_step": global_step, "validation": validation,
                            "selection_metric": "validation.macro_f1", "checkpoint": "checkpoints/best.safetensors"}
                    write_json(artifacts.path / "summary.json", best)
                print(f"epoch={epoch} step={global_step} val_macro_f1={validation['macro_f1']:.6f}")
                if wb is not None:
                    try:
                        wb.log({**{f"train/{k}": v for k, v in train_metrics.items()},
                                **{f"validation/{k}": v for k, v in validation.items()}, "epoch": epoch}, step=global_step)
                    except Exception as error:
                        sync_failed = True
                        print(f"W&B logging pending: {error}")

            epochs = int(config["training"]["epochs"])
            stop_requested = training_deadline()
            artifacts.manifest["time_budget"] = {"deadline_unix": os.environ.get(DEADLINE_ENV), "stopped_early": False}
            artifacts.manifest["training_started_at"] = now()
            artifacts.save_manifest()
            for epoch in range(1, epochs + 1):
                train_metrics = train_epoch(model, bundle.loaders["train"], optimizer, device, factor,
                                            epoch, epochs, config, bundle.label_names,
                                            initial_step=step, on_evaluate=validate,
                                            scaler=scaler, scheduler=scheduler, precision=precision,
                                            stop_requested=stop_requested, l1_controller=l1_controller)
                step += train_metrics["steps"]
                if not config["training"].get("eval_frequency"):
                    validate(train_metrics, epoch, step)
                if train_metrics["stopped_early"]:
                    # Hết thời gian phiên: giữ best checkpoint đến bước này, ghi rõ budget thực tế.
                    planned = epochs * len(bundle.loaders["train"])
                    artifacts.manifest["time_budget"].update(stopped_early=True, stopped_epoch=epoch,
                                                             stopped_step=step, planned_steps=planned)
                    best["stopped_early"] = {"epoch": epoch, "step": step, "planned_steps": planned}
                    print(f"Deadline reached: stopped at epoch={epoch} step={step}/{planned}")
                    break
            artifacts.manifest["training_finished_at"] = now()
            artifacts.save_manifest()
            model.load_state_dict(load_file(str(checkpoint), device=str(device)))
            if config.get("diagnostics", {}).get("collect_model_diagnostics", False):
                diagnostic = collect_model_diagnostics(model, bundle.loaders["validation"], device, bundle.label_names)
                write_json(artifacts.path / "diagnostics/validation.json", {"split": "validation", "checkpoint": best["checkpoint"], **diagnostic})
            best["cost"] = {"elapsed_seconds": time.perf_counter() - started,
                            "scope": "data preparation through best-checkpoint reload and diagnostics",
                            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None}
            write_json(artifacts.path / "summary.json", best)
            update_tracker(artifacts.run_id, {f"val_{k}": v for k, v in best["validation"].items()}, tracker=artifacts.tracker)
            if "stopped_early" in best:
                stopped = best["stopped_early"]
                update_tracker(artifacts.run_id, {"notes": f"stopped at session deadline: step {stopped['step']}/"
                                                            f"{stopped['planned_steps']} (epoch {stopped['epoch']})"},
                               tracker=artifacts.tracker)
            artifacts.manifest.update(status="completed", finished_at=now())
        except BaseException as error:
            traceback.print_exc()
            artifacts.manifest.update(status="failed", finished_at=now(), error=str(error))
            if wb is not None:
                try:
                    wb.finish(exit_code=1)
                    artifacts.manifest["wandb_sync"] = "offline" if config["logging"].get("mode") == "offline" else "synced"
                except Exception:
                    sync_failed = True
            artifacts.manifest["wandb_sync"] = "pending" if sync_failed else artifacts.manifest["wandb_sync"]
            artifacts.save_manifest()
            raise
        else:
            if wb is not None:
                try:
                    wb.finish()
                    artifacts.manifest["wandb_sync"] = "offline" if config["logging"].get("mode") == "offline" else "synced"
                except Exception as error:
                    sync_failed = True
                    print(f"W&B finish pending: {error}")
            if sync_failed:
                artifacts.manifest["wandb_sync"] = "pending"
            artifacts.save_manifest()
    return artifacts.path
