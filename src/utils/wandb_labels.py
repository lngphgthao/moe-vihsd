"""Tên, group và tag của run trên W&B, suy ra từ config; dùng chung cho train và organize_wandb."""

BACKBONES = (("phobert", "PhoBERT"), ("xlm", "XLM-R"), ("multilingual", "mBERT"))


def backbone_label(backbone) -> str:
    text = str(backbone or "?")
    for key, label in BACKBONES:
        if key in text.lower():
            return label
    return text.rsplit("/", 1)[-1]


def head_label(model: dict) -> tuple[str, list[str]]:
    head = model.get("head") or {}
    if head.get("type") != "moe":
        return "original", ["original"]
    router = head.get("router") or {}
    tags = ["moe"]
    if router.get("selection", "top_k") == "relu":
        route = "ReLU"
        tags.append("relu")
    else:
        route = f"top{router.get('top_k', 2)}"
        tags.append(route)
    label = f"MoE {head.get('num_experts', 4)}e {route}"
    projection = head.get("projection") or {}
    if str(projection.get("scope", "none")) != "none":
        dropout = float(projection.get("input_dropout", 0.0) or 0.0)
        label += f" +proj(in-drop {dropout:g})" if dropout > 0 else " +proj"
        tags.append("proj")
    return label, tags


def train_mode(config: dict) -> tuple[str, str]:
    if config.get("model", {}).get("freeze_backbone", False):
        return "frozen", "frozen"
    if config.get("training", {}).get("initial_checkpoint"):
        return "two-stage s2", "two-stage"
    return "full FT", "full-ft"


def run_labels(config: dict) -> tuple[str, str, list[str]]:
    """Trả về (name, group, tags) từ config đầy đủ của run."""
    dataset = (config.get("dataset") or {}).get("id", "?")
    model = config.get("model") or {}
    backbone = backbone_label(model.get("backbone"))
    head, head_tags = head_label(model)
    mode, mode_tag = train_mode(config)
    experiment = config.get("experiment_id") or "exp-?"
    seed = config.get("seed")
    tags = [dataset, backbone.lower().replace(" ", ""), *head_tags, mode_tag, str(experiment)]
    if config.get("run_id"):
        tags.append(config["run_id"])
    prefix = ""
    if config.get("profile") == "smoke":
        prefix = "[smoke] "
        tags.append("smoke")
    if ((config.get("diagnostics") or {}).get("tiny_overfit") or {}).get("enabled"):
        prefix = "[tiny] "
        tags.append("tiny-overfit")
    group = prefix + " | ".join([backbone, head, mode, str(experiment)])
    name = prefix + " | ".join([backbone, head, mode, f"s{seed}", str(experiment)])
    return name, group, list(dict.fromkeys(tags))
