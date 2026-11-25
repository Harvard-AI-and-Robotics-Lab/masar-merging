"""Configs, LoRA banks and saved merges."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def add_compute_args(ap, device: bool = True):
    """machine-specific options, kept out of the experiment configs."""
    if device:
        ap.add_argument("--device", default="cuda:0", help="cuda:<i> or cpu")
    ap.add_argument("--threads", type=int, help="CPU threads of PyTorch (default: PyTorch's choice)")


def set_threads(n: int | None):
    if n:
        torch.set_num_threads(n)


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def clip_bank(bank: str, banks_dir: str | None = None):
    """(backbone, [adapter folder per task]) of a CLIP bank of configs/clip/banks.yaml, downloaded from the Hugging Face
    Hub if needed. Our banks are read from `banks_dir` (or $MASAR_BANKS_DIR) when given."""
    from huggingface_hub import snapshot_download

    from .clip_data import TASKS

    cfg = load_yaml(ROOT / "configs/clip/banks.yaml")
    if bank in cfg.get("mixed", {}):
        spec = cfg["mixed"][bank]
        return spec["backbone"], [clip_bank(spec["experts"][t], banks_dir)[1][i] for i, t in enumerate(TASKS)]
    spec = cfg["banks"][bank]
    src = spec["adapters"]
    if src == "hub":
        local = banks_dir or os.environ.get("MASAR_BANKS_DIR")
        if local:
            root = Path(local)
        else:
            root = Path(snapshot_download(cfg["hub_repo"], revision=cfg["hub_revision"], allow_patterns=[f"{bank}/*"]))
        dirs = [root / bank / t for t in TASKS]
    else:
        dirs = [
            Path(snapshot_download(src["repo"].format(hf_task=cfg["knots_tasks"][t]), revision=src["revisions"][t]))
            for t in TASKS
        ]
    missing = [str(d) for d in dirs if not (d / "adapter_config.json").exists()]
    if missing:
        raise FileNotFoundError(f"{bank}: adapters not found: {missing}")
    return spec["backbone"], dirs


def clip_banks(selection) -> list[str]:
    """bank names of a config entry: a list, or "all" (the 14 banks of the paper)."""
    if selection == "all":
        return list(load_yaml(ROOT / "configs/clip/banks.yaml")["banks"])
    return list(selection)


def save_update(path: Path, update: dict):
    """merged update {module: (L, R)} with dW* = L R^T, float64 safetensors."""
    from safetensors.torch import save_file

    tensors = {}
    for n, (L, R) in update.items():
        tensors[f"{n}.L"], tensors[f"{n}.R"] = L.contiguous(), R.contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def load_update(path: Path) -> dict:
    from safetensors.torch import load_file

    t = load_file(str(path))
    names = list(dict.fromkeys(k.rsplit(".", 1)[0] for k in t))
    return {n: (t[f"{n}.L"], t[f"{n}.R"]) for n in names}


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)


def tensor_list(x) -> list:
    return [float(v) for v in torch.as_tensor(x).flatten()]
