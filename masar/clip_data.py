"""Images of the eight CLIP tasks (paper Sec. 5.1, Supp. B.2).

Every image is read from the public Hugging Face datasets of `data/clip_splits.json` and selected by the row indices
stored there, which fix the splits of the paper:
  calibration    official train split, unlabeled. Draw d uses image calibration[d]; a budget of N images per task uses
                 calibration[:N].
  test           official test split, 1,536 images per task (1,024 for DTD).
  calib_hparams  official test split, 128 labeled images per task (lambda chosen on labels in Tabs. 1 and 4).
Both test-side splits are disjoint slices of a seed-0 permutation of the official test split. The file also holds
named lists of calibration images (`lists`), used by experiments that draw their own images (Supp. C.2).

Pixels follow the CLIP preprocessing (224 px, identical for ViT-B/32 and ViT-L/14) and are rounded to float16. Each
split is preprocessed once and cached in `<cache>/clip_pixels`.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SPLITS_FILE = ROOT / "data" / "clip_splits.json"
TASKS = ["cars", "dtd", "eurosat", "gtsrb", "mnist", "resisc45", "sun397", "svhn"]
SPLITS = ["calibration", "test", "calib_hparams"]
PROCESSOR = "openai/clip-vit-base-patch32"  # same preprocessor_config.json as openai/clip-vit-large-patch14


@lru_cache(maxsize=None)
def splits() -> dict:
    return json.loads(SPLITS_FILE.read_text())


def source(task: str) -> dict:
    """Hugging Face dataset of a task: {"path", "name", "revision"}."""
    return splits()["tasks"][task]["source"]


def rows(task: str, split: str) -> list[int]:
    """all row indices that a split (or a named list) needs, in the official HF split it comes from."""
    if split in SPLITS:
        return splits()["tasks"][task][split]
    return sorted({i for draw in splits()["lists"][split]["tasks"][task] for i in draw})


def labels_digest(labels) -> str:
    return hashlib.sha256(json.dumps([int(y) for y in labels]).encode()).hexdigest()


def preprocess(images) -> torch.Tensor:
    from transformers import CLIPImageProcessor

    proc = CLIPImageProcessor.from_pretrained(PROCESSOR)
    return proc([im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"].half()


def build_cache(task: str, split: str, cache: Path, batch: int = 256) -> Path:
    """preprocess the images of a split once; labels are checked against data/clip_splits.json."""
    from datasets import load_dataset

    out = Path(cache) / "clip_pixels" / split / f"{task}.pt"
    if out.exists():
        return out
    hf_split = "test" if split in ("test", "calib_hparams") else "train"
    s, info = source(task), splits()["tasks"][task]
    ds = load_dataset(s["path"], s.get("name"), split=hf_split, revision=s["revision"])
    if len(ds) != info[f"n_{hf_split}"]:
        raise RuntimeError(f"{task} {hf_split}: {len(ds)} rows, expected {info[f'n_{hf_split}']}")
    idx = rows(task, split)
    px, ys = [], []
    for b in range(0, len(idx), batch):
        sub = ds.select(idx[b : b + batch])
        px.append(preprocess(sub["image"]))
        ys += sub["label"]
    digest = info.get(f"{split}_labels_sha256")
    if digest is not None and labels_digest(ys) != digest:
        raise RuntimeError(f"{task} {split}: labels differ from data/clip_splits.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save({"pixels": torch.cat(px), "labels": torch.tensor(ys), "index": torch.tensor(idx)}, tmp)
    tmp.replace(out)
    return out


def load(task: str, split: str, cache: Path, budget: int | None = None, draw: int | None = None):
    """(pixels (N, 3, 224, 224) in float16, labels (N,)) of a split; the model casts them to float32 batch by batch.
    For calibration: image `draw` alone (budget None or 1), or the first `budget` images. For a named list: the first
    `budget` images of the list of `draw`."""
    blob = torch.load(build_cache(task, split, cache), weights_only=True)
    px, y = blob["pixels"], blob["labels"]
    if split == "calibration":
        sel = slice(draw, draw + 1) if budget in (None, 1) and draw is not None else slice(0, budget)
        px, y = px[sel], y[sel]
    elif split not in SPLITS:
        where = {int(i): k for k, i in enumerate(blob["index"])}
        sel = [where[i] for i in splits()["lists"][split]["tasks"][task][draw][:budget]]
        px, y = px[sel], y[sel]
    return px, y.long()
