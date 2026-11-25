"""Train the LoRA experts of one of our CLIP banks (paper Sec. 4.1, Supp. B.1).

    python scripts/train_clip_lora.py ViT-B-32/CF-0.188 --tasks cars dtd --out banks --device cuda:0

The loss of the bank comes from the `train` entry of configs/clip/banks.yaml; everything else is the shared recipe:
LoRA of rank 16, alpha 16, dropout 0.1 on q/k/v/out of every block of the CLIP image encoder; frozen zero-shot head,
logits s * cos(image, class); cross-entropy, or CosFace with margin mu on the true class (per class at most
cap * gamma(y), with gamma(y) the distance from the head of y to the convex hull of the other heads); AdamW (learning
rate 3e-4, weight decay 0.1), batch 32, cosine schedule with 500 warm-up steps over 50,000 steps; 10% of the training
split (at most 2,000 images) held out, evaluated every 2,000 steps, best checkpoint kept, patience 5, seed 0.
Writes one PEFT adapter folder per task, <out>/<bank>/<task>/, and training.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import clip_data, io  # noqa: E402
from masar.clip import BACKBONES, build_head, module_names  # noqa: E402


def cosine_lr(step, base_lr, warmup, total):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup))) * base_lr


def held_out(n, frac=0.1, cap=2000, seed=0):
    """(training rows, held-out rows) of the official training split."""
    perm = np.random.default_rng(seed).permutation(n)
    k = min(cap, int(round(frac * n)))
    return perm[k:], perm[:k]


def gamma_max(head, iters=5000):
    """per class, the distance of its unit head to the convex hull of the other heads (batched Frank-Wolfe)."""
    h = head.double()
    C = h.shape[0]
    eye = torch.eye(C, dtype=torch.bool, device=h.device)
    P = (~eye).double() / (C - 1)
    for _ in range(iters):
        R = h - P @ h
        j = (R @ h.T).masked_fill(eye, -float("inf")).argmax(1)
        D = h[j] - P @ h
        step = ((R * D).sum(1) / (D * D).sum(1).clamp_min(1e-18)).clamp(0, 1)
        P = (1 - step)[:, None] * P
        P[torch.arange(C), j] += step
    return (h - P @ h).norm(dim=1).float()


class Images(torch.utils.data.Dataset):
    def __init__(self, ds, rows, processor):
        self.ds, self.rows, self.processor = ds, np.asarray(rows), processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.ds[int(self.rows[i])]
        return self.processor(images=r["image"].convert("RGB"), return_tensors="pt")["pixel_values"][0], int(r["label"])


@torch.no_grad()
def accuracy(model, head, ds, rows, processor, device, batch=256):
    correct = 0
    kind = torch.device(device).type
    for px, y in torch.utils.data.DataLoader(Images(ds, rows, processor), batch_size=batch, num_workers=8):
        with torch.autocast(device_type="cuda", dtype=torch.float16) if kind == "cuda" else contextlib.nullcontext():
            emb = model.visual_projection(model.vision_model(pixel_values=px.to(device))[1])
        correct += int(((F.normalize(emb.float(), dim=1) @ head.T).argmax(1).cpu() == y).sum())
    return correct / len(rows)


def train(bank: str, task: str, a, out: Path):
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

    spec = io.load_yaml(io.ROOT / "configs/clip/banks.yaml")["banks"][bank]
    loss = {"scale": 1e4, "cosface_margin": 0.0, "cosface_cap": None, **spec["train"]}
    t0 = time.time()
    name = BACKBONES[spec["backbone"]]
    model = CLIPModel.from_pretrained(name).to(a.device)
    processor, tok = CLIPImageProcessor.from_pretrained(name), CLIPTokenizerFast.from_pretrained(name)
    head = build_head(model, tok, task, a.device)
    margin = head.new_full((len(head),), loss["cosface_margin"])
    gamma = None
    if loss["cosface_cap"] is not None:
        gamma = gamma_max(head)
        margin = torch.minimum(margin, loss["cosface_cap"] * gamma)
    s = clip_data.source(task)
    ds = load_dataset(s["path"], s.get("name"), split="train", revision=s["revision"])
    tr_rows, va_rows = held_out(len(ds))

    torch.manual_seed(a.seed)
    targets = [f"vision_model.{n}" for n in module_names(model.config.vision_config.num_hidden_layers)]
    peft = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.1, bias="none", target_modules=targets))
    base = peft.get_base_model()
    opt = torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    data = Images(ds, tr_rows, processor)
    sampler = torch.utils.data.RandomSampler(
        data,
        replacement=False,
        num_samples=min(len(data), a.max_steps * a.batch),
        generator=torch.Generator().manual_seed(a.seed),
    )

    def snapshot():
        sd = {}
        for n, mod in base.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                sd[f"base_model.model.{n}.lora_A.weight"] = mod.lora_A["default"].weight.detach().cpu().clone()
                sd[f"base_model.model.{n}.lora_B.weight"] = mod.lora_B["default"].weight.detach().cpu().clone()
        return sd

    best, patience, step, losses, log, done = {"acc": -1.0, "step": 0, "sd": None}, 0, 0, [], [], False
    while not done:
        peft.train()
        loader = torch.utils.data.DataLoader(
            data, batch_size=a.batch, sampler=sampler, num_workers=a.workers, drop_last=True, prefetch_factor=4
        )
        for px, y in loader:
            for group in opt.param_groups:
                group["lr"] = cosine_lr(step, a.lr, a.warmup, a.max_steps)
            emb = base.visual_projection(base.vision_model(pixel_values=px.to(a.device, non_blocking=True))[1])
            y = y.to(a.device)
            logits = loss["scale"] * F.normalize(emb.float(), dim=1) @ head.T
            if loss["cosface_margin"]:  # CosFace: s (cos_y - mu_y) on the true class, training loss only
                logits = logits - loss["scale"] * margin[y][:, None] * F.one_hot(y, logits.shape[1]).float()
            value = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            losses.append(float(value.detach()))
            step += 1
            if step % a.eval_every == 0:
                peft.eval()
                acc = accuracy(base, head, ds, va_rows, processor, a.device)
                peft.train()
                log.append({"step": step, "held_out_acc": acc, "loss": float(np.mean(losses[-a.eval_every :]))})
                print(f"{bank} {task} step {step}: held-out {acc:.4f}", flush=True)
                if acc > best["acc"] + a.min_delta:
                    best, patience = {"acc": acc, "step": step, "sd": snapshot()}, 0
                else:
                    patience += 1
                if patience >= a.patience or step >= a.max_steps:
                    done = True
                    break
        done = done or step >= a.max_steps
    d = out / bank / task
    d.mkdir(parents=True, exist_ok=True)
    save_file(best["sd"], str(d / "adapter_model.safetensors"), metadata={"format": "pt"})
    (d / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": name,
                "r": 16,
                "lora_alpha": 16,
                "lora_dropout": 0.1,
                "bias": "none",
                "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"],
                "fan_in_fan_out": False,
                "inference_mode": True,
                "init_lora_weights": True,
                "modules_to_save": None,
                "task_type": None,
            },
            indent=2,
        )
        + "\n"
    )
    record = {
        "bank": bank,
        "task": task,
        "backbone": name,
        **loss,
        "seed": a.seed,
        "lr": a.lr,
        "wd": a.wd,
        "batch": a.batch,
        "n_train": len(tr_rows),
        "n_held_out": len(va_rows),
        "best_step": best["step"],
        "steps_run": step,
        "held_out_acc": best["acc"],
        "cosface_margin_per_class": margin.tolist(),
        "gamma_max_per_class": None if gamma is None else gamma.tolist(),
        "log": log,
        "seconds": time.time() - t0,
    }
    (d / "training.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{bank} {task}: best step {best['step']}, held-out {best['acc']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bank", help="a bank of configs/clip/banks.yaml with a `train` entry")
    ap.add_argument("--tasks", nargs="+", default=clip_data.TASKS)
    ap.add_argument("--out", default="banks")
    io.add_compute_args(ap)
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    io.set_threads(a.threads)
    for task in a.tasks:
        if (Path(a.out) / a.bank / task / "adapter_model.safetensors").exists():
            print(f"{a.bank} {task}: exists")
            continue
        train(a.bank, task, a, Path(a.out))


if __name__ == "__main__":
    main()
