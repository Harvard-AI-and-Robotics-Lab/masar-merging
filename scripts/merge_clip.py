"""Merge a CLIP bank with MASAR (Algorithm 1) or one of its ablations, from unlabeled calibration images.

    python scripts/merge_clip.py configs/clip/masar.yaml --device cuda:0
    python scripts/merge_clip.py configs/clip/masar.yaml --banks ViT-B-32/KnOTS --draws 0

For every bank and run, writes <out>/<config name>/<bank>/<run>/merge.json (rho, rho_t, p, kappa, lambda_t) and the
merged update dW* = L R^T of every module (update.safetensors, or one file per merge when the config lists several
exponents or sweeps a constant). <run> is d<draw> for one image per task, n<N> (or d<draw>_n<N> for a named image list)
for N images per task, n0 without images. No label is read.

Config keys (defaults: the paper):
  banks        list of banks of configs/clip/banks.yaml, or "all" (the 14 banks)
  images       images per task: 1 (draws), N > 1 (budget), 0 (no image: p = 0, lambda_t = nu, prior only), or a list
  image_list   name of a list of data/clip_splits.json to draw the images from (default: the calibration split)
  draws        image draws
  p            "rule" (Eq. 9), a number, or a list of numbers (one merge each)
  p_per_expert true: p_t from each expert's own rho_t (Supp. C.5)
  p_prior      null (the prior uses p), a number, "raw" (= 1) or "rule": exponent of the prior alone (Supp. C.1)
  scale        kappa: lambda_t = nu kappa_t(p); constant: lambda_t = nu; labels: lambda_t = 1, lambda chosen at
               evaluation
  nu, eps, g, p_max   constants of Eqs. (10), (5), (6), (9)
  prior        weights (Eq. 5) or identity (Tab. 1)
  metric       masar, or image_only (Tab. 1: RegMean-style image moment and a ridge, no prior)
  sweep        {constant: [values]}: one merge per value of eps, g or p_max, with the same images
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import clip_data, io, method  # noqa: E402
from masar.clip import CLIPBank  # noqa: E402

DEFAULTS = dict(
    images=1,
    image_list=None,
    draws=[0, 1, 2, 3, 4],
    p="rule",
    p_max=method.P_MAX,
    p_per_expert=False,
    p_prior=None,
    scale="kappa",
    nu=method.NU,
    eps=method.EPS,
    g=method.G,
    prior="weights",
    metric="masar",
    sweep=None,
)


def runs(cfg: dict, draws) -> list:
    """(run name, images per task, draw) of a config."""
    sizes = cfg["images"] if isinstance(cfg["images"], list) else [cfg["images"]]
    if cfg["image_list"]:
        return [(f"d{d}_n{n}", n, d) for d in draws for n in sizes]
    return [(f"d{d}", 1, d) for d in draws if 1 in sizes] + [(f"n{n}", n, None) for n in sizes if n != 1]


def calibration(cfg: dict, n_images: int, draw: int | None, cache: Path):
    """per task: the unlabeled calibration images (their labels are not returned)."""
    split = cfg["image_list"] or "calibration"
    return [clip_data.load(t, split, cache, budget=n_images, draw=draw)[0] for t in clip_data.TASKS]


def margins(bank: CLIPBank, images: list):
    """scores of the pretrained model and of expert t on the images of task t, in the head of task t."""
    base = [bank.scores(t, x).tolist() for t, x in enumerate(images)]
    expert = []
    for t, x in enumerate(images):
        with bank.weights(bank.expert(t)):
            expert.append(bank.scores(t, x).tolist())
    return expert, base


def exponents(cfg: dict, rho: float | None, rho_t: list) -> list:
    """the exponents to merge with: Eq. (9), fixed values, or one Eq. (9) value per expert (Supp. C.5)."""
    if rho is None:
        return [0.0]
    if cfg["p_per_expert"]:
        if any(r is None for r in rho_t):
            raise ValueError("p per expert needs every rho_t")
        return [torch.tensor([method.flattening_exponent(r, cfg["p_max"]) for r in rho_t], dtype=torch.float64)]
    if cfg["p"] == "rule":
        return [method.flattening_exponent(rho, cfg["p_max"])]
    return [float(v) for v in (cfg["p"] if isinstance(cfg["p"], list) else [cfg["p"]])]


def merge(factors: dict, moments: dict | None, p, p_rule: float, cfg: dict):
    """({module: (L, R)}, kappa, lambda_t) for one exponent."""
    T = next(iter(factors.values()))[1].shape[0]
    kappa = torch.ones(T, dtype=torch.float64) if moments is None else method.response_correction(factors, moments, p)
    lam = {
        "kappa": cfg["nu"] * kappa,
        "constant": torch.full((T,), float(cfg["nu"]), dtype=torch.float64),
        "labels": torch.ones(T, dtype=torch.float64),
    }[cfg["scale"]]
    p_prior = {"raw": 1.0, "rule": p_rule}.get(cfg["p_prior"], cfg["p_prior"])
    update = {}
    for n, (U, s, V) in factors.items():
        sv = method.target_singular_values(s, p)
        if cfg["metric"] == "image_only":
            update[n] = method.reconstruct(U, sv, V, method.image_only_metric(moments[n]), lam, ridge=1e-4)
            continue
        if moments is None:  # no image: the prior alone
            C = method.normalize_trace(method.weight_prior(s, V, p if p_prior is None else p_prior, cfg["eps"]))
        else:
            C = method.metric(s, V, moments[n], p if p_prior is None else p_prior, cfg["eps"], cfg["g"], cfg["prior"])
        update[n] = method.reconstruct(U, sv, V, C, lam, solver="pinv" if cfg["g"] == 1 else "cholesky")
    return update, kappa, lam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--banks", nargs="+", help="subset of the config's banks")
    ap.add_argument("--draws", nargs="+", type=int, help="subset of the config's draws")
    io.add_compute_args(ap)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="cache", help="preprocessed images (scripts/prepare_clip_data.py)")
    ap.add_argument("--banks-dir", help="local copy of our banks (default: Hugging Face Hub)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    io.set_threads(a.threads)
    cfg = {**DEFAULTS, **io.load_yaml(a.config)}
    ((key, values),) = (cfg["sweep"] or {None: [None]}).items()
    for bank_name in a.banks or io.clip_banks(cfg["banks"]):
        todo = [
            r
            for r in runs(cfg, a.draws or cfg["draws"])
            if a.overwrite or not (Path(a.out) / cfg["name"] / bank_name / r[0] / "merge.json").exists()
        ]
        if not todo:
            continue
        backbone, adapters = io.clip_bank(bank_name, a.banks_dir)
        bank = CLIPBank(backbone, adapters, a.device)
        t0 = time.time()
        factors = {n: bank.factors(n) for n in bank.names}
        svd_seconds = time.time() - t0
        for run, n_images, d in todo:
            t0 = time.time()
            rho, rho_t, moments = None, [None] * len(clip_data.TASKS), None
            if n_images:
                images = calibration(cfg, n_images, d, Path(a.cache))
                per_task = [bank.token_moments(x) for x in images]
                moments = {n: torch.stack([m[n] for m in per_task]) for n in bank.names}
                rho, rho_t = method.relative_margin(*margins(bank, images))
            out = Path(a.out) / cfg["name"] / bank_name / run
            merges = []
            for v in values:
                c = {**cfg, key: v} if key else cfg
                p_rule = 0.0 if rho is None else method.flattening_exponent(rho, c["p_max"])
                ps = exponents(c, rho, rho_t)
                for p in ps:
                    update, kappa, lam = merge(factors, moments, p, p_rule, c)
                    tag = "_".join(([f"{key}{v:g}"] if key else []) + ([f"p{float(p):g}"] if len(ps) > 1 else []))
                    fname = f"update_{tag}.safetensors" if tag else "update.safetensors"
                    io.save_update(out / fname, update)
                    merges.append(
                        {
                            "file": fname,
                            **({key: v} if key else {}),
                            "p_rule": p_rule,
                            "p": io.tensor_list(p) if torch.is_tensor(p) else p,
                            "kappa": io.tensor_list(kappa),
                            "lambda": io.tensor_list(lam),
                        }
                    )
            record = {
                "config": cfg,
                "bank": bank_name,
                "backbone": backbone,
                "draw": d,
                "images_per_task": n_images,
                "rho": rho,
                "rho_t": dict(zip(clip_data.TASKS, rho_t)),
                "merges": merges,
                "seconds": time.time() - t0 + svd_seconds,
            }
            io.save_json(out / "merge.json", record)
            rho_txt = "no image" if rho is None else f"rho {rho:.3f}"
            p_txt = merges[0]["p"] if len(merges) == 1 else f"{len(merges)} merges"
            print(f"{bank_name} {run}: {rho_txt}, p {p_txt} ({record['seconds']:.0f} s)", flush=True)
        del bank
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
