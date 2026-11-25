"""Merge the six KnOTS NLI experts of Llama-3-8B with MASAR, from unlabeled training pairs.

    python scripts/merge_nli.py configs/nli/masar.yaml --device cuda:0

For every draw, writes <out>/<config name>/d<draw>/merge.json (rho, rho_t, p, kappa) and update.safetensors (L, R per
module, float32, applied as a side path). The margin is the gap between the two highest logits of the task head, the
moments are taken over the non-padding tokens of the pairs, everything else is as on CLIP. No label is read.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import io, method, nli  # noqa: E402

DEFAULTS = dict(
    budget=1,
    draws=[0, 1, 2, 3, 4],
    p="rule",
    p_max=method.P_MAX,
    scale="kappa",
    nu=method.NU,
    eps=method.EPS,
    g=method.G,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--draws", nargs="+", type=int)
    io.add_compute_args(ap)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--base", help="local copy of Meta-Llama-3-8B")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    io.set_threads(a.threads)
    cfg = {**DEFAULTS, **io.load_yaml(a.config)}
    todo = [
        d
        for d in (a.draws or cfg["draws"])
        if a.overwrite or not (Path(a.out) / cfg["name"] / f"d{d}" / "merge.json").exists()
    ]
    if not todo:
        return
    g = nli.Llama(a.device, a.base)
    factors = {
        n: method.lora_svd(
            torch.stack([g.experts[t][n][0] for t in nli.TASKS]), torch.stack([g.experts[t][n][1] for t in nli.TASKS])
        )
        for n in g.names
    }
    for d in todo:
        t0 = time.time()
        expert, base, sig = [], [], []
        for t in nli.TASKS:
            pairs = nli.calibration_pairs(t, d, cfg["budget"])
            g.set_update(None)
            b, s = g.scores(t, pairs, moments=True)
            g.set_update(g.expert_update(t))
            e, _ = g.scores(t, pairs)
            g.set_update(None)
            base.append(b)
            expert.append(e)
            sig.append(s)
        rho, rho_t = method.relative_margin(expert, base)
        p = method.flattening_exponent(rho, cfg["p_max"]) if cfg["p"] == "rule" else float(cfg["p"])
        moments = {n: torch.stack([s[n] for s in sig]).double() for n in g.names}
        del sig
        kappa = method.response_correction(factors, moments, p)
        lam = cfg["nu"] * kappa if cfg["scale"] == "kappa" else torch.full_like(kappa, float(cfg["nu"]))
        update = {}
        for n in g.names:
            L, R = method.merge_module(*factors[n], moments.pop(n), p, lam, cfg["eps"], cfg["g"])
            update[n] = (L.float(), R.float())
        out = Path(a.out) / cfg["name"] / f"d{d}"
        io.save_update(out / "update.safetensors", update)
        io.save_json(
            out / "merge.json",
            {
                "config": cfg,
                "draw": d,
                "budget": cfg["budget"],
                "rho": rho,
                "rho_t": dict(zip(nli.TASKS, rho_t)),
                "p": p,
                "kappa": dict(zip(nli.TASKS, io.tensor_list(kappa))),
                "lambda": dict(zip(nli.TASKS, io.tensor_list(lam))),
                "seconds": time.time() - t0,
            },
        )
        print(f"NLI d{d}: rho {rho:.3f} p {p:.3f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
