"""Merge the eight MM-MergeBench experts of LLaVA-1.5-7B with MASAR, from unlabeled training images.

    python scripts/merge_llava.py configs/llava/masar.yaml --root llava_data --device cuda:0

For every draw, writes <out>/<config name>/d<draw>/merge.json (m_t, m0_t, rho_t, rho, p, kappa_t) and
update.safetensors (L, R per module, float32). Each expert first answers its own calibration questions; the token
moments are those of the pretrained model on the questions followed by these answers. No label is read.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import io, llava, method  # noqa: E402

DEFAULTS = dict(
    budget=1, draws=[0, 1, 2], first_question_only=False, p_max=method.P_MAX, nu=method.NU, eps=method.EPS, g=method.G
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--root", required=True, help="data folder of scripts/prepare_llava_data.py")
    ap.add_argument("--draws", nargs="+", type=int)
    io.add_compute_args(ap)
    ap.add_argument("--out", default="outputs")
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
    g = llava.LLaVA(a.device)
    loras = [g.expert(t)[0] for t in llava.TASKS]
    for d in todo:
        t0 = time.time()
        rows = {t: llava.calibration_rows(t, a.root, d, cfg["budget"], cfg["first_question_only"]) for t in llava.TASKS}
        answers, m, m0 = {}, [], []
        for t in llava.TASKS:
            g.set_branch(*g.expert(t))
            answers[t] = g.generate(rows[t])
            mm = llava.margins(g, t, rows[t], a.root)
            m.append(None if mm is None else mm[0])
            m0.append(None if mm is None else mm[1])
        rho, rho_t = method.rho_from_margins(m, m0)
        p = method.flattening_exponent(rho, cfg["p_max"])
        g.set_branch(None)
        stream = llava.Streamer(g)
        seqs = {t: stream.start(rows[t], answers[t]) for t in llava.TASKS}
        T = len(llava.TASKS)
        update, logk = {}, []
        for layer in range(llava.N_LAYERS):
            moments = [stream.block(layer, seqs[t]) for t in llava.TASKS]
            for n in llava.module_names(layer):
                fac = method.lora_svd(
                    torch.stack([lo[n][0] for lo in loras]), torch.stack([lo[n][1].T for lo in loras])
                )
                Sigma = torch.stack([mo[llava.input_key(n)] for mo in moments])
                logk.append(method.log_kappa(fac[1], fac[2], Sigma, p))
                update[n] = method.merge_module(
                    *fac, Sigma, p, torch.ones(T, dtype=torch.float64), cfg["eps"], cfg["g"]
                )
            del moments
        kappa = torch.exp(torch.stack(logk).mean(0))
        lam = cfg["nu"] * kappa
        scale = lam.repeat_interleave(update[n][1].shape[1] // T)[None, :]
        update = {n: (L.float(), (R * scale).float()) for n, (L, R) in update.items()}
        out = Path(a.out) / cfg["name"] / f"d{d}"
        io.save_update(out / "update.safetensors", update)
        io.save_json(
            out / "merge.json",
            {
                "config": cfg,
                "draw": d,
                "budget": cfg["budget"],
                "rho": rho,
                "p": p,
                "m": dict(zip(llava.TASKS, m)),
                "m0": dict(zip(llava.TASKS, m0)),
                "rho_t": dict(zip(llava.TASKS, rho_t)),
                "kappa": dict(zip(llava.TASKS, io.tensor_list(kappa))),
                "lambda": dict(zip(llava.TASKS, io.tensor_list(lam))),
                "seconds": time.time() - t0,
            },
        )
        print(f"LLaVA d{d}: rho {rho:.3f} p {p:.3f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
