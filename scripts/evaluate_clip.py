"""Evaluate the CLIP merges written by scripts/merge_clip.py.

    python scripts/evaluate_clip.py configs/clip/masar.yaml --device cuda:0

For every run folder of the config, writes eval.json with the accuracy of each task (its own head) and their mean on
the test set. The config's `evaluate` block sets what is scored:
  scales      common factors applied to dW* at evaluation (default [1]: the merge as written)
  selection   none: every merge (one per p) and every scale is scored on the test set;
              labels: the scale (and p, for a grid of p) is chosen on calib_hparams, first maximum (ties: smaller scale,
                      then smaller p), and only the choice is scored on the test set;
              entropy: chosen by the smallest mean prediction entropy of softmax(100 z) on the calibration images,
              no label.
  per_p       with labels or entropy, choose the scale separately for every p instead of choosing p too.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import clip_data, io  # noqa: E402
from masar.clip import CLIPBank  # noqa: E402

GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5]  # G of Supp. B.4
EVAL_DEFAULTS = dict(scales=None, selection="none")


def entropy(bank: CLIPBank, update, scale: float, images: list) -> float:
    """mean over tasks of the mean entropy of softmax(100 z_t) on the calibration images of task t."""
    hs = []
    with bank.weights(update, scale):
        for t, x in enumerate(images):
            logp = torch.log_softmax(100 * bank.scores(t, x).double(), dim=1)
            hs.append(float(-(logp.exp() * logp).sum(1).mean()))
    return sum(hs) / len(hs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--banks", nargs="+")
    io.add_compute_args(ap)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--prune", action="store_true", help="delete the update files of a run once it is scored")
    a = ap.parse_args()
    io.set_threads(a.threads)
    cfg = io.load_yaml(a.config)
    ev = {**EVAL_DEFAULTS, **cfg.get("evaluate", {})}
    scales = ev["scales"] or (GRID if ev["selection"] != "none" else [1.0])
    cache = Path(a.cache)
    for bank_name in a.banks or io.clip_banks(cfg["banks"]):
        runs = sorted(r.parent for r in (Path(a.out) / cfg["name"] / bank_name).glob("*/merge.json"))
        runs = [r for r in runs if a.overwrite or not (r / "eval.json").exists()]
        if not runs:
            continue
        rec0 = json.loads((runs[0] / "merge.json").read_text())
        bank = CLIPBank(rec0["backbone"], None, a.device)
        splits = {"test": [clip_data.load(t, "test", cache) for t in clip_data.TASKS]}
        if ev["selection"] == "labels":
            hp = [clip_data.load(t, "calib_hparams", cache) for t in clip_data.TASKS]
        for run in runs:
            rec = json.loads((run / "merge.json").read_text())
            merges = [(m["p"], io.load_update(run / m["file"])) for m in rec["merges"]]
            ident = [{"file": m["file"], **{k: m[k] for k in ("eps", "g", "p_max") if k in m}} for m in rec["merges"]]
            out = {
                "bank": bank_name,
                "draw": rec["draw"],
                "images_per_task": rec["images_per_task"],
                "selection": ev["selection"],
            }
            if ev["selection"] == "none":
                out["grid"] = [
                    {
                        **ident[i],
                        "p": p,
                        "scale": sc,
                        **{sp: bank.accuracy(u, imgs, sc)[0] for sp, imgs in splits.items()},
                    }
                    for i, (p, u) in enumerate(merges)
                    for sc in scales
                ]
            else:
                if ev["selection"] == "labels":
                    crit = {
                        (sc, i): -bank.accuracy(u, hp, sc)[0]["mean"]
                        for i, (p, u) in enumerate(merges)
                        for sc in scales
                    }
                else:
                    cal = [
                        clip_data.load(t, "calibration", cache, budget=rec["images_per_task"], draw=rec["draw"])[0]
                        for t in clip_data.TASKS
                    ]
                    crit = {(sc, i): entropy(bank, u, sc, cal) for i, (p, u) in enumerate(merges) for sc in scales}
                out["criterion"] = [{"p": merges[i][0], "scale": sc, "value": v} for (sc, i), v in crit.items()]
                groups = [[i] for i in range(len(merges))] if ev.get("per_p") else [list(range(len(merges)))]
                out["grid"] = []
                for g in groups:
                    sc, i = min(((sc, i) for (sc, i) in crit if i in g), key=lambda k: (crit[k], k[0], k[1]))
                    out["grid"].append(
                        {
                            **ident[i],
                            "p": merges[i][0],
                            "scale": sc,
                            **{sp: bank.accuracy(merges[i][1], imgs, sc)[0] for sp, imgs in splits.items()},
                        }
                    )
            if len(out["grid"]) == 1:
                out.update({k: v for k, v in out["grid"][0].items()})
            io.save_json(run / "eval.json", out)
            if a.prune:
                for m in rec["merges"]:
                    (run / m["file"]).unlink()
            print(
                f"{bank_name} {run.name}: "
                + ", ".join(
                    f"p={g['p'] if not isinstance(g['p'], list) else 'per expert'} "
                    f"scale={g['scale']}: test {g['test']['mean']:.2f}"
                    for g in out["grid"]
                ),
                flush=True,
            )
        del bank
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
