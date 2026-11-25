"""Score the LLaVA merges of scripts/merge_llava.py on the MM-MergeBench test sets (59,088 rows), with the scores of
RobustMerge. Every merge uses the average of the experts' vision projectors.

    python scripts/evaluate_llava.py configs/llava/masar.yaml --root llava_data --device cuda:0
    python scripts/evaluate_llava.py configs/llava/masar.yaml --root llava_data --tasks ScienceQA ImageNet   # a subset
    python scripts/evaluate_llava.py --references --root llava_data --device cuda:0     # pretrained model and experts

Each task is written to eval_<task>.json in the run folder, so the tasks can be split over several GPUs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import io, llava  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--root", required=True, help="data folder of scripts/prepare_llava_data.py")
    ap.add_argument("--tasks", nargs="+", default=llava.TASKS)
    ap.add_argument("--references", action="store_true")
    io.add_compute_args(ap)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    io.set_threads(a.threads)
    g = llava.LLaVA(a.device)
    if a.references:
        out = Path(a.out) / "llava_references"
        for t in a.tasks:
            if not (out / f"eval_{t}.json").exists():
                g.set_branch(None)
                zero = llava.evaluate_task(g, t, a.root)
                g.set_branch(*g.expert(t))
                io.save_json(
                    out / f"eval_{t}.json", {"task": t, "zero_shot": zero, "expert": llava.evaluate_task(g, t, a.root)}
                )
        return
    cfg = io.load_yaml(a.config)
    projector = g.average_projector()
    for run in sorted(r.parent for r in (Path(a.out) / cfg["name"]).glob("d*/merge.json")):
        tasks = [t for t in a.tasks if not (run / f"eval_{t}.json").exists()]
        if not tasks:
            continue
        g.set_branch(io.load_update(run / "update.safetensors"), projector)
        for t in tasks:
            res = llava.evaluate_task(g, t, a.root)
            io.save_json(run / f"eval_{t}.json", {"task": t, **res})
            print(f"LLaVA {run.name} {t}: {res['score']:.2f}", flush=True)


if __name__ == "__main__":
    main()
