"""Score the NLI merges of scripts/merge_nli.py on the KnOTS test split (29,216 rows), each task with its own head.

python scripts/evaluate_nli.py configs/nli/masar.yaml --device cuda:0
python scripts/evaluate_nli.py --references --device cuda:0        # pretrained model and experts alone
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import io, nli  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--references", action="store_true")
    io.add_compute_args(ap)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--base", help="local copy of Meta-Llama-3-8B")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    io.set_threads(a.threads)
    test = {t: nli.test_rows(t) for t in nli.TASKS}
    if a.references:
        path = Path(a.out) / "nli_references" / "eval.json"
        g = nli.Llama(a.device, a.base)
        base = {t: g.accuracy(t, test[t])[0] for t in nli.TASKS}
        experts = {}
        for t in nli.TASKS:
            g.set_update(g.expert_update(t))
            experts[t] = g.accuracy(t, test[t])[0]
        g.set_update(None)
        io.save_json(
            path,
            {
                "zero_shot": {"mean": sum(base.values()) / 6, "per_task": base},
                "experts": {"mean": sum(experts.values()) / 6, "per_task": experts},
            },
        )
        print(f"zero-shot {sum(base.values()) / 6:.2f}, experts {sum(experts.values()) / 6:.2f}")
        return
    cfg = io.load_yaml(a.config)
    runs = sorted(p.parent for p in (Path(a.out) / cfg["name"]).glob("d*/merge.json"))
    runs = [r for r in runs if a.overwrite or not (r / "eval.json").exists()]
    if not runs:
        return
    g = nli.Llama(a.device, a.base)
    for run in runs:
        rec = json.loads((run / "merge.json").read_text())
        g.set_update(io.load_update(run / "update.safetensors"))
        acc = {t: g.accuracy(t, test[t])[0] for t in nli.TASKS}
        g.set_update(None)
        io.save_json(run / "eval.json", {"draw": rec["draw"], "test": {"mean": sum(acc.values()) / 6, "per_task": acc}})
        print(
            f"NLI {run.name}: test {sum(acc.values()) / 6:.2f} | " + " ".join(f"{t} {v:.1f}" for t, v in acc.items()),
            flush=True,
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
