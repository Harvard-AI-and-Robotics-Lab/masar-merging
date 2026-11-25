"""Reference rows of the CLIP tables: the pretrained model (zero-shot) and each expert alone on its own task.

    python scripts/evaluate_clip_experts.py --banks all --device cuda:0

Writes <out>/experts/<bank>/eval.json: test accuracy of the zero-shot model and of expert t on task t (its own head).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import clip_data, io  # noqa: E402
from masar.clip import CLIPBank  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--banks", nargs="+", default=["all"])
    ap.add_argument("--splits", nargs="+", default=["test"])
    io.add_compute_args(ap)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--banks-dir")
    a = ap.parse_args()
    io.set_threads(a.threads)
    banks = io.clip_banks("all") if a.banks == ["all"] else a.banks
    for bank_name in banks:
        path = Path(a.out) / "experts" / bank_name / "eval.json"
        if path.exists():
            continue
        backbone, adapters = io.clip_bank(bank_name, a.banks_dir)
        bank = CLIPBank(backbone, adapters, a.device)
        out = {"bank": bank_name}
        for split in a.splits:
            images = [clip_data.load(t, split, Path(a.cache)) for t in clip_data.TASKS]
            zero = bank.accuracy(None, images)[0]
            alone = {
                t: bank.accuracy(bank.expert(k), [images[k]], tasks=[k])[0]["mean"]
                for k, t in enumerate(clip_data.TASKS)
            }
            out[split] = {"zero_shot": zero, "experts": {"mean": sum(alone.values()) / len(alone), "per_task": alone}}
        io.save_json(path, out)
        res = out["test"]
        print(
            f"{bank_name}: zero-shot {res['zero_shot']['mean']:.2f}, experts {res['experts']['mean']:.2f}", flush=True
        )


if __name__ == "__main__":
    main()
