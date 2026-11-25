"""Download the eight CLIP datasets from the Hugging Face Hub and preprocess the images of the paper's splits once.

    python scripts/prepare_clip_data.py --cache cache                       # every split
    python scripts/prepare_clip_data.py --cache cache --splits calibration test

The row indices come from data/clip_splits.json; labels are checked against it. `image_weight` holds the images of
the ten draws of Supp. C.2 (configs/clip/ablations/image_weight_budget.yaml).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import clip_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--splits", nargs="+", default=["calibration", "test", "calib_hparams", "image_weight"])
    ap.add_argument("--tasks", nargs="+", default=clip_data.TASKS)
    a = ap.parse_args()
    for split in a.splits:
        for task in a.tasks:
            path = clip_data.build_cache(task, split, Path(a.cache))
            print(f"{split:13s} {task:9s} {path}", flush=True)


if __name__ == "__main__":
    main()
