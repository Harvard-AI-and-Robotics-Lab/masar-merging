"""Download the MM-MergeBench questions and the images that the LLaVA experiments use, from public sources.

    python scripts/prepare_llava_data.py --root llava_data
    python scripts/prepare_llava_data.py --root llava_data --tasks ScienceQA ImageNet

Writes <root>/instructions/Seen_data/... (Hugging Face AuroraZengfh/MM-MergeBench) and <root>/datasets/<image path>,
with the image paths of the MM-MergeBench files. Only the test images and the calibration images are fetched:
COCO 2014 (VQAv2, REC), ScienceQA, IconQA, VizWiz, Flickr30k, OCR-VQA and ImageNet (validation images of
clip-benchmark/wds_imagenet1k, listed in data/llava/imagenet.json). About 15 GB of images.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masar import llava  # noqa: E402

ZIPS = {
    "ScienceQA": "https://scienceqa.s3.us-west-1.amazonaws.com/images/{split}.zip",
    "IconQA": "https://iconqa2021.s3.us-west-1.amazonaws.com/iconqa_data.zip",
    "VizWiz": "https://vizwiz.cs.colorado.edu/VizWiz_final/images/{split}.zip",
    "Flickr30k": "https://huggingface.co/datasets/nlphuji/flickr30k/resolve/2b239befc81b6e3f035ce6bd52f5f4d60f5625f7/"
    "flickr30k-images.zip",
}
OCR_VQA = ("howard-hou/OCR-VQA", "88234cc092c5f6d199b5cf3b471e3b490a69c07b")


def needed(task: str, root: str) -> list[str]:
    """image paths (relative to <root>/datasets) of the test rows and of the calibration pool of a task."""
    rows = llava.test_rows(task, root) + [r for d in range(64) for r in llava.calibration_rows(task, root, d, 1)]
    base = str(Path(root) / "datasets") + os.sep
    return sorted({r["image"][len(base) :] for r in rows if r.get("image")})


def missing(paths: list[str], root: str) -> list[str]:
    return [p for p in paths if not (Path(root) / "datasets" / p).exists()]


def save(root: str, rel: str, data: bytes):
    path = Path(root) / "datasets" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def coco(paths: list[str], root: str):
    def get(rel):
        split = "train2014" if "train2014" in rel else "val2014"
        with urllib.request.urlopen(f"http://images.cocodataset.org/{split}/{os.path.basename(rel)}") as r:
            save(root, rel, r.read())

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, paths))


def from_zip(task: str, paths: list[str], root: str):
    from remotezip import RemoteZip

    groups = defaultdict(list)
    for rel in paths:
        split = next((s for s in ("train", "val", "test") if f"/{s}/" in rel), "")
        groups[ZIPS[task].format(split=split)].append(rel)
    for url, rels in groups.items():
        with RemoteZip(url) as z:
            names = z.namelist()
            by_base = {os.path.basename(n): n for n in names}
            members = set(names)
            for rel in rels:
                if task == "IconQA":
                    member = rel[len("IconQA/") :]
                elif task == "ScienceQA":
                    member = rel.split("/images/")[1]
                    member = member if member in members else member.split("/", 1)[0] + "/" + member.split("/", 1)[1]
                else:
                    member = by_base[os.path.basename(rel)]
                save(root, rel, z.read(member))


def ocr_vqa(paths: list[str], root: str):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    want = {os.path.basename(p)[: -len(".jpg")]: p for p in paths}
    files = [
        f.rfilename
        for f in HfApi().dataset_info(OCR_VQA[0], revision=OCR_VQA[1]).siblings
        if f.rfilename.endswith(".parquet")
    ]
    for name in sorted(files, key=lambda f: not f.startswith("data/test")):
        if not want:
            break
        f = pq.ParquetFile(hf_hub_download(OCR_VQA[0], name, repo_type="dataset", revision=OCR_VQA[1]))
        for group in range(f.num_row_groups):
            for r in f.read_row_group(group, columns=["image", "image_id"]).to_pylist():
                if r["image_id"] in want:
                    save(root, want.pop(r["image_id"]), r["image"]["bytes"])


def imagenet(paths: list[str], root: str):
    from huggingface_hub import hf_hub_download

    spec = json.loads((llava.ROOT / "data/llava/imagenet.json").read_text())
    by_shard = defaultdict(dict)
    for rel in paths:
        shard, member = spec["images"][rel]
        by_shard[shard][member] = rel
    for shard, members in by_shard.items():
        path = hf_hub_download(
            "clip-benchmark/wds_imagenet1k", f"test/{shard}", repo_type="dataset", revision=spec["revision"]
        )
        with tarfile.open(path) as tf:
            for m in tf.getmembers():
                if m.name in members:
                    save(root, members[m.name], tf.extractfile(m).read())


SOURCE = {"VQAv2": coco, "REC": coco, "OCRVQA": ocr_vqa, "ImageNet": imagenet}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tasks", nargs="+", default=llava.TASKS)
    a = ap.parse_args()
    from huggingface_hub import snapshot_download

    snapshot_download(
        llava.INSTRUCTIONS[0],
        repo_type="dataset",
        revision=llava.INSTRUCTIONS[1],
        allow_patterns=["Seen_data/*"],
        local_dir=str(Path(a.root) / "instructions"),
    )
    for task in a.tasks:
        todo = missing(needed(task, a.root), a.root)
        if todo:
            fetch = SOURCE.get(task)
            fetch(todo, a.root) if fetch else from_zip(task, todo, a.root)
        left = missing(needed(task, a.root), a.root)
        print(
            f"{task}: {len(needed(task, a.root)) - len(left)} images" + (f", {len(left)} missing" if left else ""),
            flush=True,
        )


if __name__ == "__main__":
    main()
