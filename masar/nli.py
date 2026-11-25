"""Llama-3-8B with the six NLI LoRA experts of KnOTS (paper Sec. 5.4, Supp. E.1).

The base model stays in bfloat16. Every expert or merge is applied as a float32 low-rank side path,
y = W0 x + L (R^T x), on the query, key, value and output projections of the 32 blocks (forward hooks). Each task has
its own 3-way score head (from its adapter), read at the last non-padding token; the inactive output of QNLI and RTE
(1) and of SciTail (2) is masked. A sentence pair is tokenized as in KnOTS: tokenizer(text A, text B), right padding
with token 128001.

Splits (data/nli/<task>.json, row indices into the official Hugging Face files, as the KnOTS code splits them):
  test     the KnOTS test split (SNLI, SICK, SciTail: the official test file; MNLI, QNLI, RTE: part of the official
           validation file), 29,216 rows
  draws    five lots of 64 unlabeled training pairs per task; one pair per task is the first pair of the lot
  pick     128 labeled rows per task of the KnOTS validation split (lambda chosen on labels)
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["snli", "mnli", "sick", "qnli", "rte", "scitail"]
MASK = {"snli": None, "mnli": None, "sick": None, "qnli": 1, "rte": 1, "scitail": 2}
PAD = 128001
FIELDS = {
    "snli": ("premise", "hypothesis"),
    "mnli": ("text1", "text2"),
    "sick": ("sentence_A", "sentence_B"),
    "qnli": ("text1", "text2"),
    "rte": ("text1", "text2"),
    "scitail": ("premise", "hypothesis"),
}
SOURCES = {
    "snli": ("stanfordnlp/snli", "plain_text", "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b"),
    "mnli": ("SetFit/mnli", None, "1c01c732e1efb5d5090c5618276c010aecebefa3"),
    "sick": ("RobZamp/sick", None, "refs/convert/parquet"),
    "qnli": ("SetFit/qnli", None, "e08ed8239c319cf7f2d2ab393d1b90e276c39570"),
    "rte": ("SetFit/rte", None, "23f2a468b9bc13030f5595a2e5f9307cb165280c"),
    "scitail": ("allenai/scitail", "tsv_format", "0cc4353235b289165dfde1c7c5d1be983f99ce44"),
}
TEST_FILE = {
    "snli": "test",
    "mnli": "validation",
    "sick": "test",
    "qnli": "validation",
    "rte": "validation",
    "scitail": "test",
}
BASE = ("NousResearch/Meta-Llama-3-8B", "315b20096dc791d381d514deb5f8bd9c8d6d3061")  # = meta-llama/Meta-Llama-3-8B
ADAPTERS = {
    "snli": "10335f51d913b376b81f07bd9a17f38fc73727cf",
    "mnli": "962c70ebc7382f07093b5e3c965d755b89ded6d6",
    "sick": "89a35afd6570e3666875923f6444a91028198783",
    "qnli": "52af9dacf2f707228fe4124790ab8e0cbf2161ea",
    "rte": "9bc8e2e5482b0047ee66a12aad442f76440a8ad3",
    "scitail": "698204c50d50b90b25d85e2db7ffdef5da03b75a",
}
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")


@lru_cache(maxsize=None)
def _split(task: str, split: str):
    from datasets import load_dataset

    path, name, rev = SOURCES[task]
    if task == "sick":  # the parquet conversion of the dataset (it has a loading script)
        files = f"hf://datasets/{path}@{rev.replace('/', '%2F')}/default/{split}/0000.parquet"
        return load_dataset("parquet", data_files={split: files}, split=split)
    return load_dataset(path, name, split=split, revision=rev)


@lru_cache(maxsize=None)
def manifest(task: str) -> dict:
    return json.loads((ROOT / "data" / "nli" / f"{task}.json").read_text())


def label(task: str, y):
    """KnOTS label of a raw label: QNLI/RTE 1 -> 2 (output 1 masked); SciTail entails -> 0, neutral -> 1."""
    if task == "scitail":
        return {"entails": 0, "neutral": 1}[y]
    return 2 if task in ("qnli", "rte") and y == 1 else y


def text_hash(a: str, b: str) -> str:
    return hashlib.sha256(json.dumps([a, b], ensure_ascii=False).encode()).hexdigest()


def test_rows(task: str) -> list:
    """(text A, text B, label) of the KnOTS test split."""
    ds, (a, b) = _split(task, TEST_FILE[task]), FIELDS[task]
    sub = ds.select(manifest(task)["test_index"])
    return [(r[a], r[b], label(task, r["label"])) for r in sub]


def pick_rows(task: str) -> list:
    """(text A, text B, label) of the 128 labeled KnOTS-validation rows, checked against the manifest."""
    ds, (a, b) = _split(task, "validation"), FIELDS[task]
    out = []
    for e in manifest(task)["pick"]:
        r = ds[e["index"]]
        if text_hash(r[a], r[b]) != e["sha256"]:
            raise RuntimeError(f"{task} validation row {e['index']} differs from data/nli/{task}.json")
        out.append((r[a], r[b], label(task, r["label"])))
    return out


def calibration_pairs(task: str, draw: int, budget: int) -> list:
    """the first `budget` unlabeled training pairs of a draw (text columns only)."""
    ds, (a, b) = _split(task, "train"), FIELDS[task]
    out = []
    for e in manifest(task)["draws"][draw][:budget]:
        r = ds[e["index"]]
        if text_hash(r[a], r[b]) != e["sha256"]:
            raise RuntimeError(f"{task} train row {e['index']} differs from data/nli/{task}.json")
        out.append((r[a], r[b]))
    return out


class Llama:
    """bf16 Llama-3-8B with float32 side paths, the six task heads and the six LoRA experts."""

    def __init__(self, device: str = "cuda:0", base: str | None = None):
        """base: a local copy of Meta-Llama-3-8B (default: downloaded from the Hugging Face Hub)."""
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, LlamaForSequenceClassification

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_grad_enabled(False)
        self.dev = device
        base = base or snapshot_download(BASE[0], revision=BASE[1], allow_patterns=["*.json", "*.safetensors"])
        self.tok = AutoTokenizer.from_pretrained(base, padding_side="right")
        self.tok.pad_token_id = PAD
        self.model = LlamaForSequenceClassification.from_pretrained(base, num_labels=3, dtype=torch.bfloat16).to(device)
        self.model.eval()
        self.model.config.pad_token_id = PAD
        self.model.config.use_cache = False
        self.names, self.mods = [], {}
        for i, layer in enumerate(self.model.model.layers):
            for p in PROJ:
                n = f"model.layers.{i}.self_attn.{p}"
                self.names.append(n)
                self.mods[n] = getattr(layer.self_attn, p)
                self.mods[n].register_forward_hook(self._hook(n))
        self.side, self.stats, self.mask = {}, None, None
        self.heads, self.experts = {}, {}
        for t in TASKS:
            path = Path(snapshot_download(f"hoffman-lab/KnOTS-Llama3_8B_lora_R16_{t}", revision=ADAPTERS[t]))
            cfg = json.loads((path / "adapter_config.json").read_text())
            scale = cfg["lora_alpha"] / cfg["r"]
            sd = torch.load(path / "adapter_model.bin", map_location="cpu", weights_only=True)
            self.heads[t] = sd["base_model.model.score.weight"].to(device, torch.bfloat16)
            self.experts[t] = {
                n: (
                    scale * sd[f"base_model.model.{n}.lora_B.weight"].double(),
                    sd[f"base_model.model.{n}.lora_A.weight"].double(),
                )
                for n in self.names
            }

    def _hook(self, name):
        def hook(mod, inp, out):
            x = inp[0]
            if self.stats is not None and name.endswith(("q_proj", "o_proj")):  # q, k and v read the same input
                z = x[self.mask.bool()].float()
                acc, n = self.stats.get(name, (0, 0))
                self.stats[name] = (acc + z.T @ z, n + z.shape[0])
            side = self.side.get(name)
            if side is not None:
                L, R = side
                out = out + ((x.float() @ R) @ L.T).to(out.dtype)
            return out

        return hook

    def set_update(self, update: dict | None, scale: float = 1.0):
        """update: module -> (L, R) with dW = L R^T; None for the pretrained model."""
        self.side = {
            n: ((scale * L).to(self.dev, torch.float32), R.to(self.dev, torch.float32))
            for n, (L, R) in (update or {}).items()
        }

    def expert_update(self, task: str) -> dict:
        return {n: (B, A.T) for n, (B, A) in self.experts[task].items()}

    def batches(self, pairs, bs: int):
        enc = [self.tok(a, b, truncation=True, max_length=2000)["input_ids"] for a, b in pairs]
        order = sorted(range(len(pairs)), key=lambda j: len(enc[j]))
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            L = max(len(enc[j]) for j in idx)
            ids = torch.full((len(idx), L), PAD, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, : len(enc[j])] = torch.tensor(enc[j])
                att[r, : len(enc[j])] = 1
            yield idx, ids.to(self.dev), att.to(self.dev)

    def logits(self, task: str, ids, att):
        """masked float32 logits of the head of `task` at the last non-padding token."""
        self.mask = att
        h = self.model.model(input_ids=ids, attention_mask=att).last_hidden_state
        last = h[torch.arange(len(ids), device=self.dev), att.sum(1) - 1]
        lg = F.linear(last, self.heads[task]).float()
        if MASK[task] is not None:
            lg[:, MASK[task]] = -float("inf")
        return lg

    def scores(self, task: str, pairs, bs: int = 16, moments: bool = False):
        """per pair, the scores of the active outputs; with moments, module -> second moment (d, d) of its input over
        the non-padding tokens (q, k and v share the input of q_proj)."""
        out = [None] * len(pairs)
        self.stats = {} if moments else None
        active = [i for i in range(3) if i != MASK[task]]
        for idx, ids, att in self.batches(pairs, bs):
            lg = self.logits(task, ids, att)
            for r, j in enumerate(idx):
                out[j] = lg[r, active].tolist()
        stats, self.stats = self.stats, None
        if not moments:
            return out, None
        mean = {k: (acc / cnt).cpu() for k, (acc, cnt) in stats.items()}
        return out, {n: mean[n.replace("k_proj", "q_proj").replace("v_proj", "q_proj")] for n in self.names}

    def accuracy(self, task: str, rows, bs: int = 32):
        """(accuracy %, per-row correctness) on (text A, text B, label) rows."""
        y = torch.tensor([r[2] for r in rows])
        pred = torch.empty(len(rows), dtype=torch.long)
        for idx, ids, att in self.batches([(a, b) for a, b, _ in rows], bs):
            pred[idx] = self.logits(task, ids, att).argmax(1).cpu()
        ok = pred == y
        return 100 * float(ok.float().mean()), ok.numpy()
