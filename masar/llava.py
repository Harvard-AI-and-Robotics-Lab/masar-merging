"""LLaVA-1.5-7B with the eight LoRA experts of MM-MergeBench (paper Supp. E.3).

The experts adapt the query, key, value, output, gate, up and down projections of the 32 blocks of the language model
(224 modules) and fine-tune the vision projector. Every merge averages the projectors, as RobustMerge does; MASAR
merges the LoRA updates, applied as float32 side paths y = W0 x + L (R^T x). Prompts, image preprocessing
(expand-to-square), greedy decoding and scores follow the evaluation code of RobustMerge.

Margins (Supp. E.2-E.3). The candidates of a question are the classes or options (ScienceQA, ImageNet, multiple-choice
IconQA), or the two best distinct answers of the expert and of the pretrained model by beam search (VQAv2, OCR-VQA,
fill-in IconQA); a candidate is scored by log p(candidate + EOS | prompt). The margin of a task is the gap between its
two best candidates, averaged over its questions. Grounding (REC) and captioning (VizWiz, Flickr30k) have no
candidates: these experts are merged but left out of rho.

Data (scripts/prepare_llava_data.py): the questions of MM-MergeBench and the images of its source datasets, under one
root folder with the layout of the MM-MergeBench files; the calibration pool is data/llava/calibration.json, the
ImageNet images data/llava/imagenet.json.
"""

from __future__ import annotations

import copy
import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["ScienceQA", "VizWiz", "ImageNet", "VQAv2", "REC", "IconQA", "Flickr30k", "OCRVQA"]
TEST_FILE = {
    "ScienceQA": "ScienceQA/test.json",
    "VizWiz": "VizWiz/val.json",
    "ImageNet": "ImageNet/test.json",
    "VQAv2": "VQAv2/val.json",
    "REC": "Grounding/test.json",
    "IconQA": "IconQA/val.json",
    "Flickr30k": "Flickr30k/val_brief.json",
    "OCRVQA": "OCRVQA/test.json",
}
CAPTION_REFS = {"VizWiz": "VizWiz/val_coco_type.json", "Flickr30k": "Flickr30k/val_coco_type.json"}
INSTRUCTIONS = ("AuroraZengfh/MM-MergeBench", "21a32b0559369816f9265ac0b036e617238aa38a")
BASE = ("llava-hf/llava-1.5-7b-hf", "b234b804b114d9e37bb655e11cbbb5f5e971b7a9")
EXPERTS = {
    "ScienceQA": ("AuroraZengfh/LLaVA_7B_lora_r16_ScienceQA", "6615244215f448703b0dc40eae6949d7bddc6d81"),
    "VizWiz": ("AuroraZengfh/LLaVA_7B_lora_r16_VizWiz", "3163df5a9d8f919b672882464fc653eeb8903266"),
    "ImageNet": ("AuroraZengfh/LLaVA_7B_lora_r16_ImageNet", "665e0aee6a671443f882a59baf5c4fb3ab63cb0c"),
    "VQAv2": ("AuroraZengfh/LLaVA_7B_lora_r16_VQAv2", "a98c280f75fa4851e95d6eb8f00659a653856f88"),
    "REC": ("AuroraZengfh/LLaVA_7B_lora_r16_REC", "3fbf2e4fb3c41c31a4d08049039359601b13ad3e"),
    "IconQA": ("AuroraZengfh/LLaVA_7B_lora_r16_IconQA", "611554693f6d2633d2eab1e0a6e81928f7598264"),
    "Flickr30k": ("AuroraZengfh/LLaVA_7B_lora_r16_flickr30k", "54360868f86716123632ba6cefbdbeb9eff8bed7"),
    "OCRVQA": ("AuroraZengfh/LLaVA_7B_lora_r16_OCRVQA", "662f8fcf65c8fb5492c76a157fd409467e61534f"),
}
SYSTEM = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions."
)
SUFFIX = {  # instruction of the test prompts, added to the later questions of multi-question training images
    "VQAv2": "\nAnswer the question using a single word or phrase.",
    "OCRVQA": "\nWhen the provided information is insufficient, respond with 'Unanswerable'.\n"
    "Answer each question using a single word or phrase.",
    "ImageNet": "\nAnswer the question using a single word or phrase.",
    "IconQA": "\nAnswer the question using a single word or phrase.",
}
IMAGENET_CHOICES = (  # RobustMerge, llava/eval/model_vqa_cc_imagenet.py
    "Choose an answer from the choices below: Doormat, Pomeranian, Chime, Golden retriever, Garden spider, Piggy bank, "
    "Walker hound, Castle, Chimpanzee, Sunscreen, Projectile, Accordion, Hand blower, Stupa, Kimono, German shepherd, "
    "Mouse, Maillot, Rotisserie, Earthstar, Television, Banjo, Jaguar, Cock, Goblet, Organ, Mortarboard, Hard disc, "
    "Red-backed sandpiper, Valley, Bow tie, Desk, Shopping basket, Marmoset, Mantis, Tiger beetle, Meat loaf, "
    "Curly-coated retriever, American black bear, Hyena, Spatula, Toaster, Cucumber, Espresso maker, Irish terrier, "
    "Fig, Tennis ball, Thatch, Spotted salamander, Dandie dinmont, Dalmatian, Sealyham terrier, Jack-o'-lantern, "
    "Hamper, Eggnog, Gordon setter, Water ouzel, Afghan hound, Sloth bear, Teapot, Standard poodle, Sunglass, "
    "Leafhopper, Barometer, Recreational vehicle, Cabbage butterfly, Poncho, Lampshade, Agaric, Koala, African "
    "crocodile, Envelope, Carpenter's kit, Old english sheepdog, Chocolate sauce, Dough, Bucket, Microphone, Lorikeet, "
    "Paddle, Crane2, Hip, Quail, Pickup, Beer glass, Face powder, Rottweiler, Tub, Head cabbage, Swing, Malamute, "
    "Damselfly, Hartebeest, Gondola, Hog, Web site, Whippet, Gasmask, Lemon, Bernese mountain dog."
)
MAX_NEW = {
    "Flickr30k": 48,
    "VizWiz": 48,
    "REC": 32,
    "OCRVQA": 64,
    "ScienceQA": 8,
    "IconQA": 16,
    "ImageNet": 24,
    "VQAv2": 16,
}
MODS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]
N_LAYERS, N_IMAGE_TOKENS = 32, 576
BEAMS, BEAMS_WIDE = 4, 8


def module_names(layer: int | None = None) -> list[str]:
    layers = range(N_LAYERS) if layer is None else [layer]
    return [f"layers.{i}.{m}" for i in layers for m in MODS]


def input_key(name: str) -> str:
    """the module whose input a module shares (q, k, v; gate, up)."""
    return name.replace("k_proj", "q_proj").replace("v_proj", "q_proj").replace("up_proj", "gate_proj")


@lru_cache(maxsize=None)
def instructions(root: str, rel: str):
    return json.loads((Path(root) / "instructions" / "Seen_data" / rel).read_text())


def test_rows(task: str, root: str) -> list[dict]:
    """the scored test rows of a task: id, image (absolute path), prompt text, answer."""
    data = instructions(root, TEST_FILE[task])
    if task == "ImageNet":
        keep = set(json.loads((ROOT / "data/llava/imagenet.json").read_text())["test"])
        data = [dict(x, image=f"ImageNet_withlabel/val/{x['question_id']}") for x in data if x["question_id"] in keep]
    rows = []
    for x in data:
        text = x["text"]
        if task == "ImageNet":
            text = text.split("\n")[0] + "\n" + IMAGENET_CHOICES
        image = x.get("image")
        rows.append(
            dict(
                id=str(x["question_id"]),
                task=task,
                text=text,
                answer=x.get("answer", x.get("answer_bbox")),
                image=str(Path(root) / "datasets" / image.lstrip("./")) if image else None,
            )
        )
    return rows


def calibration_rows(task: str, root: str, draw: int, budget: int, first_question_only: bool = False) -> list[dict]:
    """unlabeled calibration rows: image `draw` of the pool (budget 1) or the first `budget` images, with their
    questions (at most 8 each, or the first one)."""
    pool = json.loads((ROOT / "data/llava/calibration.json").read_text())["tasks"][task]
    images = [pool[draw]] if budget == 1 else pool[:budget]
    rows = []
    for x in images:
        for j, q in enumerate(x["questions"][: 1 if first_question_only else 8]):
            q = q.replace("<image>\n", "").replace("<image>", "").strip("\n")
            if (j > 0 or task == "OCRVQA") and SUFFIX.get(task) and SUFFIX[task].strip() not in q:
                q = q.rstrip("\n") + SUFFIX[task]
            rows.append(dict(id=f"{x['id']}#{j}", task=task, text=q, image=str(Path(root) / "datasets" / x["image"])))
    return rows


@lru_cache(maxsize=None)
def imagenet_names(root: str) -> tuple:
    """the class names of the ImageNet expert, as answered in its training set."""
    return tuple(sorted({x["conversations"][1]["value"] for x in instructions(root, "ImageNet/train.json")}))


def prompt(text: str, has_image: bool) -> str:
    return f"{SYSTEM} USER: {('<image>' + chr(10) + text) if has_image else text} ASSISTANT:"


def expand2square(img, background):
    from PIL import Image

    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    out = Image.new(img.mode, (s, s), background)
    out.paste(img, (0, (s - h) // 2) if w > h else ((s - w) // 2, 0))
    return out


class LLaVA:
    """LLaVA-1.5-7B in float16 with float32 side paths, the eight experts and the vision projectors."""

    def __init__(self, device: str = "cuda:0"):
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        torch.set_grad_enabled(False)
        base = snapshot_download(BASE[0], revision=BASE[1])
        self.device = device
        self.model = LlavaForConditionalGeneration.from_pretrained(base, dtype=torch.float16).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(base)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        self.eos = self.tok.eos_token_id
        named = dict(self.model.named_modules())
        prefix = next(k for k in named if k.endswith("layers.0.self_attn.q_proj") and "language" in k)
        self.prefix = prefix[: -len("layers.0.self_attn.q_proj")]
        self.mods = {n: named[self.prefix + n] for n in module_names()}
        self.layers = [named[self.prefix + f"layers.{i}"] for i in range(N_LAYERS)]
        self.proj = named[next(k for k in named if k.endswith("multi_modal_projector"))]
        self.proj_base = {k: v.detach().clone() for k, v in self.proj.state_dict().items()}
        self.background = tuple(int(255 * x) for x in self.proc.image_processor.image_mean)
        self.branch, self.pixels, self.experts = {}, {}, {}
        for n, m in self.mods.items():
            m.register_forward_hook(self._hook(n))

    def _hook(self, name):
        def hook(mod, inp, out):
            b = self.branch.get(name)
            if b is None:
                return out
            L, R = b
            return out + ((inp[0].float() @ R) @ L.T).to(out.dtype)

        return hook

    def set_branch(self, update: dict | None, projector: dict | None = None):
        """update: module -> (L, R) with dW = L R^T (None: the pretrained model); projector: state dict (None: base)."""
        self.branch = {
            n: (L.to(self.device, torch.float32), R.to(self.device, torch.float32))
            for n, (L, R) in (update or {}).items()
        }
        sd = projector if projector is not None else self.proj_base
        self.proj.load_state_dict({k: v.to(self.proj_base[k].dtype) for k, v in sd.items()})

    def expert(self, task: str):
        """({module: (B, A^T)} in float32 with alpha / r folded into B, projector state dict) of one expert."""
        if task not in self.experts:
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(EXPERTS[task][0], revision=EXPERTS[task][1]))
            cfg = json.loads((path / "adapter_config.json").read_text())
            scale = cfg["lora_alpha"] / cfg["r"]
            sd = torch.load(path / "adapter_model.bin", map_location="cpu", weights_only=True)
            lora = {}
            for k, A in sd.items():
                if k.endswith("lora_A.weight"):
                    n = k[len("base_model.model.model.") : -len(".lora_A.weight")]
                    lora[n] = (scale * sd[k.replace("lora_A", "lora_B")].float(), A.float().T.contiguous())
            extra = torch.load(path / "non_lora_trainables.bin", map_location="cpu", weights_only=True)
            proj = {
                f"linear_{i + 1}.{p}": extra[f"base_model.model.model.mm_projector.{2 * i}.{p}"]
                for i in range(2)
                for p in ("weight", "bias")
            }
            self.experts[task] = (lora, proj)
        return self.experts[task]

    def average_projector(self) -> dict:
        ps = [self.expert(t)[1] for t in TASKS]
        return {k: sum(p[k].float() for p in ps) / len(ps) for k in ps[0]}

    def _pixels(self, path: str) -> torch.Tensor:
        if path not in self.pixels:
            from PIL import Image

            img = expand2square(Image.open(path).convert("RGB"), self.background)
            px = self.proc.image_processor(images=img, return_tensors="pt")["pixel_values"][0].to(torch.float16)
            if len(self.pixels) > 4096:
                self.pixels.clear()
            self.pixels[path] = px
        return self.pixels[path]

    def inputs(self, rows: list[dict], suffix: str = "") -> dict:
        """left-padded batch of rows that all have an image or all have none."""
        has = rows[0].get("image") is not None
        texts = [prompt(r["text"], has) + suffix for r in rows]
        if has:
            texts = [t.replace("<image>", "<image>" * N_IMAGE_TOKENS) for t in texts]
        enc = {k: v.to(self.device) for k, v in self.tok(texts, return_tensors="pt", padding=True).items()}
        if has:
            enc["pixel_values"] = torch.stack([self._pixels(r["image"]) for r in rows]).to(self.device)
        return enc

    def generate(self, rows: list[dict], batch: int = 24) -> list[str]:
        """greedy answers in batches, rows with an image first; a batch that would mix rows with and without an image
        is cut, and its remaining rows are answered one at a time. Answers are returned in the input order."""
        order = sorted(range(len(rows)), key=lambda i: (rows[i].get("image") is None, i))
        out = [None] * len(rows)

        def run(idx):
            enc = self.inputs([rows[i] for i in idx])
            gen = self.model.generate(
                **enc, do_sample=False, max_new_tokens=MAX_NEW[rows[idx[0]]["task"]], pad_token_id=self.tok.pad_token_id
            )
            for i, t in zip(idx, self.tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)):
                out[i] = t.strip()

        for lo in range(0, len(order), batch):
            idx = order[lo : lo + batch]
            same = [i for i in idx if (rows[i].get("image") is None) == (rows[idx[0]].get("image") is None)]
            n = next((k for k, i in enumerate(idx) if i not in same), len(idx))
            run(idx[:n])
            for i in idx[n:]:
                run([i])
        return out

    def beam_answers(self, row: dict, width: int) -> list[str]:
        enc = self.inputs([row])
        gen = self.model.generate(
            **enc,
            do_sample=False,
            num_beams=width,
            num_return_sequences=width,
            max_new_tokens=MAX_NEW[row["task"]],
            early_stopping=True,
            pad_token_id=self.tok.pad_token_id,
        )
        return [t.strip() for t in self.tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)]

    def score(self, row: dict, candidates: list[str], chunk: int = 40) -> list[float]:
        """log p(candidate + EOS | prompt): one prefill, the candidates in chunks on copies of its cache."""
        enc = self.inputs([row])
        ids = enc["input_ids"]
        extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        o = self.model(input_ids=ids, attention_mask=enc["attention_mask"], use_cache=True, **extra)
        first = torch.log_softmax(o.logits[0, -1].float(), -1)
        text = prompt(row["text"], row.get("image") is not None)
        p_ids = self.tok(text, add_special_tokens=True)["input_ids"]
        conts = []
        for c in candidates:
            full = self.tok(text + " " + c, add_special_tokens=True)["input_ids"]
            tail = (
                full[len(p_ids) :]
                if full[: len(p_ids)] == p_ids
                else self.tok(" " + c, add_special_tokens=False)["input_ids"]
            )
            conts.append(tail + [self.eos])
        out = []
        for lo in range(0, len(conts), chunk):
            cs = conts[lo : lo + chunk]
            width = max(len(c) for c in cs)
            cont = torch.tensor([c + [self.eos] * (width - len(c)) for c in cs], device=ids.device)
            cache = copy.deepcopy(o.past_key_values)
            cache.batch_repeat_interleave(len(cs))
            mask = torch.ones(len(cs), ids.shape[1] + width, dtype=enc["attention_mask"].dtype, device=ids.device)
            lp = torch.log_softmax(
                self.model(input_ids=cont, attention_mask=mask, past_key_values=cache, use_cache=True).logits.float(),
                -1,
            )
            for j, c in enumerate(cs):
                out.append(float(first[c[0]]) + sum(float(lp[j, k - 1, c[k]]) for k in range(1, len(c))))
            del cache
        return out


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower().strip().replace("_", " ").replace("-", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def question_candidates(row: dict, root: str):
    """("closed", candidates), ("open", None) for beam-search candidates, or (None, None) without candidates."""
    t = row["task"]
    if t == "ScienceQA":
        return "closed", re.findall(r"^([A-E])\. ", row["text"], re.M)
    if t == "IconQA" and "option's letter" in row["text"]:
        return "closed", re.findall(r"^(\d+)\. ", row["text"], re.M)
    if t == "ImageNet":
        return "closed", list(imagenet_names(root))
    if t in ("VQAv2", "OCRVQA", "IconQA"):
        return "open", None
    return None, None


def top_distinct(answers, k: int = 2) -> list[str]:
    seen, out = set(), []
    for a in answers:
        n = norm(a)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
        if len(out) == k:
            break
    return out


def gap(scores: dict) -> float:
    """best minus second best score; with a single candidate, its log-odds."""
    v = sorted(scores.values(), reverse=True)
    if len(v) >= 2:
        return v[0] - v[1]
    s = min(v[0], -1e-12)
    return s - math.log(max(1.0 - math.exp(s), 1e-12))


def canonical(g: LLaVA, row: dict, surfaces: list[str], chunk: int) -> dict:
    """candidate scores with the surface forms of one normalized answer merged (log-sum-exp)."""
    out = {}
    for s, v in zip(surfaces, g.score(row, surfaces, chunk=chunk)):
        n = norm(s)
        out[n] = float(np.logaddexp(out[n], v)) if n in out else v
    return out


def margins(g: LLaVA, task: str, rows: list[dict], root: str):
    """(m_t, m0_t): mean gap of expert t (with its projector) and of the pretrained model; None without candidates."""
    lora, proj = g.expert(task)
    m, m0 = [], []
    for row in rows:
        kind, cands = question_candidates(row, root)
        if kind is None:
            return None
        if kind == "open":
            for width in (BEAMS, BEAMS_WIDE):
                g.set_branch(lora, proj)
                ea = g.beam_answers(row, width)
                g.set_branch(None)
                ba = g.beam_answers(row, width)
                keep = set(top_distinct(ea) + top_distinct(ba))
                if len(keep) >= 2:
                    break
            cands = sorted({a for a in ea + ba if norm(a) in keep})
            if len(cands) > 8:  # one surface per normalized answer
                seen = set()
                cands = [a for a in cands if not (norm(a) in seen or seen.add(norm(a)))]
        chunk = 12 if task == "ImageNet" else 40
        g.set_branch(lora, proj)
        m.append(gap(canonical(g, row, cands, chunk)))
        g.set_branch(None)
        m0.append(gap(canonical(g, row, cands, chunk)))
    return float(np.mean(m)), float(np.mean(m0))


class _Stop(Exception):
    pass


def _to(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(_to(v, device) for v in x)
    if isinstance(x, dict):
        return {k: _to(v, device) for k, v in x.items()}
    return x


class Streamer:
    """Runs calibration sequences (prompt + answer + EOS) through the decoder blocks one block at a time, so that the
    second moments of all module inputs of a block are gathered in one pass of that block."""

    def __init__(self, g: LLaVA):
        self.g = g

    def start(self, rows: list[dict], answers: list[str]) -> list[list]:
        """input of block 0 and block arguments of every sequence, with the current branches and projector."""
        seqs = []
        for row, ans in zip(rows, answers):
            enc = self.g.inputs([row], suffix=" " + ans + self.g.tok.eos_token)
            rec = {}

            def pre(mod, args, kwargs):
                rec["h"] = _to(args[0], "cpu")
                rec["kw"] = _to({k: v for k, v in kwargs.items() if k != "past_key_values"}, "cpu")
                raise _Stop()

            handle = self.g.layers[0].register_forward_pre_hook(pre, with_kwargs=True)
            try:
                self.g.model(**enc, use_cache=False)
            except _Stop:
                pass
            finally:
                handle.remove()
            seqs.append([rec["h"], rec["kw"]])
        return seqs

    def block(self, layer: int, seqs: list[list]) -> dict:
        """runs block `layer` on every sequence (in place); returns {input key: second moment (d, d), float64 CPU}."""
        keys = sorted({input_key(n) for n in module_names(layer)})
        S, count, handles = {}, {k: 0 for k in keys}, []
        for k in keys:

            def hook(mod, args, k=k):
                x = args[0].reshape(-1, args[0].shape[-1]).double()
                S[k] = S.get(k, 0) + x.T @ x
                count[k] += x.shape[0]

            handles.append(self.g.mods[k].register_forward_pre_hook(hook))
        try:
            for s in seqs:
                out = self.g.layers[layer](s[0].to(self.g.device), **_to(s[1], self.g.device))
                s[0] = _to(out if torch.is_tensor(out) else out[0], "cpu")
        finally:
            for h in handles:
                h.remove()
        return {k: (S[k] / count[k]).cpu() for k in keys}


def _iou(b1, b2) -> float:
    x1, y1, x2, y2 = b1
    u1, v1, u2, v2 = b2
    inter = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - inter
    return inter / union if union > 0 else 0


def score_row(task: str, row: dict, pred: str) -> int:
    """1 if the prediction is correct, with the rules of RobustMerge (llava/eval/eval_*.py); VQAv2 and IconQA accept
    one trailing '.'."""
    a = row["answer"]
    if task == "ScienceQA":
        opts = ["A", "B", "C", "D", "E"]
        if pred in opts:
            choice = pred
        elif len(pred) >= 3 and pred[0] in opts and pred[1:3] == ". ":
            choice = pred[0]
        else:
            found = re.findall(r"The answer is ([A-Z]).", pred)
            choice = found[0] if len(found) == 1 else "FAILED"
        return int(choice == a)
    if task == "ImageNet":
        return int(a.upper() in pred.upper() or pred.upper() in a.upper())
    if task in ("VQAv2", "IconQA"):
        p = pred.strip()
        p = p[:-1].strip() if p.endswith(".") else p
        return int(p.upper() == a.upper())
    if task == "OCRVQA":
        return 0 if "Unanswerable" in pred else int(pred.lower() == a.lower())
    if task == "REC":
        gt = [float(x) for x in a.replace("[", "").replace("]", "").split(",")]
        try:
            box = [float(x) for x in pred.replace("[", "").replace("]", "")[1:-1].split(",")]
        except ValueError:
            return 0
        return int(len(box) == 4 and _iou(box, gt) > 0.5)
    raise ValueError(task)


def caption_score(task: str, rows: list[dict], preds: list[str], root: str) -> float:
    """mean of BLEU-1 to 4, METEOR, ROUGE-L and CIDEr (x100) against the reference captions (pycocoevalcap)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    position = {str(x["question_id"]): i + 1 for i, x in enumerate(instructions(root, TEST_FILE[task]))}
    refs = {}
    for a in instructions(root, CAPTION_REFS[task])["annotations"]:
        refs.setdefault(a["image_id"], []).append({"caption": a["caption"]})
    ids = [position[r["id"]] for r in rows]
    tok = PTBTokenizer()
    gts = tok.tokenize({i: refs[i] for i in ids})
    res = tok.tokenize({i: [{"caption": p}] for i, p in zip(ids, preds)})
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    parts = list(bleu) + [
        Meteor().compute_score(gts, res)[0],
        Rouge().compute_score(gts, res)[0],
        Cider().compute_score(gts, res)[0],
    ]
    return 100 * sum(parts) / len(parts)


def evaluate_task(g: LLaVA, task: str, root: str) -> dict:
    rows = test_rows(task, root)
    preds = g.generate(rows)
    if task in CAPTION_REFS:
        return {"n": len(rows), "score": caption_score(task, rows, preds, root)}
    return {"n": len(rows), "score": 100 * sum(score_row(task, r, p) for r, p in zip(rows, preds)) / len(rows)}
