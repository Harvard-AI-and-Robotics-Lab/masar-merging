"""CLIP image encoders with LoRA experts on their attention projections (paper Sec. 5.1).

A bank holds one LoRA expert per task on the query, key, value and output projections of every block of the vision
tower (48 modules on ViT-B/32, 96 on ViT-L/14). Each task keeps its own zero-shot text head. Scores are cosine
similarities between the normalized image embedding and the unit class vectors of the head.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from . import clip_data
from .templates import TEMPLATES

BACKBONES = {"ViT-B-32": "openai/clip-vit-base-patch32", "ViT-L-14": "openai/clip-vit-large-patch14"}
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
EVAL_BATCH = {"ViT-B-32": 128, "ViT-L-14": 48}


def setup_torch():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)


def module_names(n_layers: int) -> list[str]:
    """encoder.layers.<l>.self_attn.<proj>, by layer then q, k, v, out."""
    return [f"encoder.layers.{i}.self_attn.{p}" for i in range(n_layers) for p in PROJECTIONS]


class CLIPBank:
    """Frozen CLIP model, the LoRA updates of a bank and the task heads."""

    def __init__(self, backbone: str, adapters: list[Path] | None, device: str, revision: str | None = None):
        from transformers import CLIPModel, CLIPTokenizerFast

        setup_torch()
        self.backbone, self.device = backbone, device
        self.model = CLIPModel.from_pretrained(BACKBONES[backbone], revision=revision).eval().to(device)
        self.model.requires_grad_(False)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(BACKBONES[backbone], revision=revision)
        self.names = module_names(self.model.config.vision_config.num_hidden_layers)
        self.modules = {n: self.model.vision_model.get_submodule(n) for n in self.names}
        self.W0 = {n: m.weight.detach().clone() for n, m in self.modules.items()}
        self.loras = [load_lora(a, self.names) for a in adapters or []]
        self.heads = [build_head(self.model, self.tokenizer, t, device) for t in clip_data.TASKS]
        self.eval_batch = EVAL_BATCH[backbone]

    def factors(self, name: str):
        """(U, sigma, V) of the T updates of one module (method.lora_svd)."""
        from .method import lora_svd

        B = torch.stack([lora[name][0] for lora in self.loras])
        A = torch.stack([lora[name][1] for lora in self.loras])
        return lora_svd(B, A)

    def expert(self, t: int) -> dict:
        """dense update B A of expert t in every module."""
        return {n: B @ A for n, (B, A) in self.loras[t].items()}

    @contextmanager
    def weights(self, update: dict | None, scale: float = 1.0):
        """the model with W0 + scale * update in every module, restored afterwards. update: module -> dense (d_out, d)
        or low-rank factors (L, R) with update L R^T, formed in float64 and added in float32."""
        try:
            for n, m in self.modules.items():
                if update is not None:
                    u = update[n]
                    u = u[0].to(self.device) @ u[1].to(self.device).T if isinstance(u, tuple) else u.to(self.device)
                    m.weight.data.copy_(self.W0[n] + (scale * u).to(torch.float32))
            yield self
        finally:
            for n, m in self.modules.items():
                m.weight.data.copy_(self.W0[n])

    def embed(self, px: torch.Tensor, batch: int | None = None) -> torch.Tensor:
        batch = batch or self.eval_batch
        out = []
        for b in range(0, len(px), batch):
            x = px[b : b + batch].to(self.device, torch.float32)
            emb = self.model.visual_projection(self.model.vision_model(pixel_values=x)[1])
            out.append(F.normalize(emb.float(), dim=-1))
        return torch.cat(out)

    def scores(self, t: int, px: torch.Tensor) -> torch.Tensor:
        """cosine scores (N, classes) of task t's head."""
        return self.embed(px) @ self.heads[t].T

    def token_moments(self, px: torch.Tensor, batch: int = 32) -> dict:
        """module -> uncentered second moment (d, d) of its input tokens over all tokens of the images, float64 CPU,
        with the weights currently loaded (the pretrained model for MASAR)."""
        acc, count, hooks = {}, {n: 0 for n in self.names}, []
        for n in self.names:

            def hook(mod, inp, out, n=n):
                x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                acc[n] = acc.get(n, 0) + x.T @ x
                count[n] += x.shape[0]

            hooks.append(self.modules[n].register_forward_hook(hook))
        try:
            for b in range(0, len(px), batch):
                self.model.vision_model(pixel_values=px[b : b + batch].to(self.device, torch.float32))
        finally:
            for h in hooks:
                h.remove()
        return {n: (acc[n] / count[n]).cpu() for n in self.names}

    def accuracy(self, update: dict | None, images: list, scale: float = 1.0, tasks: list[int] | None = None):
        """accuracy (%) of each task with its own head, and their mean; images: per task (pixels, labels), for the tasks
        of index `tasks` (default: all eight). Returns the scores and the per-image correctness."""
        tasks = list(range(len(images))) if tasks is None else tasks
        per_task, correct = [], []
        with self.weights(update, scale):
            for t, (px, y) in zip(tasks, images):
                ok = ((self.embed(px) @ self.heads[t].T).argmax(1).cpu() == y).numpy()
                per_task.append(100 * float(ok.mean()))
                correct.append(ok)
        names = [clip_data.TASKS[t] for t in tasks]
        return {"mean": sum(per_task) / len(per_task), "per_task": dict(zip(names, per_task))}, correct


def load_lora(adapter: Path, names: list[str]) -> dict:
    """module -> (B, A) of a PEFT LoRA adapter folder, float64 CPU, with alpha / r folded into B (dW = B A)."""
    adapter = Path(adapter)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if (adapter / "adapter_model.safetensors").exists():
        from safetensors.torch import load_file

        sd = load_file(adapter / "adapter_model.safetensors")
    else:
        sd = torch.load(adapter / "adapter_model.bin", map_location="cpu", weights_only=True)
    keys = {k.replace("base_model.model.", "").replace("vision_model.", ""): v for k, v in sd.items()}
    scale = cfg["lora_alpha"] / cfg["r"]
    out = {}
    for n in names:
        out[n] = (scale * keys[f"{n}.lora_B.weight"].double(), keys[f"{n}.lora_A.weight"].double())
    if len(keys) != 2 * len(names):
        raise ValueError(f"{adapter}: {len(keys)} LoRA tensors, expected {2 * len(names)}")
    return out


@torch.no_grad()
def build_head(model, tokenizer, task: str, device: str) -> torch.Tensor:
    """zero-shot head (classes, dim): per class, the mean of the normalized text embeddings of the templates,
    normalized. Class names are those of the Hugging Face dataset."""
    from datasets import load_dataset_builder

    s = clip_data.source(task)
    names = load_dataset_builder(s["path"], s.get("name"), revision=s["revision"]).info.features["label"].names
    rows = []
    for c in names:
        toks = tokenizer([t(c) for t in TEMPLATES[task]], padding=True, return_tensors="pt").to(device)
        e = model.text_projection(model.text_model(**toks)[1])
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.mean(dim=0)
        rows.append(e / e.norm())
    return F.normalize(torch.stack(rows).float(), dim=-1)
