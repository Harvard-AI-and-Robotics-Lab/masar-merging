# MASAR: Margin-Aware Spectral Adaptation for LoRA merging

Code of the paper *Let Expert Confidence Guide LoRA Merging: Margin-Aware Spectral Adaptation*.

![MASAR](assets/fig1_overview.png)

The best way to merge LoRA experts depends on the experts themselves, and in particular on their confidence. Less
confident experts merge best when their spectrum is fully flattened, more confident ones when they keep more of it.
MASAR takes this into account: it measures the confidence of the experts with their margin (the gap between their two
highest class scores) on one unlabeled input per task, and adapts the merge to it, in closed form, without labels,
training or hyperparameter search.

For each adapted weight matrix, let $`\Delta W_t = U_t \mathrm{diag}(\sigma_t) V_t^\top`$ be the update of expert
$`t`$ (Eq. 1), $`m_t`$ and $`m^0_t`$ the margins of the expert and of the pretrained model on the input of task $`t`$,
and $`\hat\Sigma_t`$ the token moments of this input. MASAR

1. **sets the flattening from the margins** (Eqs. 8-9),

   ```math
   \rho = \Big(\prod_{t=1}^{T} \frac{m_t}{m^0_t}\Big)^{1/T}, \qquad p = \frac{3}{4} \max\Big(0,\ 1 - \frac{1}{\rho}\Big);
   ```

2. **flattens each expert** while keeping its norm (Eq. 4),

   ```math
   F_t(p) = c_t(p)\, U_t \mathrm{diag}\big(\sigma_t^{\,p}\big) V_t^\top, \qquad c_t(p) = \frac{\lVert \sigma_t \rVert_2}{\lVert \sigma_t^{\,p} \rVert_2};
   ```

3. **builds a metric** from the input and from the read directions of the weights (Eqs. 5-6),

   ```math
   C_t = \tfrac12\, \mathcal{N}\big(\hat\Sigma_t\big) + \tfrac12\, \mathcal{N}\big(P_t(p)\big), \qquad P_t(p) = V_t \mathrm{diag}\big(w_t(p)\big) V_t^\top + \varepsilon I;
   ```

4. **scales each expert and merges in closed form** (Eqs. 3, 10-11),

   ```math
   \Delta W^\star = \Big(\sum_{t=1}^{T} \lambda_t F_t C_t\Big) \Big(\sum_{t=1}^{T} C_t\Big)^{-1}, \qquad \lambda_t = \tfrac12\, \kappa_t(p).
   ```

The method is in [`masar/method.py`](masar/method.py), one function per equation; `masar()` is Algorithm 1.

## Installation

```bash
git clone https://github.com/Harvard-AI-and-Robotics-Lab/masar-merging.git
cd masar-merging
pip install -e ".[train,llava]"
```

Python 3.10 or later. The paper used Python 3.12, PyTorch 2.11 (CUDA 12.8) and NVIDIA RTX A6000 GPUs (48 GB), with
the versions pinned in [`pyproject.toml`](pyproject.toml). The LLaVA caption scores need Java.

| Experiments | GPU memory | RAM |
|---|---|---|
| CLIP ViT-B/32 | 4 GB | 8 GB |
| CLIP ViT-L/14 | 10 GB | 16 GB |
| Llama-3-8B NLI | 24 GB | 48 GB |
| LLaVA-1.5-7B | 32 GB | 64 GB |

## Data and models

Models, experts and datasets are downloaded from the Hugging Face Hub at pinned revisions.

| | Source |
|---|---|
| CLIP ViT-B/32, ViT-L/14 | `openai/clip-vit-base-patch32`, `openai/clip-vit-large-patch14` |
| Image datasets | `tanganke/{stanford_cars,dtd,eurosat,gtsrb,resisc45,sun397}`, `ylecun/mnist`, `ufldl-stanford/svhn` |
| KnOTS banks | `hoffman-lab/KnOTS-ViT-{B-32,L-14}_lora_R16_<task>` |
| Our 12 banks | [`MolAlexandre/masar-clip-lora-banks`](https://huggingface.co/MolAlexandre/masar-clip-lora-banks) |
| Llama-3-8B | `NousResearch/Meta-Llama-3-8B` |
| NLI experts | `hoffman-lab/KnOTS-Llama3_8B_lora_R16_<task>` |
| NLI datasets | `stanfordnlp/snli`, `SetFit/{mnli,qnli,rte}`, `RobZamp/sick`, `allenai/scitail` |
| LLaVA-1.5-7B | `llava-hf/llava-1.5-7b-hf` |
| LLaVA experts | `AuroraZengfh/LLaVA_7B_lora_r16_<task>` |
| MM-MergeBench | `AuroraZengfh/MM-MergeBench` |

The splits and calibration inputs of the paper are in [`data/`](data). Prepare the CLIP images and the LLaVA data
once:

```bash
python scripts/prepare_clip_data.py --cache cache
python scripts/prepare_llava_data.py --root llava_data
```

To read our banks from a local folder instead of the Hub, download them once and add `--banks-dir banks` to
`merge_clip.py` and `evaluate_clip_experts.py`:

```bash
hf download MolAlexandre/masar-clip-lora-banks --local-dir banks
```

## Usage

Each experiment is a YAML config in [`configs/`](configs). Merging and evaluation are separate scripts; `--device`,
`--threads`, `--cache` and `--out` set the machine and the folders.

```bash
# CLIP, 14 banks, five draws of one image per task (Tabs. 2-3, Supp. Tab. 18)
python scripts/merge_clip.py configs/clip/masar.yaml --device cuda:0 --cache cache --out outputs
python scripts/evaluate_clip.py configs/clip/masar.yaml --device cuda:0 --cache cache --out outputs
python scripts/evaluate_clip_experts.py --device cuda:0 --cache cache --out outputs

# Llama-3-8B, six NLI tasks (Tab. 3, Supp. Tab. 19)
python scripts/merge_nli.py configs/nli/masar.yaml --device cuda:0 --out outputs
python scripts/evaluate_nli.py configs/nli/masar.yaml --device cuda:0 --out outputs
python scripts/evaluate_nli.py --references --device cuda:0 --out outputs

# LLaVA-1.5-7B, eight MM-MergeBench tasks (Supp. Tab. 22)
python scripts/merge_llava.py configs/llava/masar.yaml --root llava_data --device cuda:0 --out outputs
python scripts/evaluate_llava.py configs/llava/masar.yaml --root llava_data --device cuda:0 --out outputs
python scripts/evaluate_llava.py --references --root llava_data --device cuda:0 --out outputs
```

`--banks` and `--draws` (and `--tasks` for LLaVA) select a subset, and finished runs are skipped, so the work can be
split over several GPUs. `evaluate_clip_experts.py` and `--references` score the pretrained model and the experts.
Each run writes `merge.json` (`rho`, `p`, and the per-task `kappa` and `lambda`), the merged update and its scores in
`outputs/<config>/`. The other configs run with the same commands:

| Config | Paper |
|---|---|
| `nli/masar_64`, `llava/masar_64`, `llava/masar_first_question` | Supp. Tabs. 19 and 22 |
| `clip/ablations/tab1_*`, `clip/ablations/p_axis_labels` | Tab. 1, Fig. 3b, Tab. 4 |
| `clip/ablations/tab4_*` | Tab. 4 |
| `clip/ablations/fig4_p_grid` | Fig. 4 |
| `clip/ablations/fig5*` | Fig. 5 |
| `clip/ablations/fig6_budget` | Fig. 6 |
| `clip/ablations/decoupling_*` | Supp. C.1 |
| `clip/ablations/sensitivity_*`, `clip/ablations/image_weight_*` | Supp. C.2 |
| `clip/ablations/mixed_banks`, `clip/ablations/p_per_expert` | Supp. C.5 |

The Gemma-4 experiments (Supp. E.2) use private LoRA experts and are not part of this repository.

## Results

Average scores (%) from Supp. Tab. 18 (CLIP), Tab. 3 (NLI) and Supp. Tab. 22 (LLaVA).

<table>
<tr><th>Method</th><th align="center">Label-free</th><th align="center">ViT-B/32 (9 banks)</th><th align="center">ViT-L/14 (5 banks)</th><th align="center">Llama-3-8B NLI</th><th align="center">LLaVA-1.5-7B</th></tr>
<tr><td>Zero-shot</td><td align="center"></td><td align="center">48.2</td><td align="center">65.2</td><td align="center">47.4</td><td align="center">51.3</td></tr>
<tr><td>Individual experts</td><td align="center"></td><td align="center">88.5</td><td align="center">93.2</td><td align="center">92.5</td><td align="center">73.3</td></tr>
<tr><td colspan="6"><i>Weight-only (λ chosen with labels)</i></td></tr>
<tr><td>Task Arithmetic</td><td align="center">✗</td><td align="center">67.1</td><td align="center">78.9</td><td align="center">83.4</td><td align="center">59.9</td></tr>
<tr><td>DC-Merge</td><td align="center">✗</td><td align="center">71.1</td><td align="center">83.9</td><td align="center">85.8</td><td align="center">60.0</td></tr>
<tr><td colspan="6"><i>Activation-based (one unlabeled input per task)</i></td></tr>
<tr><td>RegMean</td><td align="center">✓</td><td align="center">61.4</td><td align="center">76.0</td><td align="center">84.5</td><td align="center">59.8</td></tr>
<tr><td>RegMean++</td><td align="center">✓</td><td align="center">61.8</td><td align="center">76.5</td><td align="center">85.1</td><td align="center">60.1</td></tr>
<tr><td>TARA-B</td><td align="center">✓</td><td align="center">68.2</td><td align="center">83.1</td><td align="center">75.0</td><td align="center">60.2</td></tr>
<tr><td>NSC</td><td align="center">✗</td><td align="center">66.9</td><td align="center">79.4</td><td align="center">84.7</td><td align="center">60.4</td></tr>
<tr><td><b>MASAR</b> (ours)</td><td align="center">✓</td><td align="center"><b>73.8</b></td><td align="center"><b>84.3</b></td><td align="center"><b>88.4</b></td><td align="center"><b>61.5</b></td></tr>
</table>

## Training the banks

Our 12 banks are on the Hugging Face Hub, so this step is optional. To train the eight experts of one bank again, with
the recipe of Supp. B.1:

```bash
python scripts/train_clip_lora.py BANK --out banks --device cuda:0
```

`BANK` is one of our banks in [`configs/clip/banks.yaml`](configs/clip/banks.yaml), for example `ViT-B-32/CF-0.188`;
this file also gives the loss of each bank. `--banks-dir banks` then merges the retrained experts.

## Citation

```bibtex
@article{molohio2026masar,
  title   = {Let Expert Confidence Guide LoRA Merging: Margin-Aware Spectral Adaptation},
  author  = {Molohio, Alexandre and Azpitarte, Gabriel and El Ouahidi, Zakaria and Li, Weiyue and Luo, Yan and Wang, Mengyu},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

MIT ([`LICENSE`](LICENSE)). The code builds on KnOTS (MIT) for the CLIP and NLI experts, the prompt templates and the
NLI splits, and on RobustMerge (MIT) for MM-MergeBench, the LLaVA experts and their scores. Pretrained models and
datasets keep their own licenses.
