<div align="center">

<h1>RoboForcing</h1>

<h3>Streaming Action-Conditioned World Models across Embodiments (Inference)</h3>

<p>
  <a href="https://unia0735.github.io/roboforcing/">
    <img src="https://img.shields.io/badge/Project_Page-Live-1F4A7C?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page">
  </a>
  <a href="https://huggingface.co/rickchains/RoboForcing">
    <img src="https://img.shields.io/badge/Weights-Hugging_Face_(56GB_BF16)-D97706?style=for-the-badge&logo=huggingface&logoColor=white" alt="Weights on Hugging Face">
  </a>
  <a href="https://arxiv.org/pdf/2612.28590">
    <img src="https://img.shields.io/badge/arXiv-2612.28590-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Paper">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-2E7D32?style=for-the-badge" alt="Apache 2.0 License">
  </a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.13">
</p>

<p>
  <a href="#demos">Demos</a> •
  <a href="#overview--architecture">Architecture</a> •
  <a href="#results--comparisons">Results</a> •
  <a href="#installation">Installation</a> •
  <a href="#inference">Inference</a> •
  <a href="#citation">Citation</a>
</p>

<img src="assets/fig/overview.webp" alt="RoboForcing System Overview" width="100%">

<p>
  <em><b>RoboForcing</b> is a 30B Mixture-of-Experts (2.9B active params/token) streaming action-conditioned video world model trained jointly on 7,227 hours of human and robot videos and distilled into a 4-step block-causal generator via self-rollout distribution matching. This repository provides the official model architecture and streaming inference codebase.</em>
</p>

</div>

---

## Highlights

- **30B-A3B Sparse MoE Backbone**: 48-layer Video DiT with 128 routed experts (top-8) + 1 shared expert (`2.91B` active parameters per token).
- **Unified Action & Geometry Interface**: Projects human hands and diverse robot grippers into a shared 42-slot 2D keypoint heatmap lattice (`lingbot_video/hand_point_inject.py`) while encoding per-view head and wrist camera geometry inside every attention layer via PRoPE (`lingbot_video/prope.py`).
- **4-Step Block-Causal Streaming (16× Fewer Forwards)**: Denoises each 4-frame latent chunk in 4 consistency steps without CFG using a rolling KV cache (`101` block forwards per 81-frame clip vs. `1,621` for the 40-step Causal-TF teacher).
- **Stronger Action Following**: Achieves **0.075** WiLoR hand keypoint error on 30 held-out human manipulation clips (**-69.4%** lower than Cosmos3 Super `0.245` and Nano `0.230`, **30/30 wins**), while beating the 40-step Causal-TF teacher by **+0.45 dB** median PSNR across 99 held-out cases.

## Release Status

- [x] Project page and interactive HD video demos ([unia0735.github.io/roboforcing](https://unia0735.github.io/roboforcing/))
- [x] 30B-A3B MoE model architecture, unified action/PRoPE conditioning, and streaming inference codebase
- [x] Pretrained 4-step causal checkpoint weights (56.23 GB BF16, [Hugging Face](https://huggingface.co/rickchains/RoboForcing))
- [x] Technical report ([arXiv:2612.28590](https://arxiv.org/pdf/2612.28590))

---

## Demos

> Full-resolution HD videos with playback speed controls and interactive swipe comparisons are available on the **[Project Page](https://unia0735.github.io/roboforcing/)**.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/robot.gif" alt="Multi-Embodiment Robot Rollouts" width="100%"><br>
      <b>Multi-Embodiment Robot Rollouts</b><br>
      <sub>Ground truth vs. 4-step RoboForcing across single-arm, dual-arm &amp; humanoid canvases.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/streaming.gif" alt="Streaming Generation Demo" width="100%"><br>
      <b>Chunk-by-Chunk Streaming (Rolling KV Cache)</b><br>
      <sub>4-step autoregressive rollout conditioned on 2D keypoints and camera geometry.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/human.gif" alt="Egocentric Human vs Cosmos3" width="100%"><br>
      <b>Egocentric Human vs. Cosmos3</b><br>
      <sub>WiLoR 2D hand keypoint tracking across held-out egocentric human manipulation clips.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/humanoid.gif" alt="Humanoid Manipulation Control" width="100%"><br>
      <b>Bimanual Humanoid Control</b><br>
      <sub>Coordinated bimanual keypoint tracking under 4-step causal generation.</sub>
    </td>
  </tr>
</table>

---

## Overview & Architecture

<div align="center">
  <img src="assets/fig/model_overview.webp" alt="RoboForcing Architecture and Conditioning" width="100%">
  <p><sub><b>Unified Action Conditioning &amp; 30B-A3B MoE Video DiT:</b> 42-slot 2D keypoint heatmaps are injected via zero-initialized layer projections, and PRoPE encodes relative multi-view camera poses in every attention layer.</sub></p>
</div>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/fig/training_recipe.webp" alt="Three-Stage Causal Distillation Recipe" width="100%"><br>
      <b>Three-Stage Post-Training Recipe</b><br>
      <sub>Bi-SFT → Causal Consistency Distillation (Causal-CD) → Self-Forcing DMD (4 steps).</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/fig/attention_mask.webp" alt="Block-Causal Attention Mask and KV Cache" width="100%"><br>
      <b>Block-Causal Attention &amp; Rolling KV Cache</b><br>
      <sub>1 anchor prefill + 20 chunks × (4 denoise + 1 KV write) = 101 block forwards / 81-frame clip.</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>Multi-View Canvas Layouts &amp; Corpus Overview (7,227 hours · 6.18M clips)</b></summary>
<br>
<div align="center">
  <img src="assets/fig/training_data.webp" alt="Multi-Embodiment Corpus" width="95%">
</div>
</details>

---

## Results & Comparisons

### Quantitative Benchmark (99 Held-Out Cases)

| Model | Forwards / Chunk | Forwards / Clip | Full-Frame PSNR (99) ↑ | Dynamic PSNR (69) ↑ | Hand PSNR (30) ↑ | Keypoint Error (30) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bi-SFT (bidirectional) | whole clip | 80 (full) | **20.89** | **17.34** | 15.37 | 0.077 |
| Causal-TF (40-step teacher) | 80 (CFG=3) | 1,621 | 19.56 | 15.36 | 14.93 | 0.086 |
| Causal-CD (4-step consistency) | 4 (no CFG) | 101 | 20.28 | 15.74 | **16.38** | 0.087 |
| **RoboForcing (Causal-DMD, 4-step)** | **4 (no CFG)** | **101** | **20.01** | **16.06** | **15.02** | **0.075** |

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/fig/fig_cosmos.webp" alt="Hand Keypoint Error vs Cosmos3" width="100%"><br>
      <b>Action Controllability vs. Cosmos3 (30/30 Wins)</b><br>
      <sub>0.075 vs. 0.230 (Cosmos3 Nano) / 0.245 (Cosmos3 Super); GT reference 0.048.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/fig/fig_progress.webp" alt="Distillation Progress" width="100%"><br>
      <b>Distillation Progress Across Checkpoints</b><br>
      <sub>Hand keypoint error drops from 0.085 (iter 20) to 0.075 (iter 900), surpassing Bi-SFT.</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>Per-Group Full-Frame PSNR Gain Breakdown Over Causal-TF (99 Cases)</b></summary>
<br>
<div align="center">
  <img src="assets/fig/fig_dots.webp" alt="Per-Case Full-Frame PSNR Gain Over Causal-TF by Group" width="95%">
</div>
</details>

### Qualitative Comparisons at Terminal Frame 80 (After 20 Autoregressive Chunks)

**Robot Benchmark (3-View Canvas)**

| Ground Truth | Bi-SFT | Causal-TF (40-step) | Causal-CD (4-step) | **RoboForcing (4-step)** |
| :---: | :---: | :---: | :---: | :---: |
| <img src="assets/qual/robot-gt.webp" width="100%"> | <img src="assets/qual/robot-bi.webp" width="100%"> | <img src="assets/qual/robot-tf.webp" width="100%"> | <img src="assets/qual/robot-cd.webp" width="100%"> | <img src="assets/qual/robot-dmd.webp" width="100%"> |

**Egocentric Human Manipulation (with 2D Hand Keypoints)**

| Ground Truth | Bi-SFT | Causal-TF (40-step) | Causal-CD (4-step) | **RoboForcing (4-step)** |
| :---: | :---: | :---: | :---: | :---: |
| <img src="assets/qual/human-gt.webp" width="100%"> | <img src="assets/qual/human-bi.webp" width="100%"> | <img src="assets/qual/human-tf.webp" width="100%"> | <img src="assets/qual/human-cd.webp" width="100%"> | <img src="assets/qual/human-dmd.webp" width="100%"> |

**Hand Keypoint Following vs. Cosmos3**

| Case | Ground Truth | Cosmos3 Nano | Cosmos3 Super | **RoboForcing (4-step)** |
| :---: | :---: | :---: | :---: | :---: |
| **1** | <img src="assets/cosmos/case-1-gt.webp" width="100%"> | <img src="assets/cosmos/case-1-nano.webp" width="100%"> | <img src="assets/cosmos/case-1-super.webp" width="100%"> | <img src="assets/cosmos/case-1-dmd.webp" width="100%"> |
| **2** | <img src="assets/cosmos/case-2-gt.webp" width="100%"> | <img src="assets/cosmos/case-2-nano.webp" width="100%"> | <img src="assets/cosmos/case-2-super.webp" width="100%"> | <img src="assets/cosmos/case-2-dmd.webp" width="100%"> |

---

## Repository Structure

```text
.
├── assets/                       # Figures, benchmark plots, and demo GIFs for README
├── lingbot_video/                # 30B-A3B MoE inference package
│   ├── transformer_lingbot_video.py   # 48-layer MoE Video DiT with block-causal KV cache
│   ├── pipeline_lingbot_video.py      # Core video generation pipeline
│   ├── pipeline_lingbot_video_i2v.py  # Image-to-video / action-conditioned rollout pipeline
│   ├── runner.py                      # Single-GPU and FSDP multi-GPU inference CLI runner
│   ├── fsdp_inference.py              # FSDP2 distributed inference utilities
│   ├── causal_layout.py               # Block-causal attention & chunk indexing
│   ├── prope.py                       # Per-view PRoPE relative camera positional encoding
│   ├── per_view_rope.py               # Per-view spatial RoPE coordinate reset
│   ├── hand_point_inject.py           # 42-slot 2D keypoint heatmap conditioning interface
│   ├── hand_point_injectors/          # Keypoint injector modules
│   ├── moe_kernels/tilelang_sm80/     # Optional SM80 TileLang fused MoE kernels
│   └── scheduling_flow_unipc.py       # Flow-matching / UniPC scheduler
├── pyproject.toml                # Inference dependencies and build configuration
└── LICENSE                       # Apache-2.0 License
```

## Installation

Python 3.12 and PyTorch 2.13 (CUDA 12.6) are specified in `pyproject.toml`.

```bash
# Using uv (recommended)
uv sync

# Optional: SM80 TileLang fused MoE kernels
uv sync --group tilelang-sm80
```

Alternatively, install in editable mode with pip:

```bash
pip install -e .
```

## Checkpoints

Download the pretrained 4-step causal RoboForcing transformer checkpoint (`model_bf16-00000..00005.safetensors`, ~56.23 GB BF16) from Hugging Face:

```bash
huggingface-cli download rickchains/RoboForcing --local-dir ./checkpoints/roboforcing
```

The checkpoint pairs with the standard base model components (`vae`, `text_encoder`, `processor`, `scheduler`, `model_index.json`). Place the downloaded shards under `<model_dir>/transformer/` (or set `ROBOFORCING_BASE_MODEL=/path/to/base_model`).

## Inference

Run single-GPU or multi-GPU (FSDP) inference via `lingbot_video.runner`:

```bash
# Multi-GPU FSDP inference example
torchrun --nproc_per_node=4 -m lingbot_video.runner \
  --model-dir ./assembled_model \
  --image ./sample_frame.png \
  --prompt "A dual-arm robot manipulates objects on the table." \
  --num-frames 81 \
  --num-inference-steps 4 \
  --guidance-scale 1.0 \
  --output ./out.mp4
```

See `python -m lingbot_video.runner --help` for all supported inference flags, MoE backends, and resolution options.

## License

This repository is released under the [Apache License 2.0](LICENSE).

## Citation

```bibtex
@article{roboforcing2026,
  title={RoboForcing: Streaming Action-Conditioned World Models across Embodiments},
  author={Qian, Runjia and Wu, Fan and Li, Jiaxing and Xie, Fan and Wang, Zile and Chen, Guanjie and Zou, Kai and Li, Yaokun and Wang, Zidong and Li, Yunyi and Lai, Xingyu and Wang, Bolun and Liu, Zexiang and Wu, Yuzhong and Kang, Fei and An, Mengyin and Xue, Hua and Jiang, Boyi and Wang, Yaohui and Liu, Yang and Li, Yangguang},
  journal={arXiv preprint arXiv:2612.28590},
  year={2026},
  url={https://arxiv.org/pdf/2612.28590}
}
```
