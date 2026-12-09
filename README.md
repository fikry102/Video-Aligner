# Video-Aligner: Reinforcing Video Reasoning with Consistency Rewards from Information Alignment

Video-Aligner trains Qwen2.5-VL to reason consistently across an original video and a partially degraded view. It adds two rewards to GRPO. The answer reward measures whether the degraded view preserves enough correct answers across the group. The reasoning reward compares each eligible candidate with its corresponding reference response using a text-only similarity model.

**Authors:** Qiang Lyu, Yuan Ma, Zicong Chen, Jiahao Cui, Chongxiao Wang, Yuanjun Liao, Ying Zhao, and Weiqiang Wang.

[Installation](#installation) · [Training](#training) · [Evaluation](#evaluation) · [Release scope](#release-scope) · [Citation](#citation)

## Installation

Use Python 3.10 or 3.11 on Linux with NVIDIA CUDA. Install the training and evaluation dependencies together, or use the `inference` extra for evaluation only.

```bash
git clone https://github.com/fikry102/Video-Aligner.git
cd Video-Aligner
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train]'
python -m video_aligner.train --help
python -m video_aligner.evaluate --help
```

## Training

1. Download `Video-R1-260k.json` and extract the underlying image and video archives. Place them under `data/Video-R1-data/` so each annotation's `path` resolves from that directory. [Video-R1 dataset](https://huggingface.co/datasets/Video-R1/Video-R1-data)
2. Use the existing Qwen2.5-VL-7B CoT-SFT model to initialize GRPO. You can also pass your own compatible SFT checkpoint with `--model`. [Video-R1 CoT-SFT model](https://huggingface.co/Video-R1/Qwen2.5-VL-7B-COT-SFT)
3. Start the text similarity service on a separate GPU from the training and rollout processes. Set `JUDGE_MODEL_PATH` to the scorer checkpoint if you have it. The script defaults to Qwen2.5-VL-3B-Instruct.

```bash
CUDA_VISIBLE_DEVICES=7 bash scripts/serve_similarity.sh
```

In another terminal with the environment activated, launch the policy ranks. This example uses six policy GPUs and one vLLM rollout GPU. `--rollout-device` is the zero-based index within `CUDA_VISIBLE_DEVICES`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --nproc-per-node=6 \
  --module video_aligner.train \
  --model Video-R1/Qwen2.5-VL-7B-COT-SFT \
  --annotations data/Video-R1-data/Video-R1-260k.json \
  --media-root data/Video-R1-data \
  --deepspeed configs/zero2.json \
  --rollout-device 6 \
  --output checkpoints/video-aligner
```

The defaults use 32 original frames and 16 ordered, randomly subsampled frames for the degraded view. Spatial blur is applied with probability `0.5`. The defaults also set `--answer-weight 0.3`, `--think-weight 0.3`, `--answer-ratio 0.8`, `--correct-threshold 0.1`, and `--max-steps 1000`. Use `--think-weight 0` for an answer-only ablation. Resume a run with `--resume` and the path to a `checkpoint-*` directory.

## Evaluation

Evaluate a trained checkpoint on original videos. For Video-Holmes, use the released `test_Video-Holmes.json` and the directory containing the extracted MP4 files. [Video-Holmes dataset](https://huggingface.co/datasets/TencentARC/Video-Holmes/tree/main)

```bash
CUDA_VISIBLE_DEVICES=0 python -m video_aligner.evaluate \
  --benchmark video-holmes \
  --annotations data/Video-Holmes/test_Video-Holmes.json \
  --media-root data/Video-Holmes/videos \
  --model checkpoints/video-aligner \
  --frames 32 \
  --output outputs/video-holmes-32f.json
```

The CLI also supports `vsibench`, `videommmu`, `mmvu`, `mvbench`, `tempcompass`, and `videomme`. These use Video-R1-style JSON/JSONL records with `problem`, `problem_type`, `data_type`, `path`, and a `solution` enclosed in `<answer>` tags. Include `options` for multiple-choice questions. Use the multiple-choice subset for MMVU. If annotations contain old absolute paths, supply the old prefix with `--source-media-root` and the replacement with `--media-root`.

The evaluator defaults to 32 frames and supports the 16-frame protocol via `--frames 16`. It uses temperature `0.01`, top-p `0.001`, and up to `256 × 28 × 28` pixels per frame. The output JSON contains aggregate metrics and per-example responses and scores. Regression examples contribute mean relative accuracy separately.

## Release scope

- The released trainer brings the archived prototype into line with the manuscript's two-view input, independent reasoning reward, and stated hyperparameters. The archived trainer used `0.2` for the reasoning reward and `0.7` for blur, gated the reasoning bonus on the answer group, and passed the degraded video to the reference rollout.
- The repository provides GRPO training from an existing SFT checkpoint, the scorer service, and evaluation code. The authors' historical policy and scorer checkpoints, standalone SFT scripts, and benchmark media are outside this release.
- Validation covers CLI argument handling, synthetic reward cases, and scoring replay from archived responses. Multi-GPU training and fresh benchmark generation remain unverified with this release.

## Citation

```bibtex
@unpublished{lyu_video_aligner,
  title  = {{Video-Aligner}: Reinforcing Video Reasoning with Consistency Rewards from Information Alignment},
  author = {Lyu, Qiang and Ma, Yuan and Chen, Zicong and Cui, Jiahao and
            Wang, Chongxiao and Liao, Yuanjun and Zhao, Ying and Wang, Weiqiang},
  note   = {Manuscript}
}
```

The code is available under the [Apache License 2.0](LICENSE). Upstream credits are recorded in [NOTICE](NOTICE).

<details>
<summary>Submission history</summary>

### TCSVT Journal Submission

**November 30, 2026.** We began preparing a submission to *TCSVT* and expect to complete the submission in December 2026.

### AAAI 2026 Submission

We submitted our work to AAAI 2026. The full-paper deadline was **August 2, 2025 (Beijing time; August 1, 2025 AoE)** ([AAAI-26 submission instructions](https://aaai.org/conference/aaai/aaai-26/submission-instructions/)).

</details>

## Star History

<a href="https://www.star-history.com/?repos=fikry102%2Fvideo-aligner&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=fikry102/video-aligner&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=fikry102/video-aligner&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=fikry102/video-aligner&type=date&legend=top-left" />
 </picture>
</a>
