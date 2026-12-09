# SPDX-License-Identifier: Apache-2.0
"""Train the Video-Aligner policy from a Qwen2.5-VL CoT-SFT checkpoint."""

import argparse
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", dest="model_name_or_path", default="Video-R1/Qwen2.5-VL-7B-COT-SFT")
    parser.add_argument("--annotations", type=Path, required=True, help="Video-R1-260k JSON or JSONL")
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deepspeed", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume from this explicit checkpoint directory")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-prompt-length", type=int, default=16384)
    parser.add_argument("--max-completion-length", type=int, default=768)
    parser.add_argument("--max-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--original-frames", type=int, default=32)
    parser.add_argument("--main-frames", type=int, default=16)
    parser.add_argument("--blur-probability", type=float, default=0.5)
    parser.add_argument("--answer-ratio", type=float, default=0.8)
    parser.add_argument("--answer-weight", type=float, default=0.3)
    parser.add_argument("--think-weight", type=float, default=0.3)
    parser.add_argument("--correct-threshold", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--judge-url", default="http://127.0.0.1:6666/v1/chat/completions")
    parser.add_argument("--judge-model", default="similarity")
    parser.add_argument("--rollout-device", type=int, required=True, help="CUDA ordinal within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--rollout-memory-fraction", type=float, default=0.8)
    parser.add_argument("--attn-implementation", choices=("sdpa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    if not options.annotations.is_file():
        parser.error(f"--annotations does not exist: {options.annotations}")
    if not options.media_root.is_dir():
        parser.error(f"--media-root does not exist: {options.media_root}")
    if options.deepspeed and not options.deepspeed.is_file():
        parser.error(f"--deepspeed does not exist: {options.deepspeed}")
    if options.resume and not options.resume.is_dir():
        parser.error(f"--resume does not exist: {options.resume}")
    if options.output.exists() and (not options.output.is_dir() or not options.resume and any(options.output.iterdir())):
        parser.error("--output must be an empty directory for a new run, or specify --resume explicitly")
    if not 2 <= options.main_frames <= options.original_frames or options.main_frames % 2 or options.original_frames % 2:
        parser.error("Frame counts must be even and satisfy 2 <= main <= original")
    if options.num_generations < 2:
        parser.error("--num-generations must be at least 2")
    for name in ("blur_probability", "answer_ratio", "answer_weight", "think_weight", "correct_threshold", "beta"):
        if not 0 <= getattr(options, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    return options


def main():
    options = parse_args()
    os.environ.setdefault("VLLM_USE_V1", "0")
    import torch
    from datasets import load_dataset
    from transformers import TrainingArguments, set_seed

    from .trainer import VideoAlignerTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Video-Aligner training requires a Linux CUDA environment")
    set_seed(options.seed)
    dataset = load_dataset("json", data_files=str(options.annotations), split="train")
    required_columns = {"data_type", "path", "problem", "problem_type", "options", "solution"}
    missing = required_columns - set(dataset.column_names)
    if missing:
        raise ValueError(f"Missing annotation fields: {', '.join(sorted(missing))}")

    training_args = TrainingArguments(
        output_dir=str(options.output),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=options.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        bf16=True,
        max_steps=options.max_steps,
        save_steps=options.save_steps,
        learning_rate=options.learning_rate,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=5.0,
        logging_steps=1,
        report_to="none",
        seed=options.seed,
        ddp_find_unused_parameters=False,
        deepspeed=str(options.deepspeed) if options.deepspeed else None,
    )
    trainer = VideoAlignerTrainer(options, training_args, dataset)
    trainer.train(resume_from_checkpoint=str(options.resume) if options.resume else None)
    trainer.save_model()
    if trainer.is_world_process_zero():
        trainer.processing_class.save_pretrained(options.output)


if __name__ == "__main__":
    main()
