# SPDX-License-Identifier: Apache-2.0
"""Evaluate a Video-Aligner checkpoint on local benchmark media.

The six Video-R1-format benchmarks use the Video-R1 answer metrics.
Video-Holmes uses its original letter extraction and accuracy protocol.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from statistics import mean
from typing import Any

BENCHMARKS = (
    "vsibench",
    "videommmu",
    "mmvu",
    "mvbench",
    "tempcompass",
    "videomme",
    "video-holmes",
)
MAX_PIXELS = 256 * 28 * 28
ANSWER_PATTERN = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
TYPE_INSTRUCTIONS = {
    "multiple choice": (
        " Please provide only the single option letter (e.g., A, B, C, D, etc.) "
        "within the <answer> </answer> tags."
    ),
    "numerical": (
        " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags."
    ),
    "regression": (
        " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags."
    ),
}
REASONING_PROMPT = (
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', "
    "'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural "
    "language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> and </think> tags, and "
    "then give your final answer between the <answer> and </answer> tags."
)
HOLMES_PROMPT = (
    "Based on the given video, reason and answer the single-choice question. "
    "Provide your reasoning between the <think> and </think> tags, and then "
    "give your final answer between the <answer> and </answer> tags. "
    "The question is: {question}. The options are: {options}. Your answer:"
)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


@dataclass(frozen=True)
class Example:
    id: int | str
    media_path: Path
    media_kind: str
    prompt: str
    answer: str
    question_type: str
    category: str | None = None


def read_annotations(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as file:
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in file if line.strip()]
        else:
            rows = json.load(file)
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("The annotation file must contain a nonempty list of objects.")
    return rows


def resolve_media(path: str, root: Path, source_root: str | None) -> Path:
    if not path or "://" in path:
        raise ValueError(f"Expected a local media path, found {path!r}.")
    pure_path_type = PureWindowsPath if "\\" in path or re.match(r"^[A-Za-z]:", path) else PurePosixPath
    recorded = pure_path_type(path)
    if recorded.is_absolute() and source_root is not None:
        try:
            recorded = recorded.relative_to(pure_path_type(source_root))
        except ValueError as error:
            raise ValueError(f"{path!r} is outside --source-media-root {source_root!r}.") from error
    local = Path(path) if recorded.is_absolute() else root.joinpath(*recorded.parts)
    if not local.exists():
        raise FileNotFoundError(
            f"Media not found at {local}. Check --media-root and --source-media-root."
        )
    return local.resolve()


def load_examples(args: argparse.Namespace) -> list[Example]:
    examples = []
    for line, row in enumerate(read_annotations(args.annotations), start=1):
        try:
            if args.benchmark == "video-holmes":
                options = ", ".join(f"{key}: {value}" for key, value in row["Options"].items())
                example = Example(
                    id=row["Question ID"],
                    media_path=resolve_media(f"{row['video ID']}.mp4", args.media_root, None),
                    media_kind="video",
                    prompt=HOLMES_PROMPT.format(question=row["Question"], options=options),
                    answer=row["Answer"],
                    question_type="multiple choice",
                    category=row["Question Type"],
                )
            else:
                question = row["problem"]
                question_type = row["problem_type"]
                if question_type == "multiple choice":
                    question += "Options:\n" + "".join(f"{option}\n" for option in row["options"])
                solution = ANSWER_PATTERN.search(row["solution"])
                if solution is None or not solution[1].strip():
                    raise ValueError("Expected a nonempty ground truth in <answer> tags.")
                example = Example(
                    id=row.get("problem_id", line),
                    media_path=resolve_media(row["path"], args.media_root, args.source_media_root),
                    media_kind=row["data_type"],
                    prompt=f"{question}\n{REASONING_PROMPT}{TYPE_INSTRUCTIONS[question_type]}",
                    answer=solution[1].strip(),
                    question_type=question_type,
                )
            if example.media_kind not in {"video", "image", "frame"}:
                raise ValueError(f"Unsupported media type {example.media_kind!r}.")
            if not example.media_path.is_file() and not (
                example.media_kind == "frame" and example.media_path.is_dir()
            ):
                raise ValueError(f"Expected a media file at {example.media_path}.")
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"Annotation {line} in {args.annotations}: {error}") from error
        examples.append(example)
    return examples


def make_message(example: Example, frames: int) -> list[dict[str, Any]]:
    path = example.media_path
    kind = "image" if example.media_kind == "image" else "video"
    media: str | list[str] = str(path)
    if path.is_dir():
        names = sorted(
            (entry for entry in path.iterdir() if entry.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda entry: [
                int(part) if part.isdigit() else part.lower()
                for part in re.split(r"(\d+)", entry.name)
            ],
        )
        if not names:
            raise ValueError(f"No frames found at {path}.")
        indices = [round(index * (len(names) - 1) / (frames - 1)) for index in range(frames)]
        media = [str(names[index]) for index in indices]

    content = {"type": kind, kind: media, "max_pixels": MAX_PIXELS}
    if kind == "video":
        content["nframes"] = frames
    return [{"role": "user", "content": [content, {"type": "text", "text": example.prompt}]}]


def holmes_letter(answer: str) -> str:
    # Preserve the benchmark's priority order for explicit option markers, then letters.
    for letter in "ABCDEF":
        if any(marker in answer for marker in (f"{letter} ", f"{letter}:", f"[{letter}")):
            return letter
    return next((letter for letter in "ABCDEF" if letter in answer), "")


def parse_number(text: str) -> float | None:
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def mean_relative_accuracy(prediction: float, target: float) -> float:
    import torch

    # Use the original float32 implementation, including its strict threshold.
    prediction_tensor = torch.tensor(prediction, dtype=torch.float32)
    target_tensor = torch.tensor(target, dtype=torch.float32)
    relative_error = (prediction_tensor - target_tensor).abs() / (target_tensor.abs() + 1e-8)
    thresholds = torch.arange(0.5, 0.975, 0.05, dtype=torch.float32)
    return float((relative_error < 1 - thresholds).float().mean().item())


def score(example: Example, response: str) -> tuple[str, float]:
    answers = ANSWER_PATTERN.findall(response)
    if example.category is not None:
        answer = holmes_letter(answers[-1].strip() if answers else response)
    else:
        answer = (answers[0].strip() if answers else "") or response.strip()
    if example.question_type == "multiple choice":
        return answer, float(answer == example.answer)

    prediction = parse_number(answer)
    target = parse_number(example.answer)
    if prediction is None or target is None:
        return answer, 0.0
    if example.question_type == "regression":
        return answer, mean_relative_accuracy(prediction, target)
    answer_has_decimal = "." in answer or "," in answer
    target_has_decimal = "." in example.answer or "," in example.answer
    matches = answer_has_decimal == target_has_decimal and round(prediction, 2) == round(target, 2)
    return answer, float(matches)


def evaluate(examples: list[Example], args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from tqdm import tqdm
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from .vision import process_vision_info

    gpu_count = torch.cuda.device_count()
    if gpu_count == 0 or args.tensor_parallel_size > gpu_count:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to enough CUDA GPUs for the requested tensor parallel size.")
    processor = AutoProcessor.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=16384,
        gpu_memory_utilization=0.85,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    sampling = SamplingParams(temperature=0.01, top_p=0.001, max_tokens=1024)
    results = []
    accuracy = []
    regression = []
    by_category = defaultdict(list)

    for offset in tqdm(range(0, len(examples), args.batch_size), desc="Evaluating"):
        batch = examples[offset : offset + args.batch_size]
        batch_inputs = []
        for example in batch:
            message = make_message(example, args.frames)
            prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            images, videos, video_kwargs = process_vision_info(message, return_video_kwargs=True)
            if videos:
                multimodal_data = {"video": videos[0]}
                processor_kwargs = {key: values[0] for key, values in video_kwargs.items()}
            else:
                multimodal_data = {"image": images[0]}
                processor_kwargs = {}
            batch_inputs.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": multimodal_data,
                    "mm_processor_kwargs": processor_kwargs,
                }
            )
        outputs = llm.generate(batch_inputs, sampling_params=sampling, use_tqdm=False)
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM returned a different number of outputs than inputs.")
        for example, output in zip(batch, outputs):
            text = output.outputs[0].text
            prediction, reward = score(example, text)
            if example.question_type == "regression":
                regression.append(reward)
            else:
                accuracy.append(reward)
            if example.category is not None:
                by_category[example.category].append(reward)
            results.append(
                {
                    "id": example.id,
                    "question_type": example.question_type,
                    "category": example.category,
                    "ground_truth": example.answer,
                    "prediction": prediction,
                    "score": reward,
                    "response": text,
                }
            )

    return {
        "benchmark": args.benchmark,
        "model": args.model,
        "num_frames": args.frames,
        "max_pixels": MAX_PIXELS,
        "temperature": 0.01,
        "top_p": 0.001,
        "metrics": {
            "num_examples": len(results),
            "accuracy": mean(accuracy) if accuracy else None,
            "mean_relative_accuracy": mean(regression) if regression else None,
            "accuracy_by_category": {
                category: mean(scores) for category, scores in sorted(by_category.items())
            },
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--annotations", type=Path, required=True, help="Benchmark JSON or JSONL file.")
    parser.add_argument("--media-root", type=Path, required=True, help="Root for media paths in the annotations.")
    parser.add_argument("--source-media-root", help="Replace this absolute prefix in the annotations with --media-root.")
    parser.add_argument("--model", required=True, help="Local Qwen2.5-VL checkpoint or compatible model ID.")
    parser.add_argument("--output", type=Path, required=True, help="Write results to a new JSON file.")
    parser.add_argument("--frames", type=int, choices=(16, 32), default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()
    if min(args.batch_size, args.tensor_parallel_size) < 1:
        parser.error("--batch-size and --tensor-parallel-size must be positive.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new filename.")
    try:
        examples = load_examples(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report = evaluate(examples, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
