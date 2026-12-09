# SPDX-License-Identifier: Apache-2.0
from pathlib import Path


QUESTION_TEMPLATE = (
    "{question}\n"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', "
    "'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions. "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> </think> tags, "
    "and then give your final answer between the <answer> </answer> tags."
)

ANSWER_HINTS = {
    "multiple choice": "Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": "Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "OCR": "Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
    "free-form": "Please provide your text answer within the <answer> </answer> tags.",
    "regression": "Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
}


def format_question(row: dict) -> str:
    question = row["problem"]
    if row["problem_type"] == "multiple choice":
        question += "\nOptions:\n" + "\n".join(row["options"])
    return question


def training_messages(row: dict, media_root: Path, frames: int, max_pixels: int) -> list[dict]:
    media_type = row["data_type"]
    if media_type not in {"image", "video"}:
        raise ValueError(f"Unsupported media type {media_type!r}")
    path = Path(row["path"])
    resolved = path if path.is_absolute() and path.is_file() else media_root / row["path"].lstrip("/\\")
    if not resolved.is_file():
        raise FileNotFoundError(f"Media file does not exist: {resolved}")
    media = {"type": media_type, media_type: str(resolved), "max_pixels": max_pixels}
    if media_type == "video":
        media["nframes"] = frames
    prompt = QUESTION_TEMPLATE.format(question=format_question(row)) + " " + ANSWER_HINTS[row["problem_type"]]
    return [{"role": "user", "content": [media, {"type": "text", "text": prompt}]}]
