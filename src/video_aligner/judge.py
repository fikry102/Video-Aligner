# SPDX-License-Identifier: Apache-2.0
"""Client for the manuscript's text-only similarity evaluator."""

import math

import httpx


PROMPT = """You are an expert reasoning evaluator. Regarding a question, our multimodal model has produced both its thinking processes. Here are two thinking processes from the video reasoning model. The first is based on the origianl video.
And the second is based on a degraded version of the original video, created by lowering spatial resolution and randomly sampling half of the frames.
Please analyze the similarity between these two thinking processes, with respect to the question that needs to be answered, from the following three perspectives:
Similarity in how the visual cues in the video are described;
Similarity in the reasoning processes derived from those visual cues;
Similarity in the final reasoning outcomes.
Provide a single score chosen from the set {{0, 0.1, 0.2, ..., 1.0}}, based on the reasoning quality. Output only a score number with no explanation.
Here is the question: {question}.
Here are two thinking processes.
The first: {reference}.
The second: {candidate}."""


class SimilarityJudge:
    def __init__(self, url: str, model: str):
        self.url = url
        self.model = model
        self.client = httpx.Client(timeout=120.0)

    def score(self, question: str, reference: str, candidate: str) -> float:
        prompt = PROMPT.format(question=question, reference=reference, candidate=candidate)
        response = self.client.post(
            self.url,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 16,
            },
        )
        response.raise_for_status()
        value = response.json()["choices"][0]["message"]["content"]
        try:
            score = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(score) or not 0 <= score <= 1 or round(score, 1) != score:
            return 0.0
        return score
