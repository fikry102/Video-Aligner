# Copyright 2025 The HuggingFace Team.
# SPDX-License-Identifier: Apache-2.0
"""Two-view GRPO with single-prompt batches and a dedicated vLLM rollout worker."""

import random
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from accelerate.utils import broadcast_object_list, gather_object
from torchvision.transforms.functional import gaussian_blur
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from vllm import LLM, SamplingParams

from .data import format_question, training_messages
from .judge import SimilarityJudge
from .rewards import answer_reward, consistency_rewards, format_reward
from .vision import process_vision_info


def degrade_video(video: torch.Tensor, frames: int, blur_probability: float) -> torch.Tensor:
    if frames < video.shape[0]:
        indices = torch.randperm(video.shape[0])[:frames].sort().values
        video = video[indices]
    if blur_probability == 0 or random.random() >= blur_probability:
        return video
    degraded = video.clone()
    _, _, height, width = degraded.shape
    for index in random.sample(range(len(degraded)), max(1, len(degraded) // 4)):
        region_width = random.randint(14, min(width, 56))
        region_height = random.randint(14, min(height, 56))
        left = random.randint(0, width - region_width)
        top = random.randint(0, height - region_height)
        region = degraded[index, :, top : top + region_height, left : left + region_width]
        region.copy_(gaussian_blur(region, 5, random.uniform(0.1, 2.0)).clamp(0, 255))
    return degraded


class VideoAlignerTrainer(Trainer):
    def __init__(self, options, args, train_dataset):
        self.options = options
        self.media_root = Path(options.media_root).resolve()
        self.has_auxiliary = bool(options.answer_weight or options.think_weight)
        self.judge = SimilarityJudge(options.judge_url, options.judge_model) if options.think_weight else None
        self.num_generations = options.num_generations

        processor = AutoProcessor.from_pretrained(
            options.model_name_or_path, min_pixels=3136, max_pixels=options.max_pixels,
        )
        model_kwargs = {
            "attn_implementation": options.attn_implementation,
            "use_cache": False,
            "torch_dtype": torch.bfloat16 if args.bf16 else torch.float32,
        }
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(options.model_name_or_path, **model_kwargs)
        self.ref_model = None
        if options.beta:
            if is_deepspeed_zero3_enabled():
                self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    options.model_name_or_path, **model_kwargs,
                ).eval().requires_grad_(False)
            else:
                self.ref_model = create_reference_model(model)
        model.warnings_issued["estimate_tokens"] = True
        super().__init__(model=model, args=args, data_collator=list, train_dataset=train_dataset, processing_class=processor)
        self.model_accepts_loss_kwargs = False
        self._last_loaded_step = 0
        if self.accelerator.is_main_process:
            visible_devices = torch.cuda.device_count()
            device_index = options.rollout_device
            if not self.accelerator.num_processes <= device_index < visible_devices:
                raise ValueError("Select a visible CUDA device for vLLM after the training ranks")
            with patch("torch.distributed.get_world_size", return_value=1), patch(
                "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling", return_value=None,
            ):
                self.llm = LLM(
                    model=options.model_name_or_path,
                    device=f"cuda:{device_index}",
                    dtype="bfloat16",
                    gpu_memory_utilization=options.rollout_memory_fraction,
                    max_model_len=options.max_prompt_length + options.max_completion_length,
                    enforce_eager=True,
                    limit_mm_per_prompt={"image": 1, "video": 1},
                )
            self.sampling = SamplingParams(
                n=self.num_generations, temperature=1.0, top_p=0.95, max_tokens=options.max_completion_length,
            )
        self.accelerator.wait_for_everyone()
        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

    def _prepare_inputs(self, inputs):
        return inputs

    def _sync_rollout_model(self):
        if self.state.global_step == self._last_loaded_step:
            return
        with torch.no_grad(), unwrap_model_for_generation(self.model_wrapped, self.accelerator) as policy:
            if self.accelerator.is_main_process:
                worker = self.llm.llm_engine.model_executor.driver_worker
                worker.model_runner.model.load_weights(policy.state_dict().items())
        self._last_loaded_step = self.state.global_step

    def _rollouts(self, main_request: dict, original_request: dict | None):
        requests = gather_object([(main_request, original_request)])
        results = [None] * len(requests)
        if self.accelerator.is_main_process:
            main_outputs = self.llm.generate([request[0] for request in requests], self.sampling, use_tqdm=False)
            reference_ranks = [index for index, (_, request) in enumerate(requests) if request is not None]
            references = {}
            if reference_ranks:
                reference_outputs = self.llm.generate(
                    [requests[index][1] for index in reference_ranks], self.sampling, use_tqdm=False,
                )
                references = dict(zip(reference_ranks, reference_outputs))
            for index, main in enumerate(main_outputs):
                candidate_ids = [list(output.token_ids) for output in main.outputs]
                reference_text = [output.text for output in references[index].outputs] if index in references else []
                results[index] = (candidate_ids, [output.text for output in main.outputs], reference_text)
        broadcast_object_list(results, from_process=0)
        return results[self.accelerator.process_index]

    @staticmethod
    def _token_logps(model, input_ids, attention_mask, prompt_length, multimodal):
        logits = model(input_ids=input_ids, attention_mask=attention_mask, **multimodal).logits
        logits = logits[:, prompt_length - 1 : -1]
        targets = input_ids[:, prompt_length:]
        return torch.stack([
            row.float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            for row, target in zip(logits, targets)
        ])

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs or len(inputs) != 1:
            raise ValueError("Video-Aligner training expects one prompt per rank and a scalar loss")
        row = inputs[0]
        opts = self.options
        media_type = row["data_type"]
        frames = opts.original_frames if self.has_auxiliary else opts.main_frames
        messages = training_messages(row, self.media_root, frames, opts.max_pixels)
        prompt = self.processing_class.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        original_request = None
        main_fps = None
        if videos:
            original_video = videos[0]
            original_fps = video_kwargs["fps"][0]
            main_video = degrade_video(original_video, opts.main_frames, opts.blur_probability)
            main_fps = original_fps * len(main_video) / len(original_video)
            videos = [main_video]
            if self.has_auxiliary:
                original_request = {
                    "prompt": prompt,
                    "multi_modal_data": {"video": original_video},
                    "mm_processor_kwargs": {"fps": original_fps},
                }
        main_request = {"prompt": prompt, "multi_modal_data": {media_type: (images or videos)[0]}}
        processor_kwargs = {}
        if main_fps is not None:
            processor_kwargs["fps"] = main_fps
            main_request["mm_processor_kwargs"] = processor_kwargs

        processed = self.processing_class(
            text=[prompt], images=images, videos=videos, return_tensors="pt", **processor_kwargs,
        )
        processed = super()._prepare_inputs(processed)
        prompt_ids = processed.pop("input_ids")
        prompt_mask = processed.pop("attention_mask")
        prompt_length = prompt_ids.shape[1]
        if prompt_length > opts.max_prompt_length:
            raise ValueError(f"Prompt has {prompt_length} tokens, above --max_prompt_length={opts.max_prompt_length}")

        self._sync_rollout_model()
        candidate_ids, candidates, references = self._rollouts(main_request, original_request)
        if any(not tokens for tokens in candidate_ids):
            raise RuntimeError("Rollout contained an empty token sequence")
        kind = row["problem_type"]
        candidate_scores = [answer_reward(candidate, row["solution"], kind) for candidate in candidates]
        rewards = [score + format_reward(candidate) for score, candidate in zip(candidate_scores, candidates)]
        if references:
            reference_scores = [answer_reward(reference, row["solution"], kind) for reference in references]
            similarity = partial(self.judge.score, format_question(row)) if self.judge else None
            answer, think = consistency_rewards(
                candidates, references, candidate_scores, reference_scores, kind, similarity,
                answer_weight=opts.answer_weight, think_weight=opts.think_weight,
                answer_ratio=opts.answer_ratio, correct_threshold=opts.correct_threshold,
            )
            rewards = [reward + a + t for reward, a, t in zip(rewards, answer, think)]

        device = self.accelerator.device
        sequences = [torch.tensor(tokens, device=device) for tokens in candidate_ids]
        completion_ids = torch.nn.utils.rnn.pad_sequence(
            sequences, batch_first=True, padding_value=self.processing_class.tokenizer.pad_token_id,
        )
        lengths = torch.tensor([len(tokens) for tokens in candidate_ids], device=device)
        completion_mask = torch.arange(completion_ids.shape[1], device=device) < lengths[:, None]
        k = self.num_generations
        input_ids = torch.cat((prompt_ids.expand(k, -1), completion_ids), dim=1)
        attention_mask = torch.cat((prompt_mask.expand(k, -1), completion_mask), dim=1)
        for key, value in processed.items():
            if isinstance(value, torch.Tensor):
                processed[key] = value.repeat((k,) + (1,) * (value.ndim - 1))
            elif key == "second_per_grid_ts":
                processed[key] = value * k

        logps = self._token_logps(model, input_ids, attention_mask, prompt_length, processed)
        advantages = torch.tensor(rewards, dtype=torch.float32, device=device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-4)
        # Each group is used once on its rollout policy. The on-policy ratio is one
        # in the forward pass while retaining the policy gradient.
        per_token_loss = -torch.exp(logps - logps.detach()) * advantages[:, None]
        if self.ref_model is not None:
            with torch.no_grad():
                ref_logps = self._token_logps(self.ref_model, input_ids, attention_mask, prompt_length, processed)
            ratio_log = (ref_logps - logps).clamp(-10, 10)
            per_token_loss = per_token_loss + opts.beta * (ratio_log.exp() - ratio_log - 1)
        if model.training:
            self._reward_samples.append(torch.tensor(rewards, device=device).mean().detach())
        return ((per_token_loss * completion_mask).sum(dim=1) / lengths).mean()

    _reward_samples: list

    def train(self, *args, **kwargs):
        self._reward_samples = []
        if kwargs.get("resume_from_checkpoint"):
            self._last_loaded_step = -1
        return super().train(*args, **kwargs)

    def log(self, logs, start_time=None):
        if self._reward_samples:
            reward = torch.stack(self._reward_samples).mean()
            logs = {**logs, "rollout_reward": self.accelerator.gather(reward).mean().item()}
            self._reward_samples.clear()
        super().log(logs, start_time)
