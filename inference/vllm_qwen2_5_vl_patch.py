from __future__ import annotations

import os
import time
from functools import partial
from typing import Any, Mapping, Sequence

import torch


VLLM_IMAGE_PRUNING_ENV = "QWEN_VQA_ENABLE_VLLM_IMAGE_TOKEN_PRUNING"
VLLM_IMAGE_TOKEN_K_ENV = "QWEN_VQA_VLLM_IMAGE_TOKEN_K"
IMAGE_TOKEN_KMEANS_MAX_ITERS = 10
IMAGE_TOKEN_KMEANS_EPS = 1e-4
_PATCH_APPLIED = False


def _is_enabled() -> bool:
	return os.environ.get(VLLM_IMAGE_PRUNING_ENV) == "1"


def _get_requested_image_token_k() -> int:
	try:
		return max(int(os.environ.get(VLLM_IMAGE_TOKEN_K_ENV, "0")), 0)
	except (TypeError, ValueError):
		return 0


def _synchronize_tensor_device(tensor: torch.Tensor) -> None:
	if tensor.device.type == "cuda":
		torch.cuda.synchronize(tensor.device)
	elif tensor.device.type == "npu" and hasattr(torch, "npu"):
		torch.npu.synchronize()


def _pairwise_squared_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
	return (
		x.pow(2).sum(dim=-1, keepdim=True)
		+ y.pow(2).sum(dim=-1).unsqueeze(0)
		- 2 * x @ y.transpose(0, 1)
	).clamp_min_(0)


def _select_image_tokens_with_kmeans(image_embed: torch.Tensor, requested_token_count: int) -> torch.Tensor:
	total_tokens = int(image_embed.shape[0])
	target_token_count = min(max(int(requested_token_count), 0), total_tokens)
	if total_tokens == 0 or target_token_count <= 0 or target_token_count >= total_tokens:
		return image_embed

	_synchronize_tensor_device(image_embed)
	_ = time.perf_counter()
	work_embeddings = image_embed.float()
	initial_center_indices = torch.linspace(
		0, total_tokens - 1, steps=target_token_count, device=image_embed.device
	).round().long()
	initial_center_indices = torch.unique_consecutive(initial_center_indices)
	if initial_center_indices.numel() < target_token_count:
		remaining_mask = torch.ones(total_tokens, dtype=torch.bool, device=image_embed.device)
		remaining_mask[initial_center_indices] = False
		remaining_indices = torch.arange(total_tokens, device=image_embed.device)[remaining_mask]
		initial_center_indices = torch.cat(
			[initial_center_indices, remaining_indices[: target_token_count - initial_center_indices.numel()]],
			dim=0,
		)

	centers = work_embeddings.index_select(0, initial_center_indices)
	last_assignments = None
	for _ in range(IMAGE_TOKEN_KMEANS_MAX_ITERS):
		distances = _pairwise_squared_distance(work_embeddings, centers)
		assignments = distances.argmin(dim=1)
		if last_assignments is not None and torch.equal(assignments, last_assignments):
			break
		last_assignments = assignments

		cluster_sizes = torch.bincount(assignments, minlength=target_token_count)
		new_centers = centers.new_zeros(centers.shape)
		new_centers.index_add_(0, assignments, work_embeddings)
		non_empty = cluster_sizes > 0
		if non_empty.any():
			new_centers[non_empty] = new_centers[non_empty] / cluster_sizes[non_empty].unsqueeze(1)
		if (~non_empty).any():
			refill_indices = distances.min(dim=1).values.topk((~non_empty).sum().item(), largest=True).indices
			new_centers[~non_empty] = work_embeddings.index_select(0, refill_indices)
		if torch.allclose(centers, new_centers, atol=IMAGE_TOKEN_KMEANS_EPS, rtol=0):
			centers = new_centers
			break
		centers = new_centers

	final_distances = _pairwise_squared_distance(work_embeddings, centers)
	final_assignments = final_distances.argmin(dim=1)
	fallback_order = final_distances.min(dim=1).values.argsort(descending=True)
	used_token_mask = torch.zeros(total_tokens, dtype=torch.bool, device=image_embed.device)
	selected_indices = []
	for cluster_index in range(target_token_count):
		member_indices = torch.nonzero(final_assignments == cluster_index, as_tuple=False).flatten()
		if member_indices.numel() > 0:
			member_distances = final_distances.index_select(0, member_indices)[:, cluster_index]
			ordered_indices = member_indices.index_select(0, member_distances.argsort())
		else:
			ordered_indices = fallback_order

		available_indices = ordered_indices[~used_token_mask.index_select(0, ordered_indices)]
		if available_indices.numel() == 0:
			available_indices = torch.nonzero(~used_token_mask, as_tuple=False).flatten()
		chosen_index = available_indices[0]
		used_token_mask[chosen_index] = True
		selected_indices.append(chosen_index)

	selected_indices = torch.stack(selected_indices).sort().values
	selected_embeddings = image_embed.index_select(0, selected_indices)
	_synchronize_tensor_device(image_embed)
	return selected_embeddings


def _patch_processor() -> None:
	from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLMultiModalProcessor
	from vllm.multimodal.inputs import MultiModalFieldConfig
	from vllm.multimodal.processing import PromptReplacement

	original_get_mm_fields_config = Qwen2_5_VLMultiModalProcessor._get_mm_fields_config

	def _get_prompt_updates(
		self,
		mm_items: Any,
		hf_processor_mm_kwargs: Mapping[str, Any],
		out_mm_kwargs: Any,
	) -> Sequence[Any]:
		hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
		image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
		tokenizer = self.info.get_tokenizer()
		vocab = tokenizer.get_vocab()
		placeholder = {
			"image": vocab[hf_processor.image_token],
			"video": vocab[hf_processor.video_token],
		}
		merge_length = image_processor.merge_size**2

		def get_replacement_qwen2vl(item_idx: int, modality: str):
			out_item = out_mm_kwargs[modality][item_idx]
			selected_indices_field = out_item.get("image_selected_token_indices") if modality == "image" else None
			if selected_indices_field is not None:
				selected_index_items = _normalize_selected_index_items(selected_indices_field.data)
				num_tokens = int(selected_index_items[0].numel()) if selected_index_items else 0
			else:
				grid_thw = out_item[f"{modality}_grid_thw"].data
				assert isinstance(grid_thw, torch.Tensor)
				num_tokens = int(grid_thw.prod()) // merge_length
			if modality == "image" and selected_indices_field is None:
				requested_image_token_k = _get_requested_image_token_k()
				if requested_image_token_k > 0:
					num_tokens = min(num_tokens, requested_image_token_k)
			return [placeholder[modality]] * num_tokens

		return [
			PromptReplacement(
				modality=modality,
				target=[placeholder[modality]],
				replacement=partial(get_replacement_qwen2vl, modality=modality),
			)
			for modality in ("image", "video")
		]

	def _get_mm_fields_config(self, hf_inputs: Any, hf_processor_mm_kwargs: Mapping[str, object]):
		config = dict(original_get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs))
		if "image_selected_token_indices" in hf_inputs:
			config["image_selected_token_indices"] = MultiModalFieldConfig.batched("image")
		return config

	Qwen2_5_VLMultiModalProcessor._get_prompt_updates = _get_prompt_updates
	Qwen2_5_VLMultiModalProcessor._get_mm_fields_config = _get_mm_fields_config


def _normalize_selected_index_item(raw_item: Any) -> torch.Tensor:
	if isinstance(raw_item, torch.Tensor):
		tensor = raw_item.to(dtype=torch.long)
	else:
		tensor = torch.as_tensor(raw_item, dtype=torch.long)
	if tensor.ndim == 0:
		tensor = tensor.reshape(1)
	return tensor[tensor >= 0]


def _normalize_selected_index_items(raw_selected_indices: Any) -> list[torch.Tensor] | None:
	if raw_selected_indices is None:
		return None
	if isinstance(raw_selected_indices, torch.Tensor):
		if raw_selected_indices.ndim == 1:
			return [_normalize_selected_index_item(raw_selected_indices)]
		return [_normalize_selected_index_item(row) for row in raw_selected_indices]
	if isinstance(raw_selected_indices, (list, tuple)):
		return [_normalize_selected_index_item(item) for item in raw_selected_indices]
	return [_normalize_selected_index_item(raw_selected_indices)]


def _patch_parse_image_input(model_cls: type) -> None:
	original_parse_and_validate_image_input = model_cls._parse_and_validate_image_input

	def _parse_and_validate_image_input(self, **kwargs: object):
		image_selected_token_indices = kwargs.pop("image_selected_token_indices", None)
		result = original_parse_and_validate_image_input(self, **kwargs)
		if result is None or image_selected_token_indices is None:
			return result
		setattr(result, "image_selected_token_indices", image_selected_token_indices)
		return result

	model_cls._parse_and_validate_image_input = _parse_and_validate_image_input


def _patch_model_process_image_input(model_cls: type) -> None:
	def _process_image_input(self, image_input) -> tuple[torch.Tensor, ...]:
		grid_thw = image_input["image_grid_thw"]
		assert grid_thw.ndim == 2

		if image_input["type"] == "image_embeds":
			image_embeds = image_input["image_embeds"].type(self.visual.dtype)
			selected_index_items = _normalize_selected_index_items(image_input.get("image_selected_token_indices"))
			if selected_index_items is not None:
				split_sizes = [int(indices.numel()) for indices in selected_index_items]
				return image_embeds.split(split_sizes)
		else:
			pixel_values = image_input["pixel_values"].type(self.visual.dtype)
			image_embeds = self.visual(pixel_values, grid_thw=grid_thw)

		merge_size = self.visual.spatial_merge_size
		sizes = (grid_thw.prod(-1) // (merge_size * merge_size)).tolist()
		image_embed_items = image_embeds.split(sizes)
		requested_image_token_k = _get_requested_image_token_k()
		if requested_image_token_k <= 0:
			return image_embed_items

		return tuple(
			_select_image_tokens_with_kmeans(image_embed, requested_image_token_k)
			for image_embed in image_embed_items
		)

	model_cls._process_image_input = _process_image_input


def _compute_pruned_mrope_positions(req_state: Any, hf_config: Any, rotary_embedding_cls: Any):
	spatial_merge_size = hf_config.vision_config.spatial_merge_size
	image_token_id = hf_config.image_token_id
	compressed_prompt_token_ids = list(req_state.prompt_token_ids)
	image_grid_thw = []
	video_grid_thw = []
	second_per_grid_ts = []
	audio_feature_lengths = []
	use_audio_in_video = False
	image_items = []

	for mm_item_index, mm_item in enumerate(req_state.mm_kwargs):
		mm_input = mm_item.get_data()
		if (t := mm_input.get("video_grid_thw")) is not None:
			video_grid_thw.append(t.tolist())
		if (t := mm_input.get("second_per_grid_ts")) is not None:
			second_per_grid_ts.append(t)
		if (t := mm_input.get("audio_feature_lengths")) is not None:
			audio_feature_lengths.append(t)
		if mm_input.get("use_audio_in_video") is True:
			use_audio_in_video = True
		if (grid_thw := mm_input.get("image_grid_thw")) is not None:
			image_grid_thw_item = grid_thw.tolist()
			image_grid_thw.append(image_grid_thw_item)
			selected_indices = _normalize_selected_index_items(mm_input.get("image_selected_token_indices"))
			if selected_indices is not None:
				placeholder = req_state.mm_positions[mm_item_index]
				original_token_count = int(torch.as_tensor(image_grid_thw_item).prod().item()) // (
					spatial_merge_size * spatial_merge_size
				)
				image_items.append(
					{
						"placeholder": placeholder,
						"original_token_count": original_token_count,
						"selected_indices": selected_indices[0].cpu().long(),
					}
				)

	if not image_items:
		return None

	sorted_image_items = sorted(image_items, key=lambda item: item["placeholder"].offset)
	original_prompt_token_ids: list[int] = []
	compressed_cursor = 0
	for item in sorted_image_items:
		placeholder = item["placeholder"]
		original_prompt_token_ids.extend(compressed_prompt_token_ids[compressed_cursor : placeholder.offset])
		original_prompt_token_ids.extend([image_token_id] * int(item["original_token_count"]))
		compressed_cursor = placeholder.offset + placeholder.length
	original_prompt_token_ids.extend(compressed_prompt_token_ids[compressed_cursor:])

	full_positions, _ = rotary_embedding_cls.get_input_positions_tensor(
		original_prompt_token_ids,
		hf_config=hf_config,
		image_grid_thw=image_grid_thw,
		video_grid_thw=video_grid_thw,
		second_per_grid_ts=second_per_grid_ts,
		audio_feature_lengths=audio_feature_lengths,
		use_audio_in_video=use_audio_in_video,
	)

	keep_positions: list[int] = []
	original_cursor = 0
	compressed_cursor = 0
	for item in sorted_image_items:
		placeholder = item["placeholder"]
		text_length = placeholder.offset - compressed_cursor
		keep_positions.extend(range(original_cursor, original_cursor + text_length))
		original_cursor += text_length
		selected_indices = item["selected_indices"].tolist()
		keep_positions.extend(original_cursor + int(index) for index in selected_indices)
		original_cursor += int(item["original_token_count"])
		compressed_cursor = placeholder.offset + placeholder.length
	remaining_text_length = len(compressed_prompt_token_ids) - compressed_cursor
	keep_positions.extend(range(original_cursor, original_cursor + remaining_text_length))

	if len(keep_positions) != len(compressed_prompt_token_ids):
		raise ValueError(
			f"Compressed mRoPE positions length mismatch: keep_positions={len(keep_positions)} "
			f"prompt_tokens={len(compressed_prompt_token_ids)}"
		)

	mrope_positions = full_positions.index_select(1, torch.as_tensor(keep_positions, dtype=torch.long))
	mrope_position_delta = int(mrope_positions.max().item() + 1 - len(compressed_prompt_token_ids))
	return mrope_positions, mrope_position_delta


def apply_patch() -> None:
	global _PATCH_APPLIED
	if _PATCH_APPLIED or not _is_enabled():
		return

	_patch_processor()

	from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

	_patch_parse_image_input(Qwen2_5_VLForConditionalGeneration)
	_patch_model_process_image_input(Qwen2_5_VLForConditionalGeneration)

	try:
		from vllm_ascend.models.qwen2_5_vl import AscendQwen2_5_VLForConditionalGeneration
	except Exception:
		AscendQwen2_5_VLForConditionalGeneration = None

	if AscendQwen2_5_VLForConditionalGeneration is not None:
		_patch_model_process_image_input(AscendQwen2_5_VLForConditionalGeneration)

	try:
		from vllm.v1.worker.gpu_model_runner import GPUModelRunner
		from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
	except Exception:
		GPUModelRunner = None
		MRotaryEmbedding = None

	if GPUModelRunner is not None and MRotaryEmbedding is not None:
		original_init_mrope_positions = GPUModelRunner._init_mrope_positions

		def _init_mrope_positions(self, req_state):
			computed = _compute_pruned_mrope_positions(req_state, self.model_config.hf_config, MRotaryEmbedding)
			if computed is None:
				return original_init_mrope_positions(self, req_state)
			req_state.mrope_positions, req_state.mrope_position_delta = computed

		GPUModelRunner._init_mrope_positions = _init_mrope_positions

	try:
		from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
	except Exception:
		NPUModelRunner = None

	if NPUModelRunner is not None and MRotaryEmbedding is not None:
		original_update_states = NPUModelRunner._update_states

		def _update_states(self, scheduler_output):
			original_update_states(self, scheduler_output)
			if not getattr(self, "uses_mrope", False):
				return
			hf_config = self.model_config.hf_config
			for new_req_data in scheduler_output.scheduled_new_reqs:
				req_state = self.requests.get(new_req_data.req_id)
				if req_state is None:
					continue
				computed = _compute_pruned_mrope_positions(req_state, hf_config, MRotaryEmbedding)
				if computed is None:
					continue
				req_state.mrope_positions, req_state.mrope_position_delta = computed

		NPUModelRunner._update_states = _update_states

	_PATCH_APPLIED = True
