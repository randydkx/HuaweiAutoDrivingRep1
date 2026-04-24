from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


try:
	import torch_npu
except Exception:  # pragma: no cover - torch_npu is only present in Ascend envs.
	torch_npu = None


@dataclass
class QuantizedLinearRecord:
	name: str
	in_features: int
	out_features: int
	has_bias: bool
	weight_numel: int


class NPUWeightOnlyInt8Linear(nn.Module):
	"""W8A16 Linear using Ascend's weight-quant matmul when running on NPU."""

	def __init__(
		self,
		qweight_t: torch.Tensor,
		antiquant_scale: torch.Tensor,
		bias: Optional[torch.Tensor],
		in_features: int,
		out_features: int,
	) -> None:
		super().__init__()
		self.in_features = int(in_features)
		self.out_features = int(out_features)
		self.register_buffer("qweight_t", qweight_t.contiguous())
		self.register_buffer("antiquant_scale", antiquant_scale.contiguous())
		if bias is None:
			self.register_buffer("bias", None)
		else:
			self.register_buffer("bias", bias.contiguous())

	@classmethod
	def from_linear(cls, module: nn.Linear, scale_dtype: torch.dtype = torch.bfloat16) -> "NPUWeightOnlyInt8Linear":
		weight = module.weight.detach().float()
		scale = weight.abs().amax(dim=1).clamp_min(1e-8) / 127.0
		qweight = torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8)
		bias = module.bias.detach().float() if module.bias is not None else None
		return cls(
			qweight_t=qweight.t().contiguous(),
			antiquant_scale=scale.to(scale_dtype).reshape(1, -1),
			bias=bias,
			in_features=module.in_features,
			out_features=module.out_features,
		)

	def _dequantized_weight(self, dtype: torch.dtype) -> torch.Tensor:
		scale = self.antiquant_scale.reshape(-1).float()
		weight = self.qweight_t.t().float() * scale[:, None]
		return weight.to(dtype=dtype)

	def forward(self, input: torch.Tensor) -> torch.Tensor:
		if input.shape[-1] != self.in_features:
			raise RuntimeError(f"Expected input last dim {self.in_features}, got {input.shape[-1]}")
		original_shape = input.shape[:-1]
		flat_input = input.reshape(-1, self.in_features)
		if flat_input.device.type == "npu" and torch_npu is not None:
			scale = self.antiquant_scale.to(device=flat_input.device, dtype=flat_input.dtype)
			bias = None
			if self.bias is not None:
				bias_dtype = torch.float16 if flat_input.dtype == torch.float16 else torch.float32
				bias = self.bias.to(device=flat_input.device, dtype=bias_dtype)
			output = torch_npu.npu_weight_quant_batchmatmul(
				flat_input,
				self.qweight_t,
				scale,
				None,
				None,
				None,
				bias,
				0,
			)
		else:
			weight = self._dequantized_weight(flat_input.dtype).to(flat_input.device)
			bias = None if self.bias is None else self.bias.to(device=flat_input.device, dtype=flat_input.dtype)
			output = F.linear(flat_input, weight, bias)
		return output.reshape(*original_shape, self.out_features)


def _get_child_module(parent: nn.Module, name: str) -> nn.Module:
	current = parent
	for part in name.split("."):
		current = getattr(current, part)
	return current


def _set_child_module(parent: nn.Module, name: str, module: nn.Module) -> None:
	parts = name.split(".")
	current = parent
	for part in parts[:-1]:
		current = getattr(current, part)
	setattr(current, parts[-1], module)


def should_quantize_linear(name: str, module: nn.Linear) -> bool:
	if module.in_features <= 0 or module.out_features <= 0:
		return False
	if module.in_features > 65535 or module.out_features > 65535:
		return False
	if name == "lm_head" or name.endswith(".lm_head"):
		return False
	return True


def quantize_model_weight_only_int8(model: nn.Module, scale_dtype: torch.dtype = torch.bfloat16) -> Dict[str, Any]:
	records: List[QuantizedLinearRecord] = []
	skipped: List[Dict[str, Any]] = []
	linear_names = [
		name
		for name, module in model.named_modules()
		if name and isinstance(module, nn.Linear)
	]
	for name in linear_names:
		module = _get_child_module(model, name)
		if not isinstance(module, nn.Linear):
			continue
		if not should_quantize_linear(name, module):
			skipped.append(
				{
					"name": name,
					"in_features": int(module.in_features),
					"out_features": int(module.out_features),
					"reason": "unsupported_shape_or_lm_head",
				}
			)
			continue
		quantized = NPUWeightOnlyInt8Linear.from_linear(module, scale_dtype=scale_dtype)
		_set_child_module(model, name, quantized)
		records.append(
			QuantizedLinearRecord(
				name=name,
				in_features=int(module.in_features),
				out_features=int(module.out_features),
				has_bias=module.bias is not None,
				weight_numel=int(module.weight.numel()),
			)
		)

	quantized_weight_numel = sum(record.weight_numel for record in records)
	scale_numel = sum(record.out_features for record in records)
	bias_numel = sum(record.out_features for record in records if record.has_bias)
	return {
		"method": "w8a16_weight_only_int8",
		"description": "Per-output-channel symmetric INT8 weight-only quantization. Activations stay FP16/BF16; on NPU it calls torch_npu.npu_weight_quant_batchmatmul.",
		"quantized_linear_count": len(records),
		"skipped_linear_count": len(skipped),
		"quantized_weight_numel": int(quantized_weight_numel),
		"scale_numel": int(scale_numel),
		"bias_numel": int(bias_numel),
		"estimated_quantized_storage_bytes": int(quantized_weight_numel + 2 * scale_numel + 4 * bias_numel),
		"estimated_bfloat16_storage_bytes": int(2 * quantized_weight_numel + 2 * bias_numel),
		"records": [record.__dict__ for record in records],
		"skipped": skipped,
	}
