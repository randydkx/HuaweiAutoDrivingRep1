from __future__ import annotations

import os


if os.environ.get("QWEN_VQA_ENABLE_VLLM_IMAGE_TOKEN_PRUNING") == "1":
	try:
		from vllm_qwen2_5_vl_patch import apply_patch

		apply_patch()
	except Exception:
		pass
