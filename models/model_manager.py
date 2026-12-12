"""Single-owner model lifecycle manager for Qwen2.5-VL-7B and faster-whisper.

Combines preloading (load model once before analyzing videos), optional 4-bit
NF4 quantization via bitsandbytes, SDPA attention, explicit single-GPU placement,
OOM pixel-budget halving, CUDA 12 Whisper library preloading, and truncated-JSON
salvaging.
"""

from __future__ import annotations

import ctypes
import gc
import glob
import importlib.util
import json
import logging
import os
import re
import site
import threading
import time
from typing import Any

from PIL import Image

log = logging.getLogger("mlci.models")

DEFAULT_VLM_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

# Specific identifiers/numbers easy for VLMs to hallucinate if absent from speech/frames
_IDENT_RE = re.compile(
    r"\b(?:v?\d+(?:\.\d+)+|\d+(?:\.\d+)?|[A-Za-z]+\d\w*|\w+_\w+|[a-z]+[A-Z]\w*|[A-Z]{2,}\w*|(?<=[a-z,] )[A-Z][a-zA-Z]+)\b"
)


def is_cuda_available() -> bool:
    """Return True only when PyTorch is installed and a CUDA GPU is available."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def get_whisper_size() -> str:
    return os.environ.get("MLCI_WHISPER_SIZE", "tiny")


def _preload_cuda12_libs() -> None:
    """Expose pip-installed cuBLAS/cuDNN shared libraries so CTranslate2 finds them on Colab/Kaggle."""
    if os.name == "nt":
        return
    for pattern in ("cublas/lib/libcublas.so.12*", "cudnn/lib/libcudnn.so.9*"):
        for root in site.getsitepackages():
            hits = sorted(glob.glob(f"{root}/nvidia/{pattern}"))
            if hits:
                try:
                    ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


def parse_json_salvage(text: str) -> Any:
    """
    Best-effort JSON parser for VLM responses.

    Strips markdown code fences and trailing commas, decodes the outer object/array,
    and if the output was truncated mid-stream, salvages every complete `{...}`
    JSON object already emitted.
    """
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()
    cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)

    decoder = json.JSONDecoder()
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
    if starts:
        try:
            return decoder.raw_decode(cleaned[min(starts) :])[0]
        except json.JSONDecodeError:
            pass

    objects: list[Any] = []
    pos = 0
    while (pos := cleaned.find("{", pos)) >= 0:
        try:
            obj, end = decoder.raw_decode(cleaned[pos:])
            if isinstance(obj, dict):
                objects.append(obj)
            pos += end
        except json.JSONDecodeError:
            pos += 1
    return objects or None


def missing_identifiers(text: str, evidence: str) -> list[str]:
    """Return specific identifiers/numbers in `text` that do not appear in `evidence`."""
    hay = re.sub(r"[\s\-_,]", "", evidence.lower())
    out: list[str] = []
    seen: set[str] = set()
    for tok in _IDENT_RE.findall(text):
        key = tok.lower()
        if key in seen:
            continue
        seen.add(key)
        norm = re.sub(r"[\s\-_,]", "", key)
        if len(norm) >= 2 and norm not in hay:
            out.append(tok)
    return out


class ModelManager:
    """Holds at most one heavy model (VLM or Whisper) on GPU at a time."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.current: str | None = None
        self._vlm: Any = None
        self._processor: Any = None
        self._whisper: Any = None
        self.vlm_load_time_sec: float = 0.0

    @property
    def vlm_id(self) -> str:
        return os.environ.get("QWEN_VLM_ID", DEFAULT_VLM_ID)

    @property
    def load_in_4bit(self) -> bool:
        if os.environ.get("QWEN_LOAD_IN_4BIT", "1") != "1":
            return False
        return importlib.util.find_spec("bitsandbytes") is not None

    @property
    def is_vlm_loaded(self) -> bool:
        return self._vlm is not None and self._processor is not None

    def signature(self) -> list[Any]:
        return [self.vlm_id, self.load_in_4bit, os.environ.get("QWEN_DTYPE", "auto")]

    def reset_peak(self) -> None:
        if is_cuda_available():
            import torch

            torch.cuda.reset_peak_memory_stats()

    def peak_gb(self) -> float:
        if not is_cuda_available():
            return 0.0
        import torch

        return round(float(torch.cuda.max_memory_allocated() / (1024**3)), 2)

    def _free(self) -> None:
        gc.collect()
        if is_cuda_available():
            import torch

            torch.cuda.empty_cache()

    def unload(self) -> None:
        self._vlm = None
        self._processor = None
        self._whisper = None
        self.current = None
        self._free()

    def load_vlm(self) -> tuple[Any, Any]:
        """Preload Qwen2.5-VL-7B-Instruct once (4-bit NF4 + SDPA when available)."""
        with self.lock:
            if self.is_vlm_loaded:
                return self._vlm, self._processor

            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            if not torch.cuda.is_available():
                raise RuntimeError("No CUDA GPU detected for live Qwen2.5-VL inference.")

            t0 = time.perf_counter()
            self.unload()
            default_dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            dtype_name = os.environ.get("QWEN_DTYPE", default_dtype)
            dtype = getattr(torch, dtype_name, torch.float16)

            kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                "device_map": {"": 0},
                "attn_implementation": "sdpa",
            }
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=["visual", "lm_head"],
                )

            try:
                self._vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.vlm_id, **kwargs
                ).eval()
            except Exception as exc:
                # Fallback cleanly if sdpa or 4-bit fails in older environments
                log.warning("Optimized VLM load failed (%s); falling back to auto load.", exc)
                fallback_kwargs: dict[str, Any] = {
                    "torch_dtype": dtype,
                    "device_map": "auto",
                }
                self._vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.vlm_id, **fallback_kwargs
                ).eval()

            self._processor = AutoProcessor.from_pretrained(self.vlm_id)
            self.current = "vlm"
            self.vlm_load_time_sec = round(time.perf_counter() - t0, 2)
            return self._vlm, self._processor

    @staticmethod
    def fit_image(image: Image.Image, max_pixels: int) -> Image.Image:
        """Resize PIL image to fit `max_pixels` while keeping >=56px per side for ViT."""
        if max_pixels > 0 and (image.width * image.height) > max_pixels:
            scale = (max_pixels / float(image.width * image.height)) ** 0.5
            new_w = max(56, int(round(image.width * scale)))
            new_h = max(56, int(round(image.height * scale)))
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return image.convert("RGB")

    def generate(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        labels: list[str] | None = None,
        max_new_tokens: int = 512,
        max_pixels: int = 256 * 256,
    ) -> str:
        """Run one VLM generation with automatic OOM pixel-budget halving and fp16 guard."""
        import torch

        model, processor = self.load_vlm()
        current_pixels = max_pixels

        for attempt in range(3):
            try:
                sized = [self.fit_image(im, current_pixels) for im in (images or [])]
                content: list[dict[str, Any]] = []
                for idx, im in enumerate(sized):
                    if labels and idx < len(labels):
                        content.append({"type": "text", "text": labels[idx]})
                    content.append({"type": "image", "image": im})
                content.append({"type": "text", "text": prompt})

                text = processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = processor(
                    text=[text],
                    images=sized or None,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)

                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )

                trimmed = out[:, inputs["input_ids"].shape[1] :]
                answer = processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()

                if len(answer) > 8 and set(answer) == {"!"}:
                    raise RuntimeError(
                        "Degenerate '!!!!' output (fp16 overflow). Set QWEN_DTYPE=float32."
                    )
                return answer
            except torch.cuda.OutOfMemoryError:
                log.warning(
                    "CUDA OOM at max_pixels=%d (attempt %d/3); halving pixel budget.",
                    current_pixels,
                    attempt + 1,
                )
                current_pixels = max(56 * 56, current_pixels // 2)
                self._free()

        raise RuntimeError("Out of GPU memory even after halving the pixel budget.")


_MANAGER: ModelManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_model_manager() -> ModelManager:
    """Return the process-wide singleton ModelManager."""
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = ModelManager()
        return _MANAGER


def preload_vlm() -> dict[str, Any]:
    """Load Qwen2.5-VL-7B before running video analysis and return status/timing."""
    mgr = get_model_manager()
    already_loaded = mgr.is_vlm_loaded
    mgr.load_vlm()
    return {
        "loaded": mgr.is_vlm_loaded,
        "already_loaded": already_loaded,
        "load_time_sec": mgr.vlm_load_time_sec,
        "vlm_id": mgr.vlm_id,
        "load_in_4bit": mgr.load_in_4bit,
    }
