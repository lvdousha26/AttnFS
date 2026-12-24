"""HuggingFace backend (Phase 1 & 2 MVP path).

Two things matter here and both are about *not* paying for what you don't use:

1. Attention is captured only on the **decode** step, never during prefill. A
   16K-token prefill with output_attentions=True would materialize 16K x 16K x
   heads x layers and OOM instantly; a 1-token decode returns a row vector per
   layer, which is all the probe needs.

2. The prompt is fed as a token id sequence built chunk-by-chunk by the context
   manager, and the KV cache is reused up to the longest common prefix. Page
   spans therefore line up with attention columns exactly, and cross-turn
   recomputation is limited to the delta.
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..utils.tokens import ExactTokenizer
from .base import BaseBackend, StepOutput


class HFHookBackend(BaseBackend):
    name = "hf"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        device: str = "cuda",
        dtype: str = "float16",
        k_layers: int = 4,
        max_new_tokens: int = 24,
        attn_implementation: str = "eager",
        config: Any = None,
        local_files_only: bool = False,
        max_prompt_tokens: int = 32768,
        prefer_fused_sdpa: bool = False,
        prefill_impl: str = "auto",
    ):
        super().__init__(config)
        self.model_name = model_name
        self.device = device
        self.dtype_name = dtype
        self.k_layers = int(k_layers)
        self.max_new_tokens = int(max_new_tokens)
        self.attn_implementation = attn_implementation
        self.local_files_only = local_files_only
        self.max_prompt_tokens = int(max_prompt_tokens)
        # Opting in requires fused prefill on every shape, including cache misses.
        self.prefer_fused_sdpa = bool(prefer_fused_sdpa)
        # Prefill must never run on a kernel that materialises [H, Q, K]: at 16K
        # with a 7B model that is ~14.7 GB for a single layer. Only the non-strict
        # "auto" path prefers a separately installed flash-attention-2.
        self.prefill_impl = prefill_impl
        self.kernel_report: dict = {}
        self._past = None
        self._prefill_kwargs = {}
        self._load()

    # ------------------------------------------------------------- load
    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[self.dtype_name]
        kwargs = dict(torch_dtype=dtype, attn_implementation=self.attn_implementation,
                      local_files_only=self.local_files_only)
        if self.device.startswith("cuda"):
            kwargs["device_map"] = {"": 0}
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if not self.device.startswith("cuda"):
            self.model.to(self.device)
        self.model.eval()
        self.counter = ExactTokenizer(self.tokenizer)
        # Project only the final hidden state instead of a full [1, 16K, vocab]
        # tensor. Older model classes do not all expose this forward argument.
        if "logits_to_keep" in inspect.signature(self.model.forward).parameters:
            self._prefill_kwargs["logits_to_keep"] = 1
        self.kernel_report = self._probe_kernels()
        self.kernel_report.update(self._prefill_kwargs)
        self.eos_ids = set()
        for attr in ("eos_token_id", "pad_token_id"):
            v = getattr(self.tokenizer, attr, None)
            if v is not None:
                self.eos_ids.add(int(v))

    # ------------------------------------------------------------- tokens
    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    def reset(self) -> None:
        super().reset()
        self._past = None
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()
            self.torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------- cache
    def _crop_cache(self, length: int):
        """Trim the KV cache to `length` tokens, across transformers versions.

        v4 `DynamicCache.crop(target_len)` and v5 `crop(tokens_to_remove)` have
        incompatible signatures (v5 rejects positive values outright), so both
        conventions are attempted before giving up and recomputing from scratch.
        """
        past = self._past
        if past is None:
            return None
        try:
            cur = past.get_seq_length() if hasattr(past, "get_seq_length") else None
        except Exception:
            cur = None
        if cur is not None and cur == length:
            return past
        if not hasattr(past, "crop") or cur is None or cur < length:
            return None
        for arg in (length - cur, length):  # v5 (negative removal), v4 (target)
            try:
                past.crop(arg)
                if past.get_seq_length() == length:
                    return past
            except Exception:
                continue
        return None  # safest: recompute from scratch

    # ------------------------------------------------------------- run
    def run_step(self, prompt_text: str, prompt_ids: list[int] | None = None,
                 max_new_tokens: int | None = None, page_table=None, pages=None,
                 capture_attention: bool = True) -> StepOutput:
        torch = self.torch
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        ids = list(prompt_ids) if prompt_ids is not None else self.encode(prompt_text)
        if len(ids) > self.max_prompt_tokens:
            if page_table is not None:
                raise ValueError(
                    f"Prompt has {len(ids)} tokens, exceeding max_prompt_tokens={self.max_prompt_tokens}. "
                    "Left truncation would invalidate page_table offsets. Reduce the manager budget."
                )
            ids = ids[-self.max_prompt_tokens :]
        # A table may cover only a prefix, e.g. when measure_engine appends tokens.
        if page_table is not None and page_table.length > len(ids):
            raise ValueError(f"page_table ends at {page_table.length}, beyond the {len(ids)} prompt tokens")
        n_new = int(max_new_tokens or self.max_new_tokens)

        reuse = self.prefix_reuse(ids)
        # always leave at least one token to feed: a fully-cached prompt would
        # produce an empty input tensor, which is both illegal and pointless
        reuse = min(reuse, len(ids) - 1)
        past = self._crop_cache(reuse) if reuse > 0 else None
        if past is None:
            reuse = 0
            delta = ids
        else:
            delta = ids[reuse:]

        # Prefill in the fast kernel: eager attention materialises [H, Q, K] and a
        # 20K-token prefill would need ~25 GB for a 0.6B model. Only the 1-token
        # decode needs the weights, and there it costs 16x1xK floats.
        ctx = self._fast_sdpa()
        self._set_attn_impl(self.prefill_impl)
        with ctx, torch.no_grad():
            out = self.model(
                input_ids=torch.tensor([delta], dtype=torch.long, device=self.device),
                past_key_values=past,
                use_cache=True,
                output_attentions=False,
                **self._prefill_kwargs,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :]

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            gen: list[int] = []
            attentions = None
            for step_i in range(n_new):
                nxt = int(torch.argmax(logits, dim=-1).item())
                gen.append(nxt)
                last = step_i == n_new - 1 or nxt in self.eos_ids
                want_attn = capture_attention and last
                if want_attn:
                    self._set_attn_impl("eager")
                out = self.model(
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                    past_key_values=past,
                    use_cache=True,
                    output_attentions=want_attn,
                )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                if want_attn:
                    attentions = self._to_numpy_attentions(out.attentions)
                if last:
                    break

        self._past = past
        self._cached_ids = ids + gen
        computed = len(delta) + len(gen)
        self.calls += 1
        self.total_computed += computed
        self.total_reused += reuse
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        peak = None
        if self.device.startswith("cuda"):
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

        return StepOutput(
            prompt_tokens=len(ids),
            gen_tokens=len(gen),
            text=self.decode(gen),
            attentions=attentions,
            token_ids=ids + gen,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            kv_hit_tokens=reuse,
            computed_tokens=computed,
            peak_mem_mb=peak,
            mode="attention",
            meta={"model": self.model_name, "dtype": self.dtype_name,
                  "attn_impl": self.model.config._attn_implementation,
                  "prefill_impl": self.prefill_impl,
                  "fused_prefill": self.kernel_report.get("fused_sdpa")},
        )

    def _probe_kernels(self) -> dict:
        """Check fused SDPA at the model's head geometry on a short sequence."""
        torch = self.torch
        report: dict = {"prefill_impl": self.prefill_impl, "fused_sdpa": False, "flash_attn": False}
        try:
            import flash_attn  # noqa: F401, PLC0415

            report["flash_attn"] = True
        except Exception:
            pass
        cfg = self.model.config
        heads = getattr(cfg, "num_attention_heads", 8)
        kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
        d = getattr(cfg, "head_dim", None) or getattr(cfg, "hidden_size", heads * 64) // heads
        report.update(heads=heads, kv_heads=kv_heads, head_dim=d, probe_tokens=64)
        try:
            dtype = getattr(torch, self.dtype_name)
            q = torch.randn(1, heads, report["probe_tokens"], d, device=self.device, dtype=dtype)
            k = torch.randn(1, kv_heads, report["probe_tokens"], d, device=self.device, dtype=dtype)
            with self._fused_context():
                torch.nn.functional.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=heads != kv_heads)
            report["fused_sdpa"] = True
            del q, k
        except Exception as exc:
            report["fused_sdpa"] = False
            report["reason"] = str(exc)[:120]
        if self.prefill_impl == "auto":
            # The strict path must use the same local SDPA dispatcher as the probe.
            use_fa2 = report["flash_attn"] and not self.prefer_fused_sdpa
            self.prefill_impl = "flash_attention_2" if use_fa2 else "sdpa"
            report["prefill_impl"] = self.prefill_impl
        if not report["fused_sdpa"] and self.prefill_impl == "sdpa":
            import warnings

            report["warning"] = "strict-prefill-blocked" if self.prefer_fused_sdpa else "math-fallback"
            warnings.warn(
                f"Fused SDPA probe failed ({report['warning']}). A math prefill may "
                "materialize [H, Q, K] and exhaust memory on long prompts.",
                RuntimeWarning, stacklevel=2,
            )
        return report

    def _fast_sdpa(self):
        """Prefer a fused SDPA kernel; the math fallback materialises [H, Q, K].

        On a small GPU the difference between the math and the efficient kernel
        is the difference between a 1.5K prefill and an OOM.
        """
        import contextlib

        if not self.prefer_fused_sdpa:
            return contextlib.nullcontext()
        if self.kernel_report.get("fused_sdpa") is not True:
            raise RuntimeError("Strict prefill requires a successful fused_sdpa probe")
        if self.prefill_impl not in ("sdpa", "flash_attention_2"):
            raise RuntimeError(f"Strict prefill cannot use {self.prefill_impl!r}")
        return self._fused_context()

    @staticmethod
    def _fused_context():
        """Apply identical kernel restrictions to the short probe and real prefill."""
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: PLC0415

            return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Cannot enforce fused_sdpa on this PyTorch build") from exc

    def _set_attn_impl(self, name: str) -> None:
        """Require a verified implementation switch for strict measurements."""
        config = self.model.config
        if getattr(config, "_attn_implementation", None) == name:
            return
        setter = getattr(self.model, "set_attn_implementation", None)
        if setter is not None:
            setter(name)
        elif self.prefer_fused_sdpa:
            raise RuntimeError(f"Model cannot switch attention to {name!r} at runtime")
        else:
            config._attn_implementation = name  # Compatibility with older transformers.
        if getattr(config, "_attn_implementation", None) != name:
            raise RuntimeError(f"Model did not activate {name!r} attention")

    # ------------------------------------------------------------- attentions
    def _to_numpy_attentions(self, attentions) -> list[np.ndarray] | None:
        """Keep only the last K layers, head-averaged later by the probe.

        Shapes come out as [1, H, Q, K]; the probe accepts [H, Q, K] or 4D.
        """
        if attentions is None:
            return None
        torch = self.torch
        keep = list(attentions)[-self.k_layers :]
        out = []
        for a in keep:
            arr = a.detach().to(torch.float32).cpu().numpy()[0]  # [H, Q, K]
            out.append(arr)
        return out

    def memory_report(self) -> dict:
        if not self.device.startswith("cuda"):
            return {"device": self.device}
        torch = self.torch
        return {
            "device": torch.cuda.get_device_name(0),
            "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
            "reserved_mb": round(torch.cuda.memory_reserved() / 1024 ** 2, 1),
        }


def available_local_models(cache_dir: str | Path | None = None) -> list[str]:
    """List HF hub snapshots already on disk (offline-friendly)."""
    base = Path(cache_dir or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not base.exists():
        return []
    out = []
    for d in base.glob("models--*"):
        name = d.name.replace("models--", "").replace("--", "/")
        out.append(name)
    return sorted(out)
