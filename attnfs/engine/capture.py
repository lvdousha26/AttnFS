"""Checks shared by single-decode measurements and the GPU preflight."""
import numpy as np

from attnfs.core.gdsf_gc import StepResult
from attnfs.engine.base import StepOutput


ROW_SUM_TOLERANCE = 0.002


def validate_prompt(layout: StepResult, out: StepOutput, mode: str) -> None:
    n = layout.table.length
    if (not n or n != len(layout.prompt_ids) or n != out.prompt_tokens
            or out.token_ids[:n] != layout.prompt_ids):
        raise ValueError("Backend prompt IDs do not match the manager page spans")
    if out.mode != mode or out.gen_tokens != 1 or len(out.token_ids) != n + 1:
        raise ValueError("Expected the declared backend mode and one decode token")


def validate_capture(layout: StepResult, out: StepOutput, mode: str, layers: int) -> None:
    validate_prompt(layout, out, mode)
    n = layout.table.length
    if out.attentions is None or len(out.attentions) != layers:
        raise ValueError("Missing attention layers. This run cannot fall back to a heuristic.")
    # The mock synthesizes prompt columns only. HF also attends to its decode token.
    width = n if mode == "mock" else n + 1
    for layer in out.attentions:
        # Page credit is an absolute threshold. Reject scaled attention while
        # tolerating rounding in fp16 softmax rows.
        if (layer.ndim != 3 or not layer.shape[0] or layer.shape[-2:] != (1, width)
                or not np.isfinite(layer).all() or (layer < 0).any()
                or (abs(layer.sum(axis=-1) - 1) > ROW_SUM_TOLERANCE).any()):
            raise ValueError("Invalid attention values or misaligned [heads, 1, keys] capture")
