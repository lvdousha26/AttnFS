"""Config loading + CLI override (`--set a.b=1`)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def _coerce(text: str) -> Any:
    low = text.strip().lower()
    if low in {"true", "yes", "on"}:
        return True
    if low in {"false", "no", "off"}:
        return False
    if low in {"null", "none", "~"}:
        return None
    try:
        if "." in text or "e" in low:
            return float(text)
        return int(text)
    except ValueError:
        pass
    if text.startswith("[") or text.startswith("{"):
        try:
            import json

            return json.loads(text)
        except Exception:
            return text
    return text


class Config(dict):
    """dict with dotted access: cfg.get_path('gdsf.gamma')."""

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def copy(self) -> "Config":
        return Config(copy.deepcopy(dict(self)))

    def to_dict(self) -> dict:
        return copy.deepcopy(dict(self))


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    base_path = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict = {}
    if base_path.exists():
        with open(base_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    cfg = Config(data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        cfg.set_path(key.strip(), _coerce(raw))
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
