"""Lexical helpers shared by retrieval / prefetch / self-organizing markdown."""

from __future__ import annotations

import re

IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
PATH_RE = re.compile(r"(?:[\w./\\-]+/)*[\w.\-]+\.(?:py|js|ts|tsx|go|java|rs|c|h|cc|cpp|md|yaml|yml|json|toml)")
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
ATNFS_COMMENT_RE = re.compile(
    r"<!--\s*attnfs:\s*credit=([-\d.eE+]+)\s*,\s*hits=(\d+)\s*,\s*last_step=(-?\d+)\s*-->"
)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "have", "has",
    "will", "would", "can", "could", "should", "not", "but", "you", "your", "our", "its", "it",
    "is", "of", "to", "in", "on", "at", "as", "by", "or", "if", "be", "an", "we", "they", "them",
    "self", "none", "true", "false", "def", "class", "return", "import", "value", "error",
}

# CamelCase / snake_case naming variants used by the "naming-variant expansion" channel.
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def split_identifier(ident: str) -> list[str]:
    """`parse_config_file` / `ParseConfigFile` -> ['parse','config','file']."""
    parts = [p for p in re.split(r"[_\-./]+", ident) if p]
    out: list[str] = []
    for part in parts:
        out.extend(_CAMEL_RE.sub(" ", part).split())
    return [p.lower() for p in out if p]


def naming_variants(ident: str) -> set[str]:
    """Generate snake / kebab / camel / pascal variants of an identifier."""
    parts = split_identifier(ident)
    if not parts:
        return set()
    snake = "_".join(parts)
    camel = parts[0] + "".join(p.capitalize() for p in parts[1:])
    pascal = "".join(p.capitalize() for p in parts)
    return {ident, snake, "-".join(parts), camel, pascal}


def extract_terms(text: str, min_len: int = 3, keep_stopwords: bool = False) -> list[str]:
    """Identifiers + paths from a chunk of text, dedup-preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for m in PATH_RE.finditer(text):
        t = m.group(0)
        if t not in seen:
            seen.add(t)
            out.append(t)
    for m in IDENT_RE.finditer(text):
        t = m.group(0)
        low = t.lower()
        if len(t) < min_len:
            continue
        if not keep_stopwords and low in STOPWORDS:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def term_overlap(a: list[str] | set[str], b: list[str] | set[str]) -> float:
    sa = {t.lower() for t in a}
    sb = {t.lower() for t in b}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def prefix_stub(rendered: str, budget_tokens: int, counter) -> str:
    """Collapse a rendered page into a cheap pointer-ish line (mipmap L0)."""
    from .tokens import truncate_tokens

    head = rendered.strip().splitlines()
    first = head[0].strip() if head else ""
    if counter.count(first) > budget_tokens:
        return truncate_tokens(first, budget_tokens, counter)
    return first[:400]
