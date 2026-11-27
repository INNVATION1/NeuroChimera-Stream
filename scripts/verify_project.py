#!/usr/bin/env python3
"""Standalone repository privacy & link-escape verifier for NeuroChimera-Stream."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "vendor",
        "target",
        "dist",
        "build",
        "data",
        "models",
        "outputs",
    }
)

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local file URI", re.compile("file" + r"://")),
    ("macOS home path", re.compile("/Users" + r"/[A-Za-z0-9_.-]+")),
    ("Linux home path", re.compile("/home" + r"/[A-Za-z0-9_.-]+")),
    ("private backup ref", re.compile(r"\.local_private_" + "backup")),
)


def iter_tracked_files() -> Iterator[Path]:
    for dp, dn, fn in os.walk(PROJECT_ROOT):
        dn[:] = sorted(d for d in dn if d not in EXCLUDED_DIRS and not d.endswith(".egg-info"))
        for f in sorted(fn):
            yield Path(dp) / f


def verify_standalone() -> list[str]:
    errors: list[str] = []
    md_count = 0
    link_count = 0

    for path in iter_tracked_files():
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if path.suffix not in {".md", ".py", ".toml", ".yml", ".yaml", ".sh"}:
            continue
        if rel in {"scripts/verify_project.py", ".gitignore"}:
            continue

        text = path.read_text(encoding="utf-8")
        for label, pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m is not None:
                errors.append(f"[PRIVACY] {rel}: found {label} -> {m.group(0)!r}")

        if path.suffix != ".md":
            continue
        md_count += 1
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for match in MD_LINK_RE.finditer(stripped):
            raw = match.group(1).strip()
            if not raw or raw.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target_rel = raw.split("#", 1)[0]
            if not target_rel:
                continue
            link_count += 1
            resolved = (path.parent / target_rel).resolve()
            if not resolved.is_relative_to(PROJECT_ROOT):
                errors.append(
                    f"[SUBTREE ESCAPE] {rel}: link {raw!r} escapes standalone project root"
                )
            elif not resolved.exists():
                errors.append(f"[BROKEN LINK] {rel}: {raw!r} does not exist")

    print(
        f"[OK] {PROJECT_ROOT.name}: scanned {md_count} Markdown files, {link_count} links."
    )
    return errors


def main() -> int:
    errs = verify_standalone()
    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        return 1
    print("[PASS] Standalone repository hygiene verified (0 leaks, 0 broken/escaped links).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
