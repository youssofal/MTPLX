"""Locate the standard tokenizer of a pack that keeps it in ``tokenizer-compat/``.

Some upstream packs (the Qwen4 v3 forge layout, e.g.
``Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed``) ship a root
``tokenizer_config.json`` whose ``auto_map`` points at custom Python
(``Qwen4Tokenizer``) and no root ``tokenizer.json``. The standard fast
tokenizer, its ``tokenizer_config.json`` and ``chat_template.jinja`` live only
in a ``tokenizer-compat/`` subfolder. MTPLX never runs repository code, so for
that layout the tokenizer is loaded from the subfolder instead of the root.
Every other layout resolves to the model dir unchanged.
"""

from __future__ import annotations

from pathlib import Path

TOKENIZER_COMPAT_DIR = "tokenizer-compat"


def tokenizer_compat_dir(model_path: Path | str) -> Path | None:
    """Return ``<model>/tokenizer-compat`` when only it carries a tokenizer.json.

    The layout applies only when the root has no ``tokenizer.json`` and
    ``tokenizer-compat/tokenizer.json`` is a file. Returns None otherwise.
    """

    root = Path(model_path)
    compat = root / TOKENIZER_COMPAT_DIR
    try:
        if (root / "tokenizer.json").exists():
            return None
        if (compat / "tokenizer.json").is_file():
            return compat
    except OSError:
        return None
    return None


def tokenizer_source_dir(model_path: Path | str) -> Path:
    """Directory to load the tokenizer and chat template from."""

    compat = tokenizer_compat_dir(model_path)
    return compat if compat is not None else Path(model_path)
