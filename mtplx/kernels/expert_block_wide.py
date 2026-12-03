"""Compatibility imports for wider expert-block qualification. The owning package binds the widths."""

from .expert_block import WIDE as CUT, install_wide as install

__all__ = ["CUT", "install"]
