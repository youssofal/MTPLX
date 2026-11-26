"""Line-level TOML editing that keeps everything it does not own.

MTPLX edits a few keys in files people and other programs also write: the
model folders in ``~/.mtplx/config.toml`` (shared by the CLI and the app) and
MTPLX's provider in the Codex desktop instance's ``config.toml``. A TOML
writer would reformat the whole file and drop comments; these helpers split
a file into statements (a table header, a key whose value may span lines, or
a comment/blank line) so a caller replaces only its own statements.

The app has a Swift twin (``TOMLLines`` in MTPLXAppCore); fixture tests keep
the two byte-identical. Pure: no MLX, no I/O.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, NamedTuple


class Statement(NamedTuple):
    table: str  # "" for the top level
    key: str | None  # None for headers, comments and blank lines
    lines: list[str]


def _parse_key_value_line(stripped: str) -> tuple[str, str] | None:
    """Parse ``key = value`` on a single line, supporting bare and quoted keys."""

    if not stripped or stripped.startswith("#"):
        return None
    if stripped[0] == '"':
        i = 1
        chars: list[str] = []
        while i < len(stripped):
            ch = stripped[i]
            if ch == "\\" and i + 1 < len(stripped):
                esc = stripped[i + 1]
                esc_map = {
                    '"': '"',
                    "\\": "\\",
                    "b": "\b",
                    "f": "\f",
                    "n": "\n",
                    "r": "\r",
                    "t": "\t",
                }
                if esc in esc_map:
                    chars.append(esc_map[esc])
                    i += 2
                    continue
                if esc == "u" and i + 6 <= len(stripped):
                    try:
                        chars.append(chr(int(stripped[i + 2 : i + 6], 16)))
                        i += 6
                        continue
                    except ValueError:
                        return None
                if esc == "U" and i + 10 <= len(stripped):
                    try:
                        chars.append(chr(int(stripped[i + 2 : i + 10], 16)))
                        i += 10
                        continue
                    except ValueError:
                        return None
                return None
            if ch == '"':
                rest = stripped[i + 1 :].lstrip()
                if not rest.startswith("="):
                    return None
                return "".join(chars), rest[1:]
            chars.append(ch)
            i += 1
        return None
    if stripped[0] == "'":
        end = stripped.find("'", 1)
        if end < 0:
            return None
        rest = stripped[end + 1 :].lstrip()
        if not rest.startswith("="):
            return None
        return stripped[1:end], rest[1:]
    if "=" not in stripped:
        return None
    raw_key, raw_val = stripped.split("=", 1)
    key = raw_key.strip()
    if not key:
        return None
    return key, raw_val


def value_open_depth(text: str, depth: int, quote: str | None) -> tuple[int, str | None]:
    """Bracket depth after ``text``, outside strings and comments.

    ``quote`` is a multi-line string delimiter (``\"\"\"`` or ``'''``)
    carried over from the line before, or None.
    """

    i = 0
    while i < len(text):
        if quote is not None:
            if quote == '"""':
                # Multiline basic string: honor backslash escapes (\"\"\",
                # \\\"\"\", line-ending backslash, etc.) and TOML 1.0's up to 2
                # content quotes immediately before the closing """ delimiter.
                while i < len(text):
                    if text[i] == "\\":
                        i += 2 if i + 1 < len(text) else 1
                        continue
                    if text.startswith('"""', i):
                        j = i
                        while j < len(text) and text[j] == '"':
                            j += 1
                        i += min(j - i, 5)
                        quote = None
                        break
                    i += 1
                if quote is not None:
                    return depth, quote
                continue
            end = text.find(quote, i)
            if end < 0:
                return depth, quote
            j = end
            while j < len(text) and text[j] == "'":
                j += 1
            i = end + min(j - end, 5)
            quote = None
            continue
        ch = text[i]
        if text.startswith('"""', i) or text.startswith("'''", i):
            quote = text[i : i + 3]
            i += 3
            continue
        if ch == '"':
            i += 1
            while i < len(text) and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
            continue
        if ch == "'":
            end = text.find("'", i + 1)
            i = len(text) if end < 0 else end + 1
            continue
        if ch == "#":
            break
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        i += 1
    return depth, quote


def statements(text: str) -> list[Statement]:
    out: list[Statement] = []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    table = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("["):
            header = stripped.split("#", 1)[0].strip()
            header = header[2:-2] if header.startswith("[[") else header[1:-1]
            table = header.strip()
            out.append(Statement(table, None, [line]))
            i += 1
            continue
        parsed = _parse_key_value_line(stripped)
        if parsed is None:
            out.append(Statement(table, None, [line]))
            i += 1
            continue
        key, raw_value = parsed
        start_i = i
        block = [line]
        depth, quote = value_open_depth(raw_value, 0, None)
        while (depth > 0 or quote is not None) and i + 1 < len(lines):
            i += 1
            block.append(lines[i])
            depth, quote = value_open_depth(lines[i], depth, quote)
        if depth > 0 or quote is not None:
            # Unterminated multi-line array/string at EOF: never absorb
            # subsequent comments, keys, or [tables] into this key's block,
            # or unsetting/updating this key would truncate the rest of the file.
            i = start_i
            block = [line]
        out.append(Statement(table, key, block))
        i += 1
    return out


_TOML_BASIC_ESCAPES: dict[str, str] = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


def _render_toml_string(value: str) -> str:
    """Render a TOML 1.0 basic string with valid Unicode escapes.

    BMP non-ASCII characters (<= U+FFFF) emit ``\\uXXXX`` to stay byte-identical
    with ``json.dumps`` and the Swift ``TOMLLines`` fixture; non-BMP characters
    (emoji, etc.) emit TOML's 8-digit ``\\UXXXXXXXX`` instead of invalid UTF-16
    surrogate pairs.
    """

    out = ['"']
    for ch in value:
        escaped = _TOML_BASIC_ESCAPES.get(ch)
        if escaped is not None:
            out.append(escaped)
            continue
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError(f"TOML strings cannot contain surrogate code point U+{code:04X}")
        if code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        elif code <= 0x7E:
            out.append(ch)
        elif code <= 0xFFFF:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    out.append('"')
    return "".join(out)


def render_value(value: Any) -> str:
    """A TOML value as MTPLX writes it: valid TOML strings, numbers, booleans
    and arrays of those (the same lines ``mtplx config set`` writes)."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(render_value(item) for item in value) + "]"
    if isinstance(value, str):
        return _render_toml_string(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"TOML numeric value must be finite, got {value!r}")
        return json.dumps(value)
    return json.dumps(value)


def set_top_level_values(text: str | None, updates: dict[str, Any]) -> str:
    """Set top-level keys (a value of None removes the key), keep the rest.

    A key that exists is replaced where it stands; duplicate top-level
    occurrences of an updated/removed key are dropped; a new key goes after
    the last top-level line, before the first table.
    """

    pending = dict(updates)
    handled: set[str] = set()
    out: list[str] = []
    first_table = None
    for statement in statements(text or ""):
        if statement.table == "" and statement.key is not None:
            if statement.key in pending:
                value = pending.pop(statement.key)
                handled.add(statement.key)
                if value is not None:
                    out.append(f"{statement.key} = {render_value(value)}")
                continue
            if statement.key in handled:
                continue
        if first_table is None and statement.key is None and statement.lines[0].strip().startswith("["):
            first_table = len(out)
        out.extend(statement.lines)
    added = [f"{key} = {render_value(value)}" for key, value in pending.items() if value is not None]
    if added:
        if first_table is None:
            out.extend(added)
        else:
            insert_at = first_table
            while insert_at > 0 and not out[insert_at - 1].strip():
                insert_at -= 1
            out[insert_at:insert_at] = added
    return "\n".join(out) + ("\n" if out else "")


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically via a same-directory temp file + ``os.replace``."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    try:
        existing_mode = target.stat().st_mode & 0o777
    except OSError:
        existing_mode = None
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if existing_mode is not None:
            try:
                os.chmod(tmp_path, existing_mode)
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
