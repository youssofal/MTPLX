"""Read a module with the text of its ``.metal`` file back in place.

For the tests that hold kernel text to a rule: they see one source, wherever the text is kept.
"""

import inspect
import re
from pathlib import Path

from mtplx.metal_files import metal_beside

# ``neighbour._METAL["name"]`` stands in the neighbour's file, where it is read with the neighbour.
_PIECE = re.compile(r'(?<!\.)\b_METAL\["([^"]+)"\]')


def _literal(text: str) -> str:
    for quotes in ('"""', "'''"):
        if quotes not in text and not text.endswith((quotes[0], "\\")):
            return f"r{quotes}{text}{quotes}"
    return repr(text)


def _in_place(source: str, module: Path) -> str:
    if module.suffix != ".py" or not module.with_suffix(".metal").is_file():
        return source
    pieces = metal_beside(str(module))
    return _PIECE.sub(lambda found: _literal(pieces[found[1]]), source)


def module_source(path) -> str:
    """The Python source at ``path``, each ``_METAL["name"]`` written out as the string it stands for."""
    path = Path(path)
    return _in_place(path.read_text("utf-8"), path)


def function_source(function) -> str:
    """``inspect.getsource`` with the kernel text written out."""
    function = inspect.unwrap(function)
    return _in_place(inspect.getsource(function), Path(inspect.getsourcefile(function)))


def belongs_to_a_module(path: Path) -> bool:
    """Whether a ``.metal`` file holds the kernels of the module beside it, and so is read through it."""
    return path.suffix == ".metal" and path.with_suffix(".py").is_file()
