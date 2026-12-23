#!/usr/bin/env python3
"""Check that built wheels carry every Metal file of this checkout, byte for byte and once.

    scripts/check_wheel_shaders.py dist/*.whl

``mtplx/**`` and ``vllm_metal/**`` ship where they stand. The shared shaders of ``native/kernels/v3`` ship inside the
package, as ``mtplx/native/kernels/v3``. A file that is missing, different or extra fails the command.
"""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADERS = (".metal", ".h")


def expected(root: Path) -> dict[str, bytes]:
    files = {}
    for folder, prefix in (("mtplx", ""), ("vllm_metal", ""), ("native/kernels/v3", "mtplx/")):
        for path in (root / folder).rglob("*"):
            if path.suffix in SHADERS:
                files[prefix + path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def problems(wheel: Path, root: Path = ROOT) -> list[str]:
    want = expected(root)
    with zipfile.ZipFile(wheel) as archive:
        # The optional QSA extension is a package of its own and brings its own files.
        have = {name: archive.read(name) for name in archive.namelist()
                if name.endswith(SHADERS) and not name.startswith("mtplx_qsa_kernels/")}
    return [f"{'missing' if name not in have else 'extra' if name not in want else 'different'}: {name}"
            for name in sorted(want.keys() | have.keys()) if want.get(name) != have.get(name)]


def main(wheels: list[str]) -> int:
    if not wheels:
        print(__doc__, file=sys.stderr)
        return 2
    failed = 0
    for wheel in wheels:
        found = problems(Path(wheel))
        failed += bool(found)
        print(f"{Path(wheel).name}: " + ("; ".join(found) if found else f"all {len(expected(ROOT))} Metal files match"))
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
