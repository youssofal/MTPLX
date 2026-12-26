"""Start MTPLX for real, up to the moment the server process would run, and say what the server would be given.

    HOME=<a throwaway home> python tests/launch_ways.py < launches.json > given.json

Used by ``test_app_cli_parity.py``. It runs in a process of its own: ``mtplx start`` writes the clients' settings files
into the home folder, and modules remember that folder from their import. No model is loaded and no port is opened.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import sys
from pathlib import Path


def _unfolded(names: dict) -> dict:
    """``blocks.{27}.weight`` stands for ``blocks.0.weight`` to ``blocks.26.weight``."""

    out = {}
    for name, what in names.items():
        front, brace, rest = name.partition("{")
        count, _, back = rest.partition("}")
        out.update({f"{front}{n}{back}": what for n in range(int(count))} if brace else {name: what})
    return _unfolded(out) if any("{" in name for name in out) else out


def _weights(path: Path, tensors: dict) -> None:
    """A weight file that ends after its header: the names, types and shapes are all a launch reads."""

    header = json.dumps({name: {"dtype": kind, "shape": shape, "data_offsets": [0, 0]} for name, (kind, shape) in tensors.items()}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def lay_down(packs: dict, models: Path) -> dict[str, Path]:
    """The stand-ins of ``fixtures/main_packs.json`` as folders, named as a download names them."""

    folders = {}
    for name, files in packs.items():
        folder = folders[name] = models / f"Youssofal--{name}"
        folder.mkdir(parents=True, exist_ok=True)
        trunk = {"model.embed_tokens.weight": ("BF16", [1])}
        for file, content in files.items():
            if file == "other_files":
                for other in content:
                    (folder / other).parent.mkdir(parents=True, exist_ok=True)
                    (folder / other).write_text("{}")
            elif file == "vision_tensors":
                trunk |= _unfolded(content)
            elif file == "draft_names":  # a pack whose draft heads lie among its other weights
                trunk |= _unfolded(dict.fromkeys(content, ("BF16", [1])))
            elif file.endswith(".safetensors"):
                (folder / file).parent.mkdir(parents=True, exist_ok=True)
                _weights(folder / file, _unfolded(content))
            else:
                (folder / file).write_text(json.dumps(content))
        _weights(folder / "model.safetensors", trunk)
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(trunk, "model.safetensors")}))
    return folders


class _Started(BaseException):
    """Raised where the server process would take over."""


def _run(argv: list[str], environment: dict[str, str]) -> dict:
    """What the server gets from ``mtplx ARGV`` in ``environment``: its settings, and the variables set for it on the way."""

    from mtplx import cli
    from mtplx.server import openai

    before, given = dict(os.environ), {}
    os.environ.update(environment)
    try:
        code = cli.main(argv)
        return {"error": f"mtplx {' '.join(argv)} ended with {code}"}
    except _Started as started:
        command, given = started.args
    finally:
        os.environ.clear()
        os.environ.update(before)
    os.environ.update(given)
    try:
        settings = vars(openai.parse_args(command[command.index("mtplx.server.openai") + 1 :]))
    finally:
        os.environ.clear()
        os.environ.update(before)
    # The one flag the server treats differently when it is given with its default value (Flash-Next's word table).
    settings["ngram_table_given"] = "ngram-table" in settings["_cli_flags"]
    return {
        "settings": {name: value for name, value in settings.items() if name not in ("_raw_args", "_cli_flags")},
        "environment": {name: value for name, value in given.items() if before.get(name) != value},
    }


def main() -> None:
    launches = json.load(sys.stdin)
    from mtplx.commands import public

    def started(command, environment):
        raise _Started([str(word) for word in command], dict(environment))

    public.os.execvpe = lambda _file, command, environment: started(command, environment)
    public._run_server_child_with_app_parent_watchdog = lambda command, *, env, **_: started(command, env)
    public._port_is_busy = lambda *_: False
    public._quickstart_require_pi_cli = lambda _args: True
    public._quickstart_require_agent_cli = lambda _args, _client: True
    given = []
    with contextlib.redirect_stdout(sys.stderr):
        for launch in launches:
            given.append(_run(launch["argv"], launch["environment"]))
    json.dump(given, sys.stdout, default=str)


if __name__ == "__main__":
    main()
