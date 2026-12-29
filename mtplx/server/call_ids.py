"""A tool call's id also tells in which order the model wrote its arguments.

A client sends a call back under the id it got, but not always as it got it:
Claude Code 2.1.358 puts the arguments of Bash, Write and Edit in an order of
its own and adds ``replace_all: false`` to every Edit. In JSON that is the same
call. In the prompt it is not what the model wrote, so the prompt parted from
the saved chat at the first moved argument and the answer was read again.

The id comes back whatever the client does, after a restart too. Behind its
last ``_`` stands one letter for each argument, in the model's order: ``a`` for
the first name in the alphabet. No words are kept here: the prompt gets what
the client sent, only in that order.

A call that leaves while the model writes it (mtplx/server/live_calls.py) has
its id before all its arguments are known. Capital letters then name the ones
that are, ``A`` for the first name the tool declares; what follows them keeps
the client's order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from string import ascii_lowercase, ascii_uppercase
from typing import Any


def id_with_argument_order(call_id: str, arguments: Mapping[str, Any]) -> str:
    names = sorted(arguments)
    # Cloud services refuse an id of more than 40 characters, should the chat move there.
    if not 0 < len(names) <= min(len(ascii_lowercase), 39 - len(call_id)):
        return call_id
    return call_id + "_" + "".join(ascii_lowercase[names.index(name)] for name in arguments)


def id_with_first_arguments(call_id: str, names: Iterable[str], declared: Iterable[str]) -> str:
    """The id of a call whose first arguments are ``names``, of a tool that declares ``declared``."""
    names, declared = list(dict.fromkeys(names)), sorted(declared)
    if len(names) == len(declared):  # nothing can follow
        return id_with_argument_order(call_id, dict.fromkeys(names))
    if not 0 < len(names) <= min(len(ascii_uppercase), 39 - len(call_id)) or len(declared) > len(ascii_uppercase):
        return call_id
    return call_id + "_" + "".join(ascii_uppercase[declared.index(name)] for name in names)


def begun_before_orders(calls: Iterable[tuple[str, Mapping[str, Any]]]) -> bool:
    """Whether 3.1 or another server began the chat with these ``calls`` (id, arguments): the first id that could tell an
    order tells none."""
    for call_id, arguments in calls:
        order = call_id.rpartition("_")[2]
        if order and (sorted(order) == list(ascii_lowercase[: len(order)]) or set(order) <= set(ascii_uppercase)):
            return False
        if id_with_argument_order(call_id, arguments) != call_id:
            return True
    return False


def arguments_as_written(
    call_id: str, sent: dict[str, Any], schema: Any
) -> dict[str, Any]:
    """``sent`` in the order its id tells. An argument the model did not write
    is left out if it only repeats the default that the tool's own ``schema``
    names. A call whose id tells no order that fits stays as it was sent."""

    properties = schema.get("properties") if isinstance(schema, dict) else None
    defaults = {
        name: json.dumps(declared["default"])
        for name, declared in (properties if isinstance(properties, dict) else {}).items()
        if isinstance(declared, dict) and "default" in declared
    }
    added = {name for name in defaults.keys() & sent.keys() if json.dumps(sent[name]) == defaults[name]}
    order = call_id.rpartition("_")[2]
    if order and set(order) <= set(ascii_uppercase) and isinstance(properties, dict):
        declared = dict(zip(ascii_uppercase, sorted(properties)))
        first = [declared.get(letter) for letter in order]
        if not set(first) <= sent.keys():
            return sent
        return {name: sent[name] for name in (*first, *(name for name in sent if name not in added))}
    for names in (sorted(sent.keys() - added), sorted(sent)):
        if names and sorted(order) == list(ascii_lowercase[: len(names)]):
            written = (names[ascii_lowercase.index(letter)] for letter in order)
            return {name: sent[name] for name in written}
    return sent
