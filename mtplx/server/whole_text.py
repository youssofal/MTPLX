"""Half an emoji in a request becomes U+FFFD, as browsers write it.

A client that cuts a long tool result counts UTF-16 units, so the cut can fall
inside an emoji. JSON carries the half that is left (``"\\ud83d"``), but no
tokenizer takes it: the request failed, and so did every later one of that
chat, because it holds the same text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from fastapi import Request
from fastapi.routing import APIRoute

_ESCAPED = re.compile(rb"\\u[dD][89a-fA-F]")
_HALF = re.compile("[\ud800-\udfff]")


def _whole(value: Any) -> Any:
    if isinstance(value, str):
        return value if value.isascii() else _HALF.sub("\ufffd", value)
    if isinstance(value, list):
        return [_whole(item) for item in value]
    if isinstance(value, dict):
        return {_whole(key): _whole(item) for key, item in value.items()}
    return value


class _WholeTextRequest(Request):
    async def json(self) -> Any:
        value = await super().json()
        return _whole(value) if _ESCAPED.search(await self.body()) else value


class WholeTextRoute(APIRoute):
    def get_route_handler(self) -> Callable[..., Any]:
        handle = super().get_route_handler()

        async def handle_whole_text(request: Request) -> Any:
            return await handle(_WholeTextRequest(request.scope, request.receive))

        return handle_whole_text
