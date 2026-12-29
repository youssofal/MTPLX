"""A picture's web address nobody answers is refused with a sentence (400).

`urlopen` raises OSError and HTTPException there, the callers expect ValueError:
the request ended as a bare 500, "internal server error; see the MTPLX server log".
"""

import socket
import threading

import pytest

from mtplx.server import openai


@pytest.fixture
def answers():
    """A server on this machine that says one thing to whoever asks, then hangs up."""
    listening = []

    def start(words: bytes) -> str:
        door = socket.create_server(("127.0.0.1", 0))
        listening.append(door)

        def serve() -> None:
            guest, _ = door.accept()
            with guest:
                guest.recv(4096)
                guest.sendall(words)

        threading.Thread(target=serve, daemon=True).start()
        return f"http://127.0.0.1:{door.getsockname()[1]}/cat.png?key=secret"

    yield start
    for door in listening:
        door.close()


def refusal(url: str) -> str:
    with pytest.raises(ValueError) as caught:
        openai._image_bytes_from_url(url)
    assert "secret" not in str(caught.value)
    return str(caught.value)


def test_nobody_listens() -> None:
    with socket.create_server(("127.0.0.1", 0)) as door:
        port = door.getsockname()[1]
    said = refusal(f"http://127.0.0.1:{port}/cat.png?key=secret")
    assert said == "the image could not be loaded from 127.0.0.1: Connection refused"


def test_the_address_has_no_picture(answers) -> None:
    said = refusal(answers(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"))
    assert said == "the image could not be loaded from 127.0.0.1: HTTP Error 404: Not Found"


@pytest.mark.parametrize("words", [b"", b"not HTTP at all\r\n\r\n"])
def test_the_other_side_hangs_up_or_talks_nonsense(answers, words) -> None:
    assert refusal(answers(words)).startswith("the image could not be loaded from 127.0.0.1: ")


@pytest.mark.parametrize("url", ["http://127.0.0.1:door/cat.png?key=secret", "http://127.0.0.1/cat pic.png?key=secret"])
def test_an_address_that_is_none(url) -> None:
    assert refusal(url) == "the image_url is not a valid address"


def test_a_picture_still_comes_through(answers) -> None:
    url = answers(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nPNG!")
    assert openai._image_bytes_from_url(url) == b"PNG!"
