"""Does the server answer like the API of OpenAI, and like `rowhide chat`?

    make && python3 tests/server.py [answers|choice|stop|refusals|connections|conversation|shelf]

It serves tiny models with random weights, so the answers are nonsense, but always the same.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from broken import ENGINE, Q4_K, Model, gguf, numbers, tiny

CONTEXT = 1500
BLOCK = 256  # tokens, see src/shared.h
Answer = tuple[int, dict[str, Any]]


@contextmanager
def server(model: Path, *options: str, home: Path | None = None) -> Iterator[int]:
    """The port of a server with this model"""
    environment = os.environ | ({"HOME": str(home)} if home else {})
    how: list[str | Path] = [
        ENGINE,
        "--port",
        "0",
        "--context",
        str(CONTEXT),
        *options,
        "serve",
        model,
    ]
    with subprocess.Popen(how, stderr=subprocess.PIPE, text=True, env=environment) as running:
        try:
            assert running.stderr is not None
            for line in running.stderr:
                if line.startswith("ready at"):
                    break
            else:
                raise RuntimeError("the server does not start")
            threading.Thread(target=running.stderr.read, daemon=True).start()
            yield int(line.split(":")[2].split("/")[0])
            assert running.poll() is None, "the server has ended"
        finally:
            running.terminate()


def send(port: int, method: str, path: str, body: Any = None, **head: str) -> Answer:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    text = body if body is None or isinstance(body, (str, bytes)) else json.dumps(body)
    names = {"Content-Type": "application/json"} if body is not None else {}
    names |= {name.replace("_", "-"): value for name, value in head.items()}
    connection.request(method, path, text, names)
    answer = connection.getresponse()
    found: dict[str, Any] = json.loads(answer.read())
    connection.close()
    return answer.status, found


def ask(port: int, conversation: Any, **more: Any) -> Answer:
    body = {"messages": conversation, "max_tokens": 40} | more
    return send(port, "POST", "/v1/chat/completions", body)


def stream(port: int, messages: list[dict[str, Any]], **more: Any) -> list[dict[str, Any]]:
    body = {"messages": messages, "max_tokens": 40, "stream": True} | more
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    head = {"Content-Type": "application/json"}
    connection.request("POST", "/v1/chat/completions", json.dumps(body), head)
    parts = connection.getresponse().read().decode().split("\n\n")
    connection.close()
    assert parts[-2:] == ["data: [DONE]", ""], parts[-3:]
    return [json.loads(part.removeprefix("data: ")) for part in parts[:-2]]


def said(answer: Answer) -> str:
    code, body = answer
    assert code == 200, body
    text: str = body["choices"][0]["message"]["content"]
    return text


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def with_broken_token(model: Model) -> bytes:
    """The file of a model where the numbers of the token "~" are infinite."""
    table = model.find("token_embd.weight")
    assert table.format == Q4_K and model.find("output.weight")  # else it would break all scores
    old = numbers(table.name, table.shape, table.format, table.mean, table.spread)
    tokens = model.settings["tokenizer.ggml.tokens"]
    assert isinstance(tokens, list)
    row = len(old) // len(tokens)
    at = [str(each) for each in tokens].index("~") * row
    new = old[:at] + struct.pack("<e", math.inf) + old[at + 2 :]
    file = gguf(model)
    assert file.count(old) == 1
    return file.replace(old, new)


def test_answers(port: int) -> None:
    question = [user("Why is the sky blue?")]
    code, whole = ask(port, question)
    text = said((code, whole))
    assert (
        whole["object"] == "chat.completion"
        and whole["choices"][0]["message"]["role"] == "assistant"
    )
    usage = whole["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert whole["choices"][0]["finish_reason"] in ("stop", "length")

    parts = stream(port, question, stream_options={"include_usage": True})
    pieces = [part["choices"][0]["delta"].get("content", "") for part in parts[:-1]]
    assert "".join(pieces) == text and len(pieces) > 3
    assert parts[-2]["choices"][0]["finish_reason"] == whole["choices"][0]["finish_reason"]
    assert parts[-1]["usage"]["completion_tokens"] == usage["completion_tokens"]
    assert {part["object"] for part in parts} == {"chat.completion.chunk"}

    parted = [
        {
            "role": "user",
            "content": [{"type": "text", "text": t} for t in ("Why is ", "the sky blue?")],
        }
    ]
    assert said(ask(port, parted)) == text
    # the usual settings of other programs
    usual: dict[str, Any] = {
        "n": 1,
        "top_p": 1,
        "presence_penalty": 0,
        "stop": None,
        "user": "me",
        "tools": [],
    }
    assert said(ask(port, question, **usual)) == text


def test_conversation(port: int) -> None:
    """What the server still knows must not change an answer. After another text, it reads all of a
    conversation anew."""
    messages = [{"role": "system", "content": "Be brief."}, user("One? " * 30)]
    first: Any = None
    before = 0
    for turn in range(4):
        code, whole = ask(port, messages)
        text = said((code, whole))
        first = first or (list(messages), text)
        # It knows everything up to where its last answer began, at least.
        kept = whole["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert kept >= before - 2, (turn, kept, before)
        before = whole["usage"]["prompt_tokens"]
        said(ask(port, [user(f"something else {turn}")]))
        code, anew = ask(port, messages)
        assert anew["usage"]["prompt_tokens_details"]["cached_tokens"] < 20
        assert said((code, anew)) == text, turn
        messages += [{"role": "assistant", "content": text}, user(f"And {turn}?")]
    assert said(ask(port, first[0])) == first[1]  # back to an earlier place


def test_choice(port: int) -> None:
    question = [user("Why?")]
    hot = {"temperature": 1.5, "seed": 7}
    text = said(ask(port, question, **hot))
    assert said(ask(port, question, **hot)) == text
    assert said(ask(port, question, temperature=1.5, seed=8)) != text
    assert said(ask(port, question, temperature=1.5)) != said(ask(port, question, temperature=1.5))
    assert said(ask(port, question)) == said(ask(port, question, temperature=0, seed=8))


def test_stop(port: int) -> None:
    question = [user("Why is the sky blue?")]
    text = said(ask(port, question))
    stop = text[10:13]
    for more in ({"stop": stop}, {"stop": ["not in there", stop]}):
        code, whole = ask(port, question, **more)
        assert said((code, whole)) == text[: text.index(stop)]
        assert whole["choices"][0]["finish_reason"] == "stop"
        parts = stream(port, question, **more)
        pieces = [part["choices"][0]["delta"].get("content", "") for part in parts]
        assert "".join(pieces) == text[: text.index(stop)]


def test_refusals(port: int) -> None:
    good = [user("Why?")]
    for more, reason in (
        ({"messages": []}, "messages"),
        ({"messages": "Why?"}, "messages"),
        ({"messages": [{"role": "user"}]}, "content"),
        ({"messages": [{"role": "cat", "content": "x"}]}, "role"),
        ({"messages": [*good, {"role": "assistant", "content": "x"}]}, "last"),
        ({"messages": [user("Why? " * 5000)]}, "--context"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "only text"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": 1.5}, "max_tokens"),
        ({"temperature": -1}, "temperature"),
        ({"temperature": "hot"}, "temperature"),
        ({"min_p": 2}, "min-p"),
        ({"seed": -1}, "seed"),
        ({"top_p": 0.9}, "top_p"),
        ({"n": 2}, "n is not"),
        ({"stream": 1}, "stream"),
        ({"stop": [""]}, "stop"),
        ({"stop": 3}, "stop"),
        ({"logprobs": True}, "logprobs"),
        ({"tools": [{"type": "function"}]}, "tools"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
    ):
        code, body = ask(port, good, **more)
        assert code == 400 and reason in body["error"]["message"], (more, code, body)
    path = "/v1/chat/completions"
    for text in ("", "{", "[]", "null", b'{"messages": "\xff"}'):
        assert send(port, "POST", path, text)[0] in (400, 411), text
    assert send(port, "GET", path)[0] == 404 and send(port, "GET", "/")[0] == 404
    # what a page in a browser could send
    body = {"messages": good}
    assert send(port, "POST", path, body, Host="example.com")[0] == 403
    assert send(port, "POST", path, body, Host="localhost.example.com:80")[0] == 403
    assert send(port, "GET", "/v1/models", Host="example.com")[0] == 403
    assert send(port, "POST", path, json.dumps(body), Content_Type="text/plain")[0] == 415
    assert send(port, "POST", path, "x", Content_Length="99999999999")[0] == 400
    assert send(port, "POST", path, "x", Content_Length="999999999")[0] == 413


def test_connections(port: int) -> None:
    for text in (
        b"",
        b"\r\n\r\n",
        b"GET\r\n\r\n",
        b"GET / HTTP/1.1\r\nHost\r\n\r\n",
        b"\0" * 100_000,
    ):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
            raw.sendall(text)
            raw.shutdown(socket.SHUT_WR)
            while raw.recv(4096):
                pass
    # many at once get the same answers as one after the other
    questions = [[user(f"Number {i}?")] for i in range(8)]
    alone = [said(ask(port, question)) for question in questions]
    found: list[str] = [""] * len(questions)

    def put(i: int) -> None:
        found[i] = said(ask(port, questions[i]))

    threads = [threading.Thread(target=put, args=(i,)) for i in range(len(questions))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert found == alone
    # somebody who leaves does not keep the others waiting
    long = {"max_tokens": 1400, "temperature": 5, "seed": 3}
    start = time.monotonic()
    code, whole = ask(port, questions[3], **long)
    needed = time.monotonic() - start
    assert whole["usage"]["completion_tokens"] > 800, "this test needs another seed"
    body = json.dumps({"messages": questions[3], "stream": True} | long)
    head = ["POST /v1/chat/completions HTTP/1.1", "Host: localhost"]
    head += ["Content-Type: application/json", f"Content-Length: {len(body)}", "", body]
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        raw.sendall("\r\n".join(head).encode())
        raw.recv(100)
    start = time.monotonic()
    assert said(ask(port, questions[0])) == alone[0]
    assert time.monotonic() - start < needed / 3, needed
    assert send(port, "GET", "/health") == (200, {"status": "ok"})
    assert send(port, "GET", "/v1/models?x=1")[1]["data"][0]["id"].endswith(".gguf")


def test_broken_token(port: int) -> None:
    """A text that the model cannot calculate must not harm the ones after it."""
    good = [user("Why is the sky blue?")]
    text = said(ask(port, good))
    code, body = ask(port, [user("Why is ~ the sky blue? " * 40)])
    assert code == 500 and "no numbers" in body["error"]["message"], (code, body)
    assert said(ask(port, good)) == text


def test_shelf(model: Path) -> None:
    """With --keep, a new server goes on with old texts, and the answers stay the same."""
    long = [user("Tell me about the rain. " * 30)]
    asked = [
        long,
        [user("Something else. " * 40)],
        [*long, {"role": "assistant", "content": "It falls."}, user("And then? " * 30)],
    ]

    def ask_all(port: int) -> tuple[list[str], list[int]]:
        texts, known = [], []
        for conversation in asked:
            answer = ask(port, conversation)
            texts.append(said(answer))
            known.append(answer[1]["usage"]["prompt_tokens_details"]["cached_tokens"])
            assert known[-1] < answer[1]["usage"]["prompt_tokens"]
        said(ask(port, [user("ok")]))  # after that, the last one is on the SSD
        return texts, known

    with server(model) as port:
        texts, known = ask_all(port)
        assert max(known) < 20, known
    with tempfile.TemporaryDirectory() as place:
        home = Path(place)
        with server(model, "--keep", "1", home=home) as port:
            again, known = ask_all(port)
            assert again == texts and max(known[:2]) < 20 and known[2] >= BLOCK, known
        shelf = home / "Library" / "Caches" / "rowhide"
        files = sorted(shelf.iterdir())
        assert files and all(len(file.name) == 64 for file in files), files
        with server(model, "--keep", "1", home=home) as port:
            again, known = ask_all(port)
            assert again == texts and all(k >= BLOCK and k % BLOCK == 0 for k in known), known
        for file in files[::2]:
            file.write_bytes(file.read_bytes()[:-1] + b"?")
        with server(model, "--keep", "1", home=home) as port:
            assert ask_all(port)[0] == texts
        for file in shelf.iterdir():
            file.unlink()
        shelf.chmod(0o500)  # it cannot write there now
        with server(model, "--keep", "1", home=home) as port:
            assert ask_all(port)[0] == texts
        shelf.chmod(0o700)


TESTS = (
    test_answers,
    test_choice,
    test_stop,
    test_refusals,
    test_connections,
    test_conversation,
)


def main() -> int:
    only = sys.argv[1] if sys.argv[1:] else ""
    lfm, minicpm = tiny("lfm2moe"), tiny("minicpm5_moe")
    files = [
        ("lfm2moe", gguf(lfm), TESTS),
        ("minicpm5_moe", gguf(minicpm), TESTS),
        ("broken_token", with_broken_token(minicpm), (test_broken_token,)),
    ]
    count = 0
    with tempfile.TemporaryDirectory() as place:
        for name, data, tests in files:
            path = Path(place) / f"{name}.gguf"
            path.write_bytes(data)
            wanted = [test for test in tests if test.__name__.endswith(only)]
            if not wanted:
                continue
            with server(path) as port:
                for test in wanted:
                    try:
                        test(port)
                    except AssertionError:
                        print(f"server: WRONG, {test.__name__} with {name}", flush=True)
                        raise
                    count += 1
        for name, _, _ in files[:2] if "shelf".endswith(only) else []:
            try:
                test_shelf(Path(place) / f"{name}.gguf")
            except AssertionError:
                print(f"server: WRONG, test_shelf with {name}", flush=True)
                raise
            count += 1
    print(f"server: ok, {count} tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
