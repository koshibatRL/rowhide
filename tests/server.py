"""Does the server answer like the API of OpenAI, and like `rowhide chat`?

    make && python3 tests/server.py [answers|choice|stop|refusals|connections|conversation|
                                     broken_token|ends|start|shelf]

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
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any

from broken import ENGINE, MARKS, Q4_K, Model, gguf, numbers, tiny

SOURCES = Path(__file__).resolve().parent.parent / "src"
KERNELS = ("shared.h", "kernels.metal", "batch.metal")
CONTEXT = 1500
BLOCK = 256  # tokens, see src/shared.h
Answer = tuple[int, dict[str, Any]]


@contextmanager
def server(
    model: Path,
    *options: str,
    home: Path | None = None,
    extra: Mapping[str, str] = MappingProxyType({}),
) -> Iterator[int]:
    """The port of a server with this model"""
    environment = os.environ | ({"HOME": str(home)} if home else {}) | dict(extra)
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


def written(model: Model, place: Path, question: str, count: int) -> list[int]:
    """The tokens of the answer, without the server"""
    path, text, asked = (place / name for name in ("written.gguf", "text", "asked"))
    path.write_bytes(gguf(model))
    text.write_text(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    how = {"capture_output": True, "text": True, "check": True}
    asked.write_text(subprocess.run([ENGINE, "tokens", path, text], **how).stdout)  # type: ignore
    done = subprocess.run([ENGINE, "write", path, asked, str(count)], **how)  # type: ignore
    tokens: list[int] = json.loads(done.stdout)["tokens"]
    return tokens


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
    for most in (1, 7):
        code, whole = ask(port, question, max_tokens=most)
        assert whole["usage"]["completion_tokens"] == most
        assert whole["choices"][0]["finish_reason"] == "length"
        assert text.startswith(said((code, whole))) and said((code, whole))
    # the usual settings of other programs
    usual: dict[str, Any] = {
        "model": "gpt-5",
        "logprobs": False,
        "logit_bias": {},
        "frequency_penalty": 0.0,
        "store": True,
        "metadata": {"a": "b"},
        "n": 1,
        "top_p": 1,
        "presence_penalty": 0,
        "stop": None,
        "user": "me",
        "tools": [],
        "tool_choice": "auto",
        "modalities": ["text"],
        "echo": False,
        "seed": -1,
    }
    assert said(ask(port, question, **usual)) == text
    # the most likely token is never one that these leave out
    assert said(ask(port, question, temperature=0, top_p=0.5, top_k=40)) == text
    assert ask(port, question, temperature=1, top_k=-1, max_tokens=1)[0] == 200
    longest = ask(port, question, max_tokens=-1)  # as many as fit
    assert said(longest).startswith(text)
    done = longest[1]["choices"][0]["finish_reason"], longest[1]["usage"]["total_tokens"]
    assert done[0] == "stop" or done == ("length", CONTEXT), done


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
    best = said(ask(port, question))
    assert said(ask(port, question, temperature=0, seed=8)) == best
    assert said(ask(port, question, temperature=1.5, seed=7, min_p=1)) == best
    assert said(ask(port, question, temperature=1e-40, seed=7)) == best
    # who says it matters
    rule = "Be brief."
    by_system = said(ask(port, [{"role": "system", "content": rule}, *question]))
    assert by_system != said(ask(port, [user(rule), *question]))
    assert by_system == said(ask(port, [{"role": "developer", "content": rule}, *question]))


def test_stop(port: int) -> None:
    question = [user("Why is the sky blue?")]
    text = said(ask(port, question))
    stop = text[10:13]
    for more in ({"stop": stop}, {"stop": ["not in there", stop]}, {"stop": [stop, "not there"]}):
        code, whole = ask(port, question, **more)
        assert said((code, whole)) == text[: text.index(stop)]
        assert whole["choices"][0]["finish_reason"] == "stop"
        parts = stream(port, question, **more)
        pieces = [part["choices"][0]["delta"].get("content", "") for part in parts]
        assert "".join(pieces) == text[: text.index(stop)]
    # what looks like the beginning of a stop, at the end
    never = text[-3:] + "\n"
    assert said(ask(port, question, stop=never)) == text
    pieces = [
        part["choices"][0]["delta"].get("content", "")
        for part in stream(port, question, stop=never)
    ]
    assert "".join(pieces) == text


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
        ({"seed": -2}, "seed"),
        ({"max_tokens": -2}, "max_tokens"),
        ({"temperature": 0.1, "top_p": 0.9}, "top_p"),
        ({"n": 2}, "n is not"),
        ({"stream": 1}, "stream"),
        ({"stop": [""]}, "stop"),
        ({"stop": 3}, "stop"),
        ({"logprobs": True}, "logprobs"),
        ({"tools": [{"type": "function"}]}, "tools"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"typical_p": 0.5}, "typical_p"),
        ({"mirostat": 2}, "mirostat"),
        ({"logprobs": 5}, "logprobs"),
        ({"ignore_eos": True}, "ignore_eos"),
        ({"reasoning_effort": "high"}, "reasoning_effort"),
        ({"stop_token_ids": [3]}, "stop_token_ids"),
        ({"chat_template_kwargs": {"enable_thinking": False}}, "chat_template_kwargs"),
        ({"some_new_thing": 0.5}, "some_new_thing"),
        ({"enable_thinking": False}, "enable_thinking"),
        ({"skip_special_tokens": False}, "skip_special_tokens"),
        ({"tool_choice": "required"}, "tool_choice"),
        ({"tool_choice": {"type": "function"}}, "tool_choice"),
        ({"modalities": ["text", "audio"]}, "only be text"),
        ({"modalities": ["audio"]}, "only be text"),
        ({"temperature": 1, "top_p": 0.5}, "top_p"),
        ({"temperature": 1, "top_k": 5}, "top_k"),
        ({"messages": [{**good[0], "prefix": False}]}, "prefix"),
        ({"messages": [{**good[0], "tool_calls": [{"id": "1"}]}]}, "tool_calls"),
        ({"messages": good, "metadata": [0] * 150_000}, "too many"),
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
    # more clients than it takes, one of whom never stops sending
    idle = [socket.create_connection(("127.0.0.1", port), timeout=10) for _ in range(64)]
    time.sleep(0.2)
    done = threading.Event()

    def drip() -> None:
        with suppress(OSError), socket.create_connection(("127.0.0.1", port)) as slow:
            while not done.wait(0.2):
                slow.sendall(b"x")

    dripping = threading.Thread(target=drip)
    dripping.start()
    time.sleep(0.4)
    for each in idle:
        each.close()
    start = time.monotonic()
    while True:
        with suppress(OSError, http.client.HTTPException, ValueError):
            if send(port, "GET", "/health")[0] == 200:
                break
        assert time.monotonic() - start < 3, "nobody can come in"
    done.set()
    dripping.join()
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
    # The engine reads 32 rows of the cache at once, also those after the text. So one of the good
    # texts has to end within them, and the bad one must leave no numbers in any row.
    for good in ([user("Why is the sky blue")], [user("Why is the sky blue?")]):
        text = said(ask(port, good))
        code, body = ask(port, [user("~" * 300)])
        assert code == 500 and "no numbers" in body["error"]["message"], (code, body)
        assert said(ask(port, good)) == text
    path, head = "/v1/chat/completions", {"Content-Type": "application/json"}
    request = json.dumps({"messages": [user("Why is ~ the sky blue?")], "stream": True})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    connection.request("POST", path, request, head)
    parts = connection.getresponse().read().decode().split("\n\n")
    connection.close()
    assert "no numbers" in parts[-2] and "error" in json.loads(parts[-2].removeprefix("data: ")), (
        parts
    )
    assert not any("HTTP/1.1" in part or "[DONE]" in part for part in parts), parts
    assert said(ask(port, good)) == text


def test_ends(model: Model) -> None:
    """An answer that the model itself ends, and that has a character in three tokens"""
    question, count = "Why is the sky blue?", 30
    with tempfile.TemporaryDirectory() as name:
        place = Path(name)
        tokens = written(model, place, question, count)
        once = [
            i
            for i, token in enumerate(tokens)
            if tokens.count(token) == 1
            and token >= len(MARKS) + 94  # no byte alone, as in questions
        ]
        first = next(i for i in once if i > 1 and i + 1 in once and i + 2 in once)
        end = next(i for i in once if i > first + 4)
        words = model.settings["tokenizer.ggml.tokens"]
        assert isinstance(words, list)
        new = [str(word) for word in words]
        # the bytes E3 81 82, in the letters that a vocabulary has for them
        for i, letter in enumerate(("\u00e3", "\u0123", "\u0124")):
            new[tokens[first + i]] = letter
        other = model.setting("tokenizer.ggml.tokens", new)
        other = other.setting("tokenizer.ggml.eos_token_id", tokens[end])
        path = place / "ends.gguf"
        path.write_bytes(gguf(other))
        before = "".join(str(words[t]) for t in tokens[:first])
        text = before + "\u3042" + "".join(str(words[t]) for t in tokens[first + 3 : end])
        with server(path) as port:
            code, whole = ask(port, [user(question)], max_tokens=count)
            assert said((code, whole)) == text, (said((code, whole)), text)
            assert whole["choices"][0]["finish_reason"] == "stop"
            parts = stream(port, [user(question)], max_tokens=count)
            pieces = [part["choices"][0]["delta"].get("content", "") for part in parts]
            assert "\u3042" in pieces and "".join(pieces) == text, pieces
            assert parts[-1]["choices"][0]["finish_reason"] == "stop"
            # in the middle of the character
            assert said(ask(port, [user(question)], max_tokens=first + 2)).startswith(before)


def test_start(path: Path) -> None:
    """The options of the program, and a port that another program has"""
    hot = ("--temperature", "1.5", "--seed", "7")
    with server(path, *hot) as port:
        texts = {said(ask(port, [user("Why?")])) for _ in range(2)}
        assert texts == {said(ask(port, [user("Why?")], seed=7, temperature=1.5))}
        assert said(ask(port, [user("Why?")], seed=8)) not in texts
    with server(path, *hot[:2]) as port:
        assert len({said(ask(port, [user("Why?")])) for _ in range(2)}) == 2
    for host in ("0.0.0.0", "127.0.0.1"):
        with socket.create_server((host, 0)) as other:
            port = other.getsockname()[1]
            how: list[str | Path] = [ENGINE, "--port", str(port), "--context", "100", "serve", path]
            try:
                done = subprocess.run(how, capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired as late:
                raise AssertionError("it takes the port of another program") from late
            assert done.returncode == 1 and "another program uses port" in done.stderr, done


def test_lost_end(model: Model) -> None:
    """The SSD fails while the model reads a question, or while it writes the answer. The next
    question must not notice it."""
    many = tiny(model.kind, experts=160)
    with tempfile.TemporaryDirectory() as place:
        path = Path(place) / "shorter.gguf"
        data = gguf(many)
        path.write_bytes(data)
        with server(path, "--share", "0.25", "--cpu", "0.5") as port:
            good = [user("Tell me about the rain. " * 20)]
            text = said(ask(port, good, max_tokens=5))
            for i in range(20):
                with path.open("r+b") as file:
                    file.truncate(len(data) // 3)
                code, body = ask(port, [user(f"{i} is a number. " * 20)], max_tokens=5)
                assert code == 500 and "cannot read" in body["error"]["message"], (code, body)
                with path.open("r+b") as file:
                    file.write(data)
                assert said(ask(port, good, max_tokens=5)) == text
            lost = 0
            for i in range(20):
                body = {"messages": [user(f"Is {i} a number?")], "max_tokens": 400, "stream": True}
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
                head = {"Content-Type": "application/json"}
                connection.request("POST", "/v1/chat/completions", json.dumps(body), head)
                answer = connection.getresponse()
                line = b""
                while b'"content": "' not in line or b'"content": ""' in line:
                    line = answer.readline()  # until it has read the question
                    assert line, "no answer"
                with path.open("r+b") as file:
                    file.truncate(len(data) // 3)
                lost += b"cannot read" in answer.read()
                connection.close()
                with path.open("r+b") as file:
                    file.write(data)
                assert said(ask(port, good, max_tokens=5)) == text
            assert lost > 10, lost  # some answers may end before


def test_shelf(model: Model) -> None:
    """With --keep, a new server goes on with old texts, and the answers stay the same. But it uses
    nothing that another model or other kernels have left."""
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

    # like the model, but with other numbers in one place
    strange = model.matrix("blk.1.attn_output.weight", spread=0.5)
    with tempfile.TemporaryDirectory() as place:
        home = Path(place)
        path, other, kernels = (home / name for name in ("model.gguf", "other.gguf", "kernels"))
        path.write_bytes(gguf(model))
        other.write_bytes(gguf(strange))
        source = "".join((SOURCES / name).read_text() for name in KERNELS)
        turn = "turns[args.at*(D/2) + "
        assert turn in source
        kernels.write_text(source.replace(turn, "turns["))  # the same for all positions
        answers = []
        for each, how in ((path, {}), (other, {}), (path, {"ROWHIDE_KERNELS": str(kernels)})):
            with server(each, extra=how) as port:
                texts, known = ask_all(port)
                assert max(known) < 20, known
                answers.append(texts)
            with server(each, "--keep", "1", home=home, extra=how) as port:
                again, known = ask_all(port)
                assert again == texts and max(known[:2]) < 20 and known[2] >= BLOCK, known
        assert answers[0] != answers[1] and answers[0] != answers[2], "nobody could notice it"
        texts = answers[0]
        shelf = home / "Library" / "Caches" / "rowhide"
        files = sorted(shelf.iterdir())
        assert files and all(len(file.name) == 64 for file in files), files
        with server(path, "--keep", "1", home=home) as port:
            again, known = ask_all(port)
            assert again == texts and all(k >= BLOCK and k % BLOCK == 0 for k in known), known
        for file in files[::2]:
            file.write_bytes(file.read_bytes()[:-1] + b"?")
        with server(path, "--keep", "1", home=home) as port:
            assert ask_all(port)[0] == texts
        for file in shelf.iterdir():
            file.unlink()
        shelf.chmod(0o500)  # it cannot write there now
        with server(path, "--keep", "1", home=home) as port:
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
        for model in (lfm, minicpm):
            path = Path(place) / f"{model.kind}.gguf"
            for own, start in (
                (test_ends, partial(test_ends, model)),
                (test_start, partial(test_start, path)),
                (test_lost_end, partial(test_lost_end, model)),
                (test_shelf, partial(test_shelf, model)),
            ):
                if not own.__name__.endswith(only):
                    continue
                try:
                    start()
                except AssertionError:
                    print(f"server: WRONG, {own.__name__} with {model.kind}", flush=True)
                    raise
                count += 1
    print(f"server: ok, {count} tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
