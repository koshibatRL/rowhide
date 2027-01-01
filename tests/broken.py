"""Does the engine answer with a good model, and refuse a broken one instead of crashing?

    make build/rowhide && python3 tests/broken.py [PART_OF_A_NAME]

Makes five tiny models with random weights, one of each kind that the engine knows, and makes sure
that it runs them, and prints what it writes as text. Then it breaks them, in one place at a time.
The engine passes if it refuses each of these with a reason, in time. A GPU that fails is no
refusal, and "vector" is no reason. It also tries wrong commands, and a file that loses its end
while the engine is using it.

These changes are missing on purpose, because the model is as good as before:
  - a context_length that is too large or odd: it is only a promise, no matrix depends on it, and
    the engine calculates the angles for any position
  - a matrix that really is in Q6_K instead of Q4_K, or the other way round: the engine knows both.
    So here the file only claims the other format
  - a model without an output.weight, or an LFM2.5 that has one: a model without it uses the
    embeddings again, by the custom of GGUF
  - an empty table of words, when the engine only writes: it takes and prints numbers of tokens.
    So here it has to turn a text into tokens
  - square matrices with width and rows swapped
"""

from __future__ import annotations

import fcntl
import itertools
import json
import math
import os
import random
import re
import signal
import string
import struct
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Union

ENGINE = Path(__file__).resolve().parent.parent / "build" / "rowhide"
LOCK = Path("/tmp/one-model-at-a-time.lock")  # see wait_for_turn() in main.cpp
DATE = 1_700_000_000_000_000_000  # of a file, in nanoseconds
SECONDS = 20
AT_ONCE = 2  # engines; each compiles its kernels, and many at once bring the computer to its knees
WRITTEN = 5  # tokens
ANSWER = 8  # tokens
SHARE = 0.5  # of the experts in memory, when the SSD brings the others

WIDTH, HEADS, HIDDEN, WORDS = 256, 4, 512, 1024
F32, F16, Q4_K, Q6_K = 0, 1, 12, 14  # the numbers of the formats in a file
IN_BLOCK = {F32: 1, F16: 1, Q4_K: 256, Q6_K: 256}
ALIGN = 32
MARKS = ["<s>", "</s>", "<|im_start|>", "<|im_end|>"]  # the first tokens; the others are letters

Value = Union[bool, int, float, str, list[int], list[str]]


@dataclass(frozen=True)
class Matrix:
    name: str
    shape: tuple[int, ...]  # numbers in a row, rows, copies
    format: int
    mean: float = 0
    spread: float = 1
    first: float | None = None  # of the numbers, if it is not like the others
    claimed: int | None = None  # the format that the file names, if it is not the true one
    start: int | None = None  # the same for the place of the numbers


@dataclass(frozen=True)
class Model:
    kind: str
    settings: Mapping[str, Value]
    matrices: tuple[Matrix, ...]

    def find(self, name: str) -> Matrix:
        [found] = [matrix for matrix in self.matrices if matrix.name == name]
        return found

    def new_setting(self, name: str, value: Value) -> Model:
        key = f"{self.kind}.{name}"
        assert key not in self.settings
        return replace(self, settings={**self.settings, key: value})

    def setting(self, name: str, value: Value) -> Model:
        """With another value for a setting that is there."""
        key = name if name in self.settings else f"{self.kind}.{name}"
        assert key in self.settings and self.settings[key] != value
        return replace(self, settings={**self.settings, key: value})

    def matrix(self, old: str, **changes: object) -> Model:
        """With other facts about one matrix."""
        new = replace(self.find(old), **changes)  # type: ignore[arg-type]
        assert new != self.find(old)
        return replace(self, matrices=tuple(new if m.name == old else m for m in self.matrices))

    def without(self, name: str) -> Model:
        gone = self.find(name)
        return replace(self, matrices=tuple(m for m in self.matrices if m is not gone))

    def plus(self, matrix: Matrix) -> Model:
        return replace(self, matrices=(*self.matrices, matrix))


@lru_cache(maxsize=128)
def numbers(name: str, shape: tuple[int, ...], how: int, mean: float, spread: float) -> bytes:
    """Random numbers, always the same for the same matrix."""
    rng = random.Random(f"{name} {shape}")
    count = math.prod(shape)
    if how in (F32, F16):
        letter = "f" if how == F32 else "e"
        return struct.pack(f"<{count}{letter}", *(rng.gauss(mean, spread) for _ in range(count)))
    size = 1 / math.sqrt(max(shape[0], 1))
    blocks = []
    for _ in range(count // 256):
        step = size * spread * rng.uniform(0.7, 1.3)
        if how == Q4_K:
            scales = struct.pack("<ee", step / 166, step / 166 * 7.5)
            blocks.append(scales + rng.randbytes(12 + 128))
        else:
            blocks.append(rng.randbytes(128 + 64 + 16) + struct.pack("<e", step / 1350))
    return b"".join(blocks)


def text(value: str) -> bytes:
    return struct.pack("<Q", len(value.encode())) + value.encode()


def encoded(value: Value) -> bytes:
    """The kind of a setting and its value."""
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return struct.pack("<Ii", 5, value) if value < 0 else struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + text(value)
    if value and isinstance(value[0], int):
        return struct.pack(f"<IIQ{len(value)}i", 9, 5, len(value), *value)
    return struct.pack("<IIQ", 9, 8, len(value)) + b"".join(text(str(each)) for each in value)


def padded(data: bytes, align: int) -> bytes:
    return data + bytes(-len(data) % align)


def gguf(model: Model) -> bytes:
    head = [b"GGUF", struct.pack("<IQQ", 3, len(model.matrices), len(model.settings))]
    head += [text(key) + encoded(value) for key, value in model.settings.items()]
    data = []
    at = 0
    align = model.settings["general.alignment"]
    assert isinstance(align, int)
    for m in model.matrices:
        head.append(text(m.name) + struct.pack(f"<I{len(m.shape)}Q", len(m.shape), *m.shape))
        start = at if m.start is None else m.start
        head.append(struct.pack("<IQ", m.format if m.claimed is None else m.claimed, start))
        values = numbers(m.name, m.shape, m.format, m.mean, m.spread)
        if m.first is not None:
            values = struct.pack("<f", m.first) + values[4:]
        data.append(padded(values, align))
        at += len(data[-1])
    return padded(b"".join(head), align) + b"".join(data)


KINDS = ("lfm2moe", "minicpm5_moe", "qwen3moe", "qwen3", "llama")


def tiny(
    kind: str, width: int = WIDTH, align: int = ALIGN, experts: int = 32, layers: int = 0
) -> Model:
    """A small model of one of the KINDS, with all the parts of a real one."""
    lfm, minicpm, llama = (kind == name for name in ("lfm2moe", "minicpm5_moe", "llama"))
    has_experts = kind.endswith("moe")
    used, head = (4, 64) if lfm else (16 if minicpm else 8, 64 if llama else 128)
    layers = 4 if lfm else layers or 3
    heads = width // head if lfm or llama else HEADS
    heads_kv = [0, heads // 2, 0, 1] if lfm else [1] * layers  # 0: a short convolution
    settings: dict[str, Value] = {
        "block_count": layers,
        "context_length": 8192,
        "embedding_length": width,
        "feed_forward_length": HIDDEN,
        "attention.head_count": heads,
        "attention.head_count_kv": heads_kv if lfm else heads_kv[0],
        "attention.layer_norm_rms_epsilon": 1e-5 if lfm else 1e-6,
        "rope.freq_base": 5e6,
    }
    if has_experts:
        settings |= {
            "expert_feed_forward_length": HIDDEN,
            "expert_count": experts,
            "expert_used_count": used,
        }
    if lfm or minicpm:
        settings |= {
            "expert_gating_func": 2,
            "leading_dense_block_count": 1,
            "vocab_size": WORDS,
        }
    if lfm:
        settings["shortconv.l_cache"] = 3
    else:
        settings |= {"attention.key_length": head, "attention.value_length": head}
    if minicpm or llama:
        settings["rope.dimension_count"] = head
    if minicpm:
        settings |= {
            "expert_shared_count": 1,
            "expert_weights_norm": True,
            "expert_weights_scale": 3.66,
        }
    if kind == "qwen3moe":
        settings["expert_shared_feed_forward_length"] = 0
    pairs = [a + b for a in string.ascii_letters for b in string.ascii_letters]
    words = [*MARKS, *(chr(code) for code in range(33, 127)), *pairs]
    table: dict[str, Value] = {
        "model": "gpt2",
        "pre": "lfm2" if lfm else "minicpm5" if minicpm else "llama-bpe" if llama else "qwen2",
        "tokens": [*words[: WORDS - 1], "12"],
        "token_type": [3] * len(MARKS) + [1] * (WORDS - len(MARKS)),
        "merges": ["a b", "1 2"],
        "bos_token_id": 0,
        "eos_token_id": 1,
    }

    matrices: list[Matrix] = []

    def norm(name: str, numbers: int = width) -> None:
        matrices.append(Matrix(f"{name}.weight", (numbers,), F32, 1, 0.2))

    def add(name: str, how: int, *shape: int) -> None:
        matrices.append(Matrix(f"{name}.weight", shape, how))

    add("token_embd", Q6_K if lfm else Q4_K, width, WORDS)
    norm("token_embd_norm" if lfm else "output_norm")
    if minicpm or kind == "qwen3moe":  # the others use the matrix of the first step again
        add("output", Q6_K, width, WORDS)
    if llama:
        matrices.append(Matrix("rope_freqs.weight", (head // 2,), F32, 4, 1))
    for number, kv in enumerate(heads_kv):
        layer = f"blk.{number}."
        mixed = Q6_K if number % 2 else Q4_K
        norm(layer + "attn_norm")
        norm(layer + "ffn_norm")
        if kv:
            add(layer + "attn_q", Q4_K, width, heads * head)
            add(layer + "attn_k", Q4_K, width, kv * head)
            add(layer + "attn_v", mixed, width, kv * head)
            add(layer + "attn_output", Q4_K, heads * head, width)
            if minicpm:
                add(layer + "attn_gate", Q4_K, width, heads * head)
            elif not llama:
                norm(layer + "attn_q_norm", head)
                norm(layer + "attn_k_norm", head)
        else:
            matrices.append(Matrix(layer + "shortconv.conv.weight", (3, width), F32, 0, 0.7))
            add(layer + "shortconv.in_proj", Q4_K, width, 3 * width)
            add(layer + "shortconv.out_proj", Q4_K, width, width)
        parts: list[tuple[str, tuple[int, ...]]] = [("", ())]
        if has_experts and (number > 0 or kind == "qwen3moe"):
            router = Matrix(layer + "ffn_gate_inp.weight", (width, experts), F32, 0, 0.06)
            # That of MiniCPM5 is about 200. Even larger ones show better what rounding does.
            bias = Matrix(
                layer + "exp_probs_b.bias", (experts,), F32, 30000 if minicpm else 0, 0.02
            )
            matrices += [router, bias] if lfm or minicpm else [router]
            parts = [("_exps", (experts,))] + ([("_shexp", ())] if minicpm else [])
        for end, copies in parts:
            add(f"{layer}ffn_gate{end}", Q4_K, width, HIDDEN, *copies)
            add(f"{layer}ffn_up{end}", Q4_K, width, HIDDEN, *copies)
            add(f"{layer}ffn_down{end}", mixed, HIDDEN, width, *copies)
    named = {f"{kind}.{name}": value for name, value in settings.items()}
    named |= {f"tokenizer.ggml.{name}": value for name, value in table.items()}
    named |= {"general.architecture": kind, "general.alignment": align}
    return Model(kind, named, tuple(matrices))


@dataclass(frozen=True)
class Way:
    """One way to break a model."""

    name: str
    model: Model
    share: float = 1
    command: str = "write"
    size: float | None = None  # of the file, if its end is missing; below 0: so many bytes less


def sizes(model: Model, name: str) -> Iterator[Way]:
    """One matrix has another size. The numbers in the file fit to it."""
    old = model.find(name)
    width, *rest = old.shape
    block = IN_BLOCK[old.format]
    some = 1 if block == 1 else 8  # rows: the kernels take 8 at once, but that is not the test here
    shapes = {"wider": (width + block, *rest), "narrower": (width - block, *rest)}
    if not rest:
        shapes["turned"] = (1, width)
    else:
        rows, *copies = rest
        shapes["with more rows"] = (width, rows + some, *copies)
        shapes["with fewer rows"] = (width, rows - some, *copies)
        if rows != width:
            shapes["turned"] = (rows, width, *copies)
        if copies:
            shapes["with a copy more"] = (width, rows, copies[0] + 1)
            shapes["with a copy less"] = (width, rows, copies[0] - 1)
            shapes["with rows for copies"] = (width, copies[0], rows)
        else:
            shapes["twice in one"] = (width, rows, 2)
    for how, shape in shapes.items():
        yield Way(f"{name} {how}", model.matrix(name, shape=shape))


def settings(model: Model, values: Mapping[str, list[Value]]) -> Iterator[Way]:
    for name, others in values.items():
        for value in others:
            yield Way(f"{name} = {value}", model.setting(name, value))


def missing(model: Model, *names: str) -> Iterator[Way]:
    for name in names:
        yield Way(f"no {name}", model.without(name))


def renamed(model: Model, *names: str) -> Iterator[Way]:
    for name in names:
        yield Way(f"{name} has another name", model.matrix(name, name=name.replace(".w", "s.w")))


def extra(model: Model, *names: str) -> Iterator[Way]:
    for name in names:
        yield Way(f"{name} is too much", model.plus(Matrix(name, (WIDTH,), F32, 1, 0.2)))


def formats(model: Model, *names: str) -> Iterator[Way]:
    for name in names:
        old = model.find(name).format
        if old == F32:
            yield Way(f"{name} in F16", model.matrix(name, format=F16))
        else:
            other, label = (Q6_K, "Q6_K") if old == Q4_K else (Q4_K, "Q4_K")
            yield Way(f"{name} claims to be in {label}", model.matrix(name, claimed=other))


def files(model: Model, name: str) -> Iterator[Way]:
    size = len(gguf(model))
    yield Way(f"{name} starts at the end of the file", model.matrix(name, start=size))
    yield Way(f"{name} starts far behind the file", model.matrix(name, start=1 << 40))
    yield Way(f"{name} starts just before 2^64", model.matrix(name, start=(1 << 64) - ALIGN))
    yield Way("the last numbers are missing", model, size=-ALIGN)
    yield Way("half of the file is missing", model, size=size // 2)
    yield Way("the file ends in its head", model, size=1000)
    yield Way("the file is empty", model, size=0)


def lfm_ways() -> Iterator[Way]:
    model = tiny("lfm2moe")
    for name in (
        "token_embd.weight",
        "token_embd_norm.weight",
        "blk.1.attn_norm.weight",
        "blk.1.ffn_norm.weight",
        "blk.1.attn_q_norm.weight",
        "blk.1.attn_k_norm.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_output.weight",
        "blk.2.shortconv.conv.weight",
        "blk.2.shortconv.in_proj.weight",
        "blk.2.shortconv.out_proj.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.1.exp_probs_b.bias",
    ):
        yield from sizes(model, name)
    yield from settings(
        model,
        {
            "block_count": [0, -1, 3, 5, 1000000],
            "attention.head_count": [0, -1, 3, 8, 1000000],
            "attention.head_count_kv": [
                [0, 0, 0, 1],
                [0, -1, 0, 1],
                [-1, 2, 0, 1],
                [0, 3, 0, 1],
                [0, 1000, 0, 1],
                [0, 2, 0],
            ],
            "expert_count": [0, -1, 31, 33, 257, 1000000],
            "expert_used_count": [0, -1, 33, 1000000],
            "embedding_length": [0, -1, 255, 512, 1 << 20],
            "feed_forward_length": [0, HIDDEN // 2],
            "expert_feed_forward_length": [0, HIDDEN // 2],
            "shortconv.l_cache": [0, 4],
            "vocab_size": [0, 1000],
            "context_length": [0, -1, 3],
        },
    )
    yield from missing(
        model,
        "token_embd.weight",
        "token_embd_norm.weight",
        "blk.1.attn_norm.weight",
        "blk.1.ffn_norm.weight",
        "blk.1.attn_q_norm.weight",
        "blk.1.attn_k_norm.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_output.weight",
        "blk.2.shortconv.conv.weight",
        "blk.2.shortconv.in_proj.weight",
        "blk.2.shortconv.out_proj.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.1.exp_probs_b.bias",
    )
    yield from renamed(model, "token_embd_norm.weight", "blk.1.ffn_up_exps.weight")
    yield from extra(model, "blk.4.attn_norm.weight", "blk.1.attn_gate.weight", "blk.1.new.weight")
    yield from formats(
        model,
        "token_embd.weight",
        "blk.1.attn_norm.weight",
        "blk.1.attn_q.weight",
        "blk.2.shortconv.conv.weight",
        "blk.2.shortconv.in_proj.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.1.exp_probs_b.bias",
    )
    yield from files(model, "blk.1.attn_q.weight")
    yield Way("no words", model.matrix("token_embd.weight", shape=(WIDTH, 0)))
    empty = model.setting("tokenizer.ggml.tokens", [])
    yield Way("an empty table of words", empty, command="tokens")
    for name in ("blk.1.attn_norm.weight", "token_embd_norm.weight"):  # one that experts see, too
        yield Way(f"{name} has a number that is none", model.matrix(name, mean=math.nan))


def minicpm_ways() -> Iterator[Way]:
    """Only what differs from the other kind."""
    model = tiny("minicpm5_moe")
    for name in (
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_gate.weight",
        "blk.1.ffn_gate_shexp.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.1.ffn_down_shexp.weight",
    ):
        yield from sizes(model, name)
    yield from settings(
        model,
        {
            "block_count": [0, -1, 2, 4, 1000000],
            "attention.head_count": [0, -1, 3, 8, 1000000],
            "attention.head_count_kv": [0, -1, 2, 3, 1000],
            "attention.key_length": [0, -1, 64, 127, 1000000],
            "attention.value_length": [0, 64],
            "rope.dimension_count": [0, 64],
            "rope.freq_base": [0.0, -1.0, math.inf],
            "attention.layer_norm_rms_epsilon": [0.0, -1.0, math.nan],
            "expert_weights_scale": [0.0, -1.0, math.nan],
            "expert_weights_norm": [False],
            "context_length": [0, -1, 3],
        },
    )
    # with 128 numbers each, that many heads are 0 or the right number in 32 bits
    yield from settings(model, {"attention.head_count": [1 << 25, (1 << 25) + HEADS, 1 << 27]})
    yield Way("8192 is not wide enough", tiny("minicpm5_moe", width=8192 + 256))
    longer = model.new_setting("rope.scaling.type", "linear")
    yield Way("a setting that nobody knows", longer.new_setting("rope.scaling.factor", 8.0))
    words, kinds = (model.settings[f"tokenizer.ggml.{name}"] for name in ("tokens", "token_type"))
    assert isinstance(words, list) and isinstance(kinds, list)
    fewer = model.setting("tokenizer.ggml.tokens", words[:-1])
    fewer = fewer.setting("tokenizer.ggml.token_type", kinds[:-1])
    yield Way("a word is missing in the table", fewer, command="ask")
    yield from missing(
        model,
        "output_norm.weight",
        "blk.1.attn_gate.weight",
        "blk.1.ffn_up_shexp.weight",
    )
    yield from renamed(model, "output.weight", "blk.1.attn_gate.weight")
    yield from extra(model, "blk.1.attn_q_norm.weight", "token_embd_norm.weight")
    other = replace(model.find("blk.1.attn_norm.weight"), mean=-1)
    yield Way(f"{other.name} is there twice", model.plus(other))
    yield from formats(
        model,
        "output.weight",
        "output_norm.weight",
        "blk.1.attn_gate.weight",
        "blk.1.ffn_down_shexp.weight",
    )


def qwen3moe_ways() -> Iterator[Way]:
    """Only what differs from the kinds above, here and in the next ones"""
    model = tiny("qwen3moe")
    for name in ("output.weight", "blk.0.ffn_gate_inp.weight", "blk.1.attn_k_norm.weight"):
        yield from sizes(model, name)
    yield from missing(
        model,
        "output_norm.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.2.attn_q_norm.weight",
        "blk.2.attn_k_norm.weight",
    )
    yield from extra(
        model, "blk.1.exp_probs_b.bias", "blk.0.ffn_gate.weight", "blk.0.attn_gate.weight"
    )
    yield from settings(model, {"expert_used_count": [0, 33], "attention.key_length": [0, 64]})
    yield from settings(model, {"expert_shared_feed_forward_length": [HIDDEN]})
    yield Way("another router", model.new_setting("expert_gating_func", 2))
    yield Way("a layer without experts", model.new_setting("leading_dense_block_count", 1))


def qwen3_ways() -> Iterator[Way]:
    model = tiny("qwen3")
    for name in ("token_embd.weight", "blk.0.ffn_gate.weight", "blk.2.ffn_down.weight"):
        yield from sizes(model, name)
    yield from settings(model, {"block_count": [0, 2, 4], "feed_forward_length": [0, HIDDEN // 2]})
    yield from missing(
        model, "output_norm.weight", "blk.0.ffn_up.weight", "blk.2.attn_q_norm.weight"
    )
    yield from extra(model, "blk.1.ffn_gate_exps.weight", "blk.1.attn_q.bias")
    yield Way("experts in a model without", model.new_setting("expert_count", 32))
    yield from files(model, "blk.1.ffn_up.weight")


def llama_ways() -> Iterator[Way]:
    model = tiny("llama")
    for name in ("rope_freqs.weight", "blk.1.attn_v.weight"):
        yield from sizes(model, name)
    yield from settings(model, {"rope.dimension_count": [0, 32], "attention.key_length": [0, 128]})
    yield from extra(model, "blk.1.attn_q_norm.weight", "blk.1.attn_gate.weight")
    for bad in (0, math.nan):
        yield Way(
            f"turns {bad} times slower", model.matrix("rope_freqs.weight", mean=bad, spread=0)
        )
    yield Way("stretched positions", model.new_setting("rope.scaling.factor", 8.0))
    words = model.settings["tokenizer.ggml.tokens"]
    assert isinstance(words, list)
    for mark in ("<|im_start|>", "<|im_end|>"):
        others = ["<|other|>" if word == mark else str(word) for word in words]
        changed = model.setting("tokenizer.ggml.tokens", others)
        yield Way(f"another form of conversation, no {mark}", changed, command="ask")


def share_ways() -> Iterator[Way]:
    """While the SSD brings a part of the experts."""
    model = tiny("minicpm5_moe")
    up, down = "blk.1.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight"
    ways = [*sizes(model, up), *missing(model, up, down), *formats(model, up, down)]
    ways += settings(model, {"expert_count": [0, -1, 31, 33], "expert_used_count": [0, 33]})
    ways += files(model, down)
    for way in ways:
        yield replace(way, name=f"{way.name}, on the SSD", share=SHARE)


@dataclass(frozen=True)
class Answer:
    code: int | None  # None: it did not end in time
    out: str
    error: str


def ask(command: list[str | Path]) -> Answer:
    """Runs the engine. The time that it waits for another program's model does not count."""
    while True:
        try:
            done = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,  # else chat would wait for a question
                capture_output=True,
                text=True,
                timeout=SECONDS,
            )
            return Answer(done.returncode, done.stdout, done.stderr)
        except subprocess.TimeoutExpired as late:
            if b"waiting until another program" not in (late.stderr or b""):
                return Answer(None, "", "")
            with LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)  # until the others have finished


def run(way: Way, folder: Path) -> Answer:
    data = gguf(way.model)
    if way.size is not None:
        data = data[: int(way.size)]
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".gguf") as file:
        file.write(data)
        file.flush()
        path = Path(file.name)
        if way.command == "tokens":
            answer = ask([ENGINE, "tokens", path, folder / "text"])
        elif way.command == "ask":
            answer = ask([ENGINE, "ask", path, "ab(c", str(WRITTEN)])
        else:
            share = ["--share", str(way.share)] if way.share < 1 else []
            answer = ask([ENGINE, *share, "write", path, folder / "tokens", str(WRITTEN)])
        return replace(answer, error=answer.error.replace(str(path), "MODEL"))


def fault(answer: Answer) -> str:
    """What is wrong with an answer to a broken model; empty if the engine has refused it."""
    if answer.code is None:
        return f"did not end within {SECONDS} s"
    if answer.code < 0:
        return f"crashed with {signal.Signals(-answer.code).name}"
    if answer.code == 0:
        return "was not refused"
    notes = ("loaded in ", "waiting until ", "only ")
    said = [line for line in answer.error.splitlines() if not line.startswith(notes)]
    reason = " ".join(said).removeprefix("MODEL: ")
    if "the GPU failed" in reason:
        return "was not refused before the GPU failed"
    if "error" not in reason.lower() and len(reason.split()) < 2:
        return f"was refused without a reason, only: {reason!r}"
    return ""


def runs(kind: str, folder: Path) -> bool:
    """Whether the engine takes a good model. If not, it means nothing that it refuses others."""
    model = tiny(kind)
    whole, part = (run(Way("", model, share), folder) for share in (1, SHARE))
    text = run(Way("", model, command="tokens"), folder)
    for answer in (whole, part, text):
        if answer.code != 0:
            print(f"{kind}: the good model fails, {answer.code}: {answer.error.strip()}")
            return False
    if not (answers(kind, folder, 1) and answers(kind, folder, SHARE)):
        return False
    written, again = (json.loads(answer.out)["tokens"] for answer in (whole, part))
    if len(written) != WRITTEN or not all(0 <= t < WORDS for t in written) or written != again:
        print(f"{kind}: the good model writes {written}, and with the SSD {again}")
        return False
    words = table_of(model)
    pieces = ["ab", "c", *(["1", "2"] if kind.startswith("qwen") else ["12"])]
    if text.out.split()[-len(pieces) :] != [str(words.index(piece)) for piece in pieces]:
        print(f"{kind}: the good model finds the tokens {text.out.strip()!r} in abc12, WRONG")
        return False
    return True


def table_of(model: Model) -> list[str]:
    words = model.settings["tokenizer.ggml.tokens"]
    assert isinstance(words, list)
    return [str(word) for word in words]


def answers(kind: str, folder: Path, share: float) -> bool:
    """Whether it answers a question with the text of the tokens that it writes for the same ones.
    Every token but the first ends an answer in turn, so that some answers end early."""
    model = tiny(kind)
    words = model.settings["tokenizer.ggml.tokens"]
    assert isinstance(words, list)
    path = folder / f"{kind}.gguf"
    path.write_bytes(gguf(model))
    (folder / "question").write_text("<|im_start|>user\nab(c<|im_end|>\n<|im_start|>assistant\n")
    asked = ask([ENGINE, "tokens", path, folder / "question"])
    (folder / "asked").write_text(asked.out)
    how: list[str | Path] = [ENGINE, "--share", str(share)]
    written = ask([*how, "write", path, folder / "asked", str(ANSWER)])
    if asked.code != 0 or written.code != 0:
        print(f"{kind}: cannot write after a question: {asked.error}{written.error}")
        return False
    tokens = json.loads(written.out)["tokens"]
    for end in (0, *(tokens.index(t) for t in dict.fromkeys(tokens[1:]) if t >= len(MARKS))):
        stops = model.setting("tokenizer.ggml.eos_token_id", tokens[end]) if end else model
        path.write_bytes(gguf(stops))
        until = tokens[: end or ANSWER]
        said = ask([*how, "ask", path, "ab(c", str(ANSWER)])
        if said.code != 0 or said.out != "".join(str(words[t]) for t in until) + "\n":
            print(f"{kind}: writes {until}, but answers {said.out!r} {said.error}")
            return False
    for template, known in (("{{ ns.last_user_index }}", True), ("{{ messages }}", False)):
        settings = {**model.settings, "tokenizer.chat_template": template}
        path.write_bytes(gguf(replace(model, settings=settings)))
        said = ask([*how, "ask", path, "ab(c", str(ANSWER)])
        known = known or kind == "minicpm5_moe"  # its tokenizer tells which one it is
        if said.code != 0 or ("chat template" in said.error) == known:
            print(f"{kind}: with the template {template} it says {said.error}")
            return False
    return True


def wrong_commands(folder: Path) -> Iterator[tuple[str, str]]:
    """What the engine says to a wrong command, unless it is the right thing."""
    path = folder / "good.gguf"
    path.write_bytes(gguf(tiny("lfm2moe")))
    tokens = folder / "tokens"
    commands: list[tuple[list[str | Path], str]] = [
        (["--share", share, "write", path, tokens, "5"], "--share needs a number")
        for share in ("0", "-0.5", "1.5", "nan", "inf", "abc", "0.5x", "")
    ]
    commands += [
        (["write", path, tokens, count], "is not a number of tokens")
        for count in ("0", "-1", "abc", "3x", "", "2147483647", "99999999999999999999")
    ]
    commands.append((["ask", path, "Why", "is", "the", "sky", "blue?"], "in quotes"))
    for option, value, reason in (
        ("--temperature", "-1", "from 0 to 100"),
        ("--temperature", "hot", "from 0 to 100"),
        ("--min-p", "1.1", "from 0 to 1"),
        ("--seed", "-1", "a whole number"),
        ("--seed", "1.5", "a whole number"),
        ("--context", "0", "is not a number of tokens"),
        ("--heat", "1", "no such option"),
    ):
        commands.append(([option, value, "write", path, tokens, "5"], reason))
    ids = {"1 x": "no id", "99999999999": "no id", "1 1.5": "no id", "1024": "no such token"}
    for text, reason in (
        ids | {"-1": "no such token", "": "no texts", " ": "an empty line"}
    ).items():
        file = folder / f"ids {text}"
        file.write_text(text and text + "\n")
        commands.append((["write", path, file, "5"], reason))
    copy = folder / "copy"
    good = ask([ENGINE, "copy", path, copy])
    if good.code != 0 or "is complete" not in good.out:
        yield "copy", f"has code {good.code} and says {(good.out + good.error).strip()!r}"
    commands += [
        (["copy", path, folder / "other", share], "SHARE is a number")
        for share in ("0", "-1", "1.5", "nan", "x", "")
    ]
    commands += [
        (["copy", path, copy], "exists"),
        (["--copy", "", "write", path, tokens, "5"], "--copy needs a file"),
        (["--copy", folder / "none", "write", path, tokens, "5"], "cannot open"),
        (["--copy", path, "write", path, tokens, "5"], "is a model and no copy"),
        (["--share", "0.5", "copy", path, folder / "other"], "comes last"),
        (["--copy", copy, "copy", path, folder / "other"], "not both at once"),
    ]
    for command, reason in commands:
        answer = ask([ENGINE, *command])
        if answer.code != 1 or reason not in answer.error:
            shown = " ".join(str(each) for each in command if each != path)
            yield shown, f"has code {answer.code} and says {answer.error.strip()!r}"
    closed = subprocess.run(
        ["sh", "-c", '"$0" "$@" >&-', ENGINE, "tokens", path, folder / "text"],
        stderr=subprocess.DEVNULL,
    )
    if closed.returncode == 0:
        yield "tokens, with a closed output", "ends as if all were well"


def copies(folder: Path) -> Iterator[tuple[str, str]]:
    """Whether ask, chat and serve get a part of the model from its copy. The answers are the same,
    so only what they say while they load shows that. gate.py looks at the numbers."""
    path, second = folder / "twice.gguf", folder / "second"
    path.write_bytes(gguf(tiny("lfm2moe")))
    second.mkdir()
    made = ask([ENGINE, "copy", path, second])
    copy = second / "twice.gguf.copy"
    if made.code != 0 or "is complete" not in made.out or not copy.exists():
        yield "copy into a folder", f"has code {made.code} and says {(made.out + made.error)!r}"
        return
    if "lies on the same SSD" not in made.error:
        yield "a copy next to the model", f"is right for {made.error!r}"
    alone = ask([ENGINE, "ask", path, "ab(c", str(ANSWER)])
    commands: list[list[str | Path]] = [["ask", path, "ab(c", str(ANSWER)], ["chat", path]]
    commands.append(["serve", path])
    for command in commands:
        if command[0] == "serve":  # which does not end by itself
            how: list[str | Path] = [ENGINE, "--copy", copy, "--port", "0", *command]
            with subprocess.Popen(how, stderr=subprocess.PIPE, text=True) as serves:
                assert serves.stderr is not None
                said = ""
                while line := serves.stderr.readline():
                    said += line
                    if line.startswith("ready at"):
                        break
                serves.terminate()
            both = Answer(0 if "ready at" in said else 1, "", said)
        else:
            both = ask([ENGINE, "--copy", copy, *command])
        brought = re.search(r"(\d+)% of what was loaded came from the copy", both.error)
        if both.code != 0 or not brought or not 10 <= int(brought[1]) <= 90:
            yield f"{command[0]} with a copy", f"has code {both.code} and says {both.error!r}"
        if command[0] == "ask" and (alone.code != 0 or both.out != alone.out):
            yield "ask with a copy", f"answers {both.out!r}, and not {alone.out!r}"
    copy.write_bytes(copy.read_bytes()[:-1])
    refuses = ask([ENGINE, "--copy", copy, "chat", path])
    if refuses.code != 1 or "is damaged" not in refuses.error:
        yield "chat with a damaged copy", f"has code {refuses.code} and says {refuses.error!r}"


def stopped_copies(folder: Path) -> Iterator[tuple[str, str]]:
    """A signal stops rowhide copy while it writes, and nothing stays there. nohup turns one of the
    signals off, so that it goes on. After kill -9, a file stays, and the next one says so."""
    path, copy = folder / "large.gguf", folder / "large.copy"
    path.write_bytes(gguf(tiny("qwen3moe", experts=64, layers=10)))

    def send(number: int, ignored: bool = False) -> subprocess.CompletedProcess[str]:
        """Again if the copy was complete before the signal came"""
        for _ in range(20):
            copy.unlink(missing_ok=True)
            script = ("trap '' HUP; " if ignored else "") + 'exec "$0" "$@"'
            with subprocess.Popen(
                ["sh", "-c", script, ENGINE, "copy", path, copy],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as p:
                while p.poll() is None and not (copy.exists() and copy.stat().st_size > 0):
                    pass
                p.send_signal(number)
                early = p.poll() is None
                out, error = p.communicate()
            if early and (ignored or number == signal.SIGKILL or "is complete" not in out):
                return subprocess.CompletedProcess(script, p.returncode, out, error)
        raise RuntimeError("the copy is always complete before the signal comes")

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        done = send(number)
        if done.returncode != 1 or "There is no copy" not in done.stderr or copy.exists():
            yield f"copy, with {number.name}", f"has code {done.returncode}, says {done.stderr!r}"
    done = send(signal.SIGHUP, ignored=True)
    if done.returncode != 0 or "is complete" not in done.stdout or not copy.exists():
        yield "copy with nohup", f"has code {done.returncode} and says {done.stderr!r}"
    send(signal.SIGKILL)
    again = ask([ENGINE, "copy", path, copy])
    if again.code != 1 or "delete it first" not in again.error:
        yield "copy after kill -9", f"has code {again.code} and says {again.error!r}"


def half_tidy(folder: Path) -> Iterator[tuple[str, str]]:
    """After `rowhide tidy` was stopped, a part of the file may be missing: nothing else may use it
    before the next one is done. tests/test_pieces.cpp shows that it brings the part back."""
    path, copy = folder / "half.gguf", folder / "half.gguf.tidy"
    path.write_bytes(gguf(tiny("lfm2moe")))
    copy.touch()
    write: list[str | Path] = [ENGINE, "write", path, folder / "tokens", "5"]
    steps: list[tuple[list[str | Path], int, str]] = [
        (write, 1, "rowhide tidy is not done with this file"),
        ([ENGINE, "tidy", folder / "none.gguf"], 1, "cannot open"),
        ([ENGINE, "tidy", path], 0, " pieces, before "),
        (write, 0, "tokens"),
    ]
    for command, code, wanted in steps:
        answer = ask(command)
        if answer.code != code or wanted not in answer.out + answer.error:
            yield (
                f"{command[1]} after a tidy that was stopped",
                f"has code {answer.code} and says {answer.error.strip()!r}",
            )
    if copy.exists():
        yield "tidy", "leaves its copy there"


def wrong_shares(folder: Path) -> Iterator[tuple[str, str]]:
    """Which share of the experts stays in the memory if nobody says it. A longer text needs memory,
    too: that was forgotten once, and macOS would have ended the program."""
    model = tiny("minicpm5_moe")
    path = folder / "shares.gguf"
    path.write_bytes(gguf(model))
    sizes = {
        m.name: len(numbers(m.name, m.shape, m.format, m.mean, m.spread)) for m in model.matrices
    }
    experts = sum(size for name, size in sizes.items() if "_exps." in name)
    others = sum(sizes.values()) - experts

    def share(memory: float, context: int) -> float:
        how: list[str | Path] = [ENGINE, "--context", str(context), "share", path, str(int(memory))]
        return float(ask(how).out or "nan")

    # keys and values of 128 numbers with 2 bytes in 3 layers, the turns, and the token itself
    a_token = 3 * 2 * 128 * 2 + 128 * 4 + 4
    for context in (100, 8000):
        needed = 1e9 + others + context * a_token
        for room, least, most in (
            (needed + 1.0 * experts + 9e6, 1, 1),  # 7 MB are for the vectors of the layers
            (needed + 0.5 * experts + 7.4e6, 0.47, 0.53),
            (needed, 0.1, 0.1),
            (1, 0.1, 0.1),
            (0, 1, 1),  # nobody knows how much is free
        ):
            found = share(room, context)
            if not least <= found <= most:
                yield f"{room:.0f} bytes and {context} tokens", f"keep {found} of the experts"


def lost_ends(folder: Path) -> Iterator[tuple[str, str]]:
    """The file becomes shorter after the engine has looked at its head: while it waits for its turn
    to load the matrices, or while it reads many tokens at once or writes one after the other, and
    needs experts from the SSD."""
    data = gguf(tiny("minicpm5_moe"))
    path, texts, ends = (folder / name for name in ("shorter.gguf", "texts", "ends"))
    texts.write_text((" ".join(str(i % WORDS) for i in range(2000)) + "\n") * 50)
    ends.write_text("1999\n" * 50)
    share = ["--share", str(SHARE)]
    write: list[str | Path] = ["--single", *share, "write", path, folder / "tokens", "5000"]
    read: list[str | Path] = [
        *share,
        "scores",
        path,
        texts,
        folder / "scores",
        folder / "trace",
        ends,
    ]
    for sign, reason, name, how in (
        ("waiting until", "cannot read MODEL", "writes", write),
        ("loaded in", "cannot read an expert", "writes", write),
        ("loaded in", "cannot read an expert", "reads", read),
    ):
        path.write_bytes(data)
        with LOCK.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with subprocess.Popen(
                [ENGINE, *how], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            ) as p:
                assert p.stderr is not None
                if sign == "loaded in":
                    fcntl.flock(lock, fcntl.LOCK_UN)
                while (line := p.stderr.readline()) and not line.startswith(sign):
                    pass
                with path.open("r+b") as file:
                    file.truncate(len(data) // 2)
                fcntl.flock(lock, fcntl.LOCK_UN)
                # Once it has loaded the model, it waits for nobody, and has no excuse.
                watch = threading.Timer(60 if sign == "loaded in" else 900, p.kill)
                watch.start()
                said = p.stderr.read().replace(str(path), "MODEL").strip()
                watch.cancel()
        if p.returncode != 1 or reason not in said:
            yield (
                f'the file loses its end after "{sign}", while the engine {name}',
                f"has code {p.returncode}, says {said!r}",
            )


@contextmanager
def waiting(
    command: list[str | Path], home: Path
) -> Iterator[tuple[subprocess.Popen[str], Callable[[], str]]]:
    """An engine that has looked at the head of its model and waits for its turn. The function gives
    it the turn, and returns what the engine says until its end."""
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ | {"HOME": str(home)},
        ) as p:
            assert p.stderr is not None
            while (line := p.stderr.readline()) and not line.startswith("waiting until"):
                pass

            def turn() -> str:
                fcntl.flock(lock, fcntl.LOCK_UN)
                watch = threading.Timer(900, p.kill)
                watch.start()
                said = p.communicate()[1].strip()
                watch.cancel()
                return said

            yield p, turn


def early_tidy(folder: Path) -> Iterator[tuple[str, str]]:
    """`rowhide tidy` may not begin while the engine waits for its turn: a part of the file could be
    missing when it reads the weights."""
    path = folder / "wanted.gguf"
    path.write_bytes(gguf(tiny("lfm2moe")))
    with waiting([ENGINE, "ask", path, "ab(c", str(ANSWER)], folder) as (p, turn):
        early = ask([ENGINE, "tidy", path])
        said = turn()
    if early.code != 1 or "another program uses" not in early.error:
        yield "tidy while the engine waits", f"has code {early.code} and says {early.error!r}"
    if p.returncode != 0:
        yield "the engine after an early tidy", f"has code {p.returncode} and says {said!r}"


def changed_models(folder: Path) -> Iterator[tuple[str, str]]:
    """Another model of the same size gets the name of the first one while the engine waits for its
    turn. It must not calculate with the settings of one and the weights of the other, nor keep the
    states of one for the other."""
    path, copy = folder / "first.gguf", folder / "first.copy"
    data = gguf(tiny("lfm2moe"))
    other = data[:-1000] + bytes(1000)
    question = "ab(c" * 200  # long enough to be kept
    ways: list[list[str | Path]] = [[], ["--copy", copy]]
    for options, changes in itertools.product(ways, (False, True)):
        home = folder / f"home-{len(options)}-{changes}"
        home.mkdir()
        path.write_bytes(data)
        # so that the copy takes it for the same model without a look at all of it
        os.utime(path, ns=(DATE, DATE))
        copy.unlink(missing_ok=True)
        if (made := ask([ENGINE, "copy", path, copy])).code != 0:
            yield "a copy of the first model", f"has code {made.code} and says {made.error!r}"
        command = [ENGINE, "--keep", "1", *options, "ask", path, question, str(ANSWER)]
        with waiting(command, home) as (p, turn):
            if changes:
                (folder / "next").write_bytes(other)
                (folder / "next").replace(path)
            said = turn()
        kept = [each.name for each in home.rglob("*") if each.is_file()]
        if changes:
            good = p.returncode == 1 and "has changed while it was loaded" in said and not kept
        else:
            good = p.returncode == 0 and len(kept) > 0
        if not good:
            yield (
                f"{'another' if changes else 'no other'} model gets the name, with {options}",
                f"has code {p.returncode}, says {said!r} and keeps {kept}",
            )


def main() -> int:
    some = sys.argv[1] if len(sys.argv) > 1 else ""
    kinds = {
        "lfm2moe": lfm_ways,
        "minicpm5_moe": minicpm_ways,
        "qwen3moe": qwen3moe_ways,
        "qwen3": qwen3_ways,
        "llama": llama_ways,
    }
    ways = [replace(way, name=f"{kind}: {way.name}") for kind in kinds for way in kinds[kind]()]
    ways += [replace(way, name=f"minicpm5_moe: {way.name}") for way in share_ways()]
    assert len({way.name for way in ways}) == len(ways)
    ways = [way for way in ways if some in way.name]
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        (folder / "tokens").write_text("1 2 3\n")
        (folder / "text").write_text("abc12")
        if not all([runs(kind, folder) for kind in kinds]):
            return 1
        with ThreadPoolExecutor(AT_ONCE) as pool:
            faults = list(pool.map(lambda way: fault(run(way, folder)), ways))
        others = [
            each
            for find in (
                wrong_commands,
                copies,
                stopped_copies,
                half_tidy,
                wrong_shares,
                lost_ends,
                changed_models,
                early_tidy,
            )
            if some in find.__name__
            for each in find(folder)
        ]
    assert len(faults) == len(ways)
    bad = [(way.name, what) for way, what in zip(ways, faults) if what] + others
    for name, what in bad:
        print(f"{name}: {what}")
    if bad:
        print(f"broken: {len(bad)} WRONG")
        return 1
    print(f"broken: ok, {len(ways)} broken models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
