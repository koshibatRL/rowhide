"""How fast does Rowhide write, compared with llama.cpp with the same memory for the experts?

    make && python3 bench/speed.py LLAMA_SERVER MODEL.gguf [SHARE ...]

Both write 128 tokens after each of the questions next to this file, always the most likely one, and
do not stop at the end of an answer. They take turns, in a random order, and all of it runs twice.
With a share below 1, only that share of the experts fits into memory, and llama.cpp gets the same
number of bytes for its cache of experts (--moe-cache-mib). Neither of them may use the copies of
the file that macOS keeps in memory, because then the SSD would not matter. LLAMA_SERVER is the
program llama-server of llama.cpp b13728. Leave the computer alone while this runs, and connect its
charger.
"""

from __future__ import annotations

import fcntl
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROWHIDE = HERE.parent / "build" / "rowhide"
QUESTIONS = (HERE / "questions.txt").read_text().splitlines()
LOCK = Path("/tmp/one-model-at-a-time.lock")  # see wait_for_turn() in src/main.cpp
PORT, COUNT, ROUNDS = 8391, 128, 2
QUIET, PATIENCE = 40, 120  # percent of a CPU core for everything else; seconds to wait for that
DRAWS = 10000


def say(*command: str | Path) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def wait_until_quiet() -> float:
    """Percent of a core that other programs need, after waiting for a quiet moment."""
    if "AC Power" not in say("pmset", "-g", "batt"):
        sys.exit("connect the charger")
    end = time.monotonic() + PATIENCE
    while True:
        # the second sample of top covers the second between both
        last = say("top", "-l", "2", "-s", "1", "-n", "12", "-stats", "command,cpu").split(
            "COMMAND"
        )
        rows = [line.rsplit(maxsplit=1) for line in last[-1].splitlines()[1:] if line.strip()]
        busy = sum(float(cpu) for name, cpu in rows if name.strip() not in ("top", "kernel_task"))
        if busy < QUIET or time.monotonic() > end:
            return busy
        time.sleep(5)


def call(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data)
    with urllib.request.urlopen(request, timeout=300) as answer:
        found: dict[str, Any] = json.load(answer)
        return found


@contextmanager
def server(program: str, model: str, cache: int) -> Iterator[None]:
    how = [program, "-m", model, "--port", str(PORT), "-c", "1024", "-np", "1", "-ngl", "99"]
    if cache:
        how += ["-cmoe", "--no-repack", "--no-warmup", "--moe-cache-mib", str(cache)]
    environment = {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "PATH": "/usr/bin:/bin"}
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        silent = subprocess.DEVNULL
        with subprocess.Popen(how, stdout=silent, stderr=silent, env=environment) as running:
            try:
                for _ in range(600):
                    time.sleep(0.2)
                    try:
                        call("/health")
                        break
                    except OSError:
                        if running.poll() is not None:
                            sys.exit(f"{program} does not start")
                yield
            finally:
                running.terminate()


def llama(program: str, model: str, cache: int, texts: list[list[int]]) -> list[dict[str, Any]]:
    rows = []
    with server(program, model, cache):
        for text in texts:
            kept = float(say(ROWHIDE, "drop", model)) if cache else 1
            how = {"prompt": text, "n_predict": COUNT, "temperature": 0, "ignore_eos": True}
            got = call("/completion", how | {"cache_prompt": False, "return_tokens": True})
            assert got["timings"]["predicted_n"] == COUNT
            ms = got["timings"]["predicted_ms"] / COUNT
            rows.append({"ms": ms, "tokens": got["tokens"], "kept": kept})
    return rows


def tokens_of(model: str, question: str) -> list[int]:
    with tempfile.NamedTemporaryFile("w") as file:
        file.write(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
        file.flush()
        return list(map(int, say(ROWHIDE, "tokens", model, file.name).split()))


def rowhide(model: str, share: float, texts: list[list[int]]) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w") as file:
        file.write("".join(" ".join(map(str, text)) + "\n" for text in texts))
        file.flush()
        how = [str(ROWHIDE), "--share", str(share), "write", model, file.name, str(COUNT)]
        done = subprocess.run(
            ["/usr/bin/time", "-l", *how], check=True, capture_output=True, text=True
        )
    memory = re.search(r"(\d+)\s+peak memory footprint", done.stderr)
    experts = re.search(r"(\d+) of them for a part of the experts", done.stderr)
    assert memory and experts
    size = {"memory": int(memory[1]), "experts": int(experts[1])}
    rows = [json.loads(line) for line in done.stdout.splitlines()]
    return [size | {"ms": row["write_ms"], "tokens": row["tokens"]} for row in rows]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def report(share: float, rows: list[dict[str, Any]]) -> None:
    """The mean time over the questions, and the interval for the ratio if they were others."""
    of = {
        name: [
            mean([r["ms"] for r in rows if r["program"] == name and r["question"] == question])
            for question in range(len(QUESTIONS))
        ]
        for name in ("llama.cpp", "rowhide")
    }
    rng = random.Random(0)
    drawn = []
    for _ in range(DRAWS):
        some = rng.choices(range(len(QUESTIONS)), k=len(QUESTIONS))
        drawn.append(
            mean([of["llama.cpp"][q] for q in some]) / mean([of["rowhide"][q] for q in some])
        )
    drawn.sort()
    low, high = drawn[round(0.025 * DRAWS)], drawn[round(0.975 * DRAWS)]
    before, now = mean(of["llama.cpp"]), mean(of["rowhide"])
    memory = max(r["memory"] for r in rows if "memory" in r) / 1e9
    print(
        f"{share:.0%} of the experts in memory, {memory:.1f} GB in all: llama.cpp {before:.1f} ms"
    )
    print(
        f"  a token ({1e3 / before:.0f} per second), Rowhide {now:.1f} ms ({1e3 / now:.0f}), ",
        end="",
    )
    print(f"{before / now:.2f} times as fast ({low:.2f} to {high:.2f})")
    for name in of:
        halves = [
            mean([r["ms"] for r in rows if r["program"] == name and r["round"] == i])
            for i in range(ROUNDS)
        ]
        print(f"  {name}: rounds", ", ".join(f"{ms:.1f}" for ms in halves), "ms")
    first = {(r["program"], r["question"]): r["tokens"] for r in rows}
    same = [
        next((i for i in range(COUNT) if first["llama.cpp", q][i] != first["rowhide", q][i]), COUNT)
        for q in range(len(QUESTIONS))
    ]
    print(
        f"  the first tokens are the same, on average {mean(list(map(float, same))):.0f} of {COUNT}"
    )
    if share < 1:
        kept = max(r["kept"] for r in rows if "kept" in r)
        print(
            f"  macOS kept at most {kept:.1%} of the file in memory before an answer of llama.cpp"
        )
    busy = max(r["busy"] for r in rows)
    print(f"  other programs needed at most {busy:.0f}% of a core before a run")


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    program, model = sys.argv[1:3]
    shares = list(map(float, sys.argv[3:])) or [1, 0.5, 0.25]
    texts = [tokens_of(model, question) for question in QUESTIONS]
    rng = random.Random(0)
    saved: dict[str, Any] = {"model": Path(model).name, "shares": {}}
    for share in shares:
        rows: list[dict[str, Any]] = []
        cache = rowhide(model, share, texts[:1])[0]["experts"]  # MiB; llama.cpp gets as much
        for turn in range(ROUNDS):
            for name in rng.sample(["llama.cpp", "rowhide"], 2):
                busy = wait_until_quiet()
                if name == "rowhide":
                    found = rowhide(model, share, texts)
                else:
                    found = llama(program, model, cache, texts)
                about = {"program": name, "round": turn, "busy": busy}
                rows += [about | {"question": q} | row for q, row in enumerate(found)]
                saved["shares"][str(share)] = rows
                out = HERE / f"{Path(model).stem}.json"
                out.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
        report(share, rows)


if __name__ == "__main__":
    main()
