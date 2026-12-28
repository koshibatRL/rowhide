"""Does the engine still calculate what the model says? No change goes in that does not pass this.

    python3 tests/gate.py [--all | --mutants [--only PART_OF_A_NAME]] [MODEL.gguf ...]

Without models, it makes tiny ones with random weights, which takes seconds. A real model takes
minutes, and shows errors that only large sums have. The engine reads texts one token at a time.
For some of the tokens (with --all, for each), a slow program in double precision checks the
result, see tests/reference.cpp. Then the engine goes on writing. It passes if
  - the errors of the scores and of what it keeps for later tokens are below LIMITS,
  - it never leaves an expert out that is better than a chosen one by more than the limit,
  - it writes, several tokens ahead of the CPU, the same tokens that it finds best one by one, and
    ends with the same numbers, bit for bit, and
  - it finds the same numbers, bit for bit, when the texts come in another order, only a part of the
    experts fits into memory, and the SSD has to bring the others.
With --mutants, it breaks the engine in many small ways instead, and the tests have to notice each
of them: this one, or for some the others next to it. An engine that fails with another reason than
the expected one, or that does not compile, does not count as noticed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from broken import WORDS, gguf, tiny

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src"
REFERENCE = ROOT / "build" / "reference"
TEXTS = sorted((ROOT / "tests" / "texts").glob("*.txt"), key=lambda path: path.stat().st_size)

# The largest values of a good engine so far are 3e-11, 0 and 5e-11.
LIMITS = {"error": 5e-10, "choice": 1e-6, "state": 1e-10}
AROUND = (0, 32, 64, 128, 256, 512, 1024, 2048)  # positions where a kernel may go wrong
TINY_TEXTS = (40, 300, 2100)  # tokens
WRITTEN = 50  # tokens
SHARE = 0.25  # of the experts in memory


@dataclass(frozen=True)
class Mutant:
    name: str
    old: str
    new: str
    file: str = "kernels.metal"
    # The test that has to notice it: "reading" and "writing" are the two parts of this one (the
    # second is needed if it only shows when the engine writes ahead or needs the SSD), and the
    # others are programs with arguments.
    test: str = "reading"
    says: str = ""  # a part of the message, if the engine notices it by itself


# What the engine says if it gets numbers that are none, at the end or when it chooses experts
NONE, TWICE = "the scores are no numbers", "a step names an expert twice"

MUTANTS = [
    Mutant("no eps", "/width + eps)", "/width)"),
    Mutant("ten times eps", "/width + eps)", "/width + 10*eps)"),
    Mutant("no residual", "add ? r[first + i] + sums[i] : sums[i]", "sums[i]"),
    Mutant("0.1% too large", "part[row] += weight*(dot", "part[row] += 1.001f*weight*(dot"),
    Mutant("a norm without its end", "s += 32*i + lane < n4", "s += 32*i + lane < n4 - 1"),
    Mutant("the next expert", "{found[c].x, found", "{found[(c + 1)%args.chosen].x, found"),
    Mutant("all experts alike", "weight[c]*scale}", "args.scale/args.chosen}"),
    Mutant("one expert missing", "i < n_chosen*n", "i < (n_chosen - 1)*n"),
    Mutant("no bias", "left[i] + p[i] : NEVER", "p[i] : NEVER"),
    Mutant("SiLU without its gate", "/(1 + exp(-sums[0][i]))", ""),
    Mutant("a wrong rotation", "turns[args.at*(D/2) + n]", "turns[args.at*(D/2) + (n ^ 1)]"),
    Mutant("the key is not kept", "[lane] = new_k;", "[lane] = 0;"),
    Mutant("the value is not kept", "[lane] = new_v;", "[lane] = 0;"),
    Mutant("only 64 rows of the cache", "while (j0 < rows)", "while (j0 < min(rows, 64))"),
    Mutant("only 128 rows of the cache", "while (j0 < rows)", "while (j0 < min(rows, 128))"),
    Mutant("an old key", "j0 + r == args.at ? new_k : kk[r]", "kk[r]"),
    Mutant("the next token is seen", "s[r] = j0 + r <= args.at ? s[r] : float2(NEVER);", ""),
    Mutant("halves for the query", "qq[i] = tq[32*i + lane]", "qq[i] = F(H(tq[32*i + lane]))"),
    Mutant("the state stays", "state[j] = float2(s[1], now);", ""),
    Mutant("the state is mixed up", "s[0]*t[0] + s[1]*t[1]", "s[1]*t[0] + s[0]*t[1]"),
    Mutant("a gate that is always open", "if (gated) t *= 1/(1 + exp(-gate));", ""),
    Mutant("no fence", "[encoder waitForFence:in.fence];", "", "gpu.mm", "writing"),
    Mutant("no barriers", "if (step.waits) [encoder", "if (false) [encoder", "gpu.mm", says=NONE),
    Mutant(
        "the angles drift",
        "static_cast<double>(at) * step",
        "static_cast<double>(at) * step * 1.0000003",
        "model.cpp",
    ),
    Mutant("the position is late", "numbers.at = length;", "numbers.at = length / 2;", "model.cpp"),
    Mutant(
        "a text keeps the old state",
        "if (!each.per_token) std::memset",
        "if (false) std::memset",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "the old places of experts",
        "chosen[i].down = unit(2);",
        "chosen[i].down = unit(1);",
        "model.cpp",
        "writing",
        TWICE,
    ),
    Mutant(
        "no waiting for the SSD",
        "while (!weights.store->ready(layer)) gpu.keep_awake();\n    "
        'if (!weights.store->wait(layer, 0)) throw std::runtime_error("cannot read an expert");',
        "",
        "model.cpp",
        "writing",
        "a step has to wait for the one before",
    ),
    Mutant(
        "the SSD is not awaited in the store",
        "if (Reader::wait(slot.pending",
        "if (true || Reader::wait(slot.pending",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the wrong expert goes", "= experts[i];", "= experts[0];", "store.cpp", "build/test_store"
    ),
    Mutant("a higher floor for the router", "max(sum, 6.103515625e-5f)", "max(sum, 1e-2f)"),
    Mutant("only 1200 rows of the cache", "while (j0 < rows)", "while (j0 < min(rows, 1200))"),
    Mutant(
        "every file has the usual gaps",
        '? static_cast<uint64_t>(integer("general.alignment")) : 32',
        "? uint64_t{32} : 32",
        "gguf.cpp",
        says="does not begin where the one before it ends",
    ),
    Mutant(
        "too many threads",
        "static_cast<int>(step.threads) > step.kernel.most_threads",
        "false",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "numbers that are none",
        "std::isfinite(x)",
        "std::isfinite(x) || true",
        "model.cpp",
        "broken that is none",
    ),
    Mutant(
        "an expert that cannot be read",
        "if (!weights.store->wait(layer, 0)) throw",
        "if (!weights.store->wait(layer, 0) && false) throw",
        "model.cpp",
        "broken lost_ends",
    ),
    Mutant(
        "a matrix that cannot be read",
        "if (!Reader::wait(pending, 0)) throw",
        "if (!Reader::wait(pending, 0) && false) throw",
        "model.cpp",
        "broken lost_ends",
    ),
    Mutant("any share", "!(share > 0 && share <= 1)", "false", "main.cpp", "broken wrong_commands"),
    Mutant(
        "any width",
        "s.width > kWidest",
        "s.width > 99 * kWidest",
        "model.cpp",
        "broken wide enough",
    ),
    Mutant("any setting", "known.count(each) == 0", "false", "model.cpp", "broken nobody knows"),
]


@dataclass(frozen=True)
class Version:
    """An engine, and other kernels than its own, if any."""

    program: Path = ROOT / "build" / "rowhide"
    kernels: Path | None = None


def together(*lists: Sequence[Any]) -> Iterator[Any]:
    """zip() that notices if something is missing; its own way to do so needs Python 3.10"""
    if len({len(each) for each in lists}) != 1:
        raise ValueError("lists of different lengths")
    return zip(*lists)


def make(folder: Path, *targets: str) -> None:
    """Brings programs up to date with their sources."""
    jobs = f"-j{os.cpu_count() or 1}"
    done = subprocess.run(
        ["make", "-s", jobs, *targets], cwd=folder, capture_output=True, text=True
    )
    if done.returncode != 0:
        raise RuntimeError(f"make failed: {done.stderr}")


def broken(mutant: Mutant, folder: Path) -> Version:
    source = (SOURCE / mutant.file).read_text()
    if source.count(mutant.old) == 0:
        raise RuntimeError(f"nothing to break for: {mutant.name}")
    changed = source.replace(mutant.old, mutant.new)
    if mutant.file == "kernels.metal" and mutant.test in ("reading", "writing"):
        kernels = folder / "kernels"
        kernels.write_text((SOURCE / "shared.h").read_text() + changed)
        return Version(kernels=kernels)
    copy = folder / "copy"  # with what is already built, so that only the changed file is new
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("models", ".git", "o", "known"))
    (copy / "src" / mutant.file).write_text(changed)
    make(copy, *([mutant.test] if mutant.test.startswith("build/") else ["build/rowhide"]))
    return Version(copy / "build" / "rowhide")


class EngineError(Exception):
    pass


def engine(version: Version, *arguments: str | Path) -> str:
    environment = {name: value for name, value in os.environ.items() if name != "ROWHIDE_KERNELS"}
    if version.kernels:
        environment["ROWHIDE_KERNELS"] = str(version.kernels)
    done = subprocess.run(
        [version.program, *arguments], capture_output=True, text=True, env=environment
    )
    if done.returncode != 0:
        raise EngineError(f"the engine failed with code {done.returncode}: {done.stderr}")
    return done.stdout


@dataclass(frozen=True)
class Case:
    model: Path
    texts: dict[str, list[int]]  # tokens; short ones first, where a broken engine fails, too


def real_case(model: Path) -> Case:
    found = {path.stem: engine(Version(), "tokens", model, path).split() for path in TEXTS}
    if not found:
        raise RuntimeError("no texts")
    return Case(model, {name: list(map(int, text)) for name, text in found.items()})


def tiny_cases(folder: Path) -> list[Case]:
    """Both kinds of models, with random tokens. In the third one, no expert is good for some of the
    tokens. The numbers of the first do not lie in the file as usual."""
    kinds = {
        "lfm2moe": tiny("lfm2moe", align=4096),
        "minicpm5_moe": tiny("minicpm5_moe"),
        "no good expert": tiny("minicpm5_moe"),
    }
    for layer in (1, 2):
        router = f"blk.{layer}.ffn_gate_inp.weight"
        kinds["no good expert"] = kinds["no good expert"].matrix(router, mean=0.7)
    rng = random.Random(0)
    cases = []
    for name, model in kinds.items():
        path = folder / f"{name}.gguf"
        path.write_bytes(gguf(model))
        texts = {
            f"{size} tokens": [rng.randrange(WORDS) for _ in range(size)] for size in TINY_TEXTS
        }
        cases.append(Case(path, texts))
    return cases


def run(
    version: Version,
    model: Path,
    texts: list[list[int]],
    folder: Path,
    wanted: list[list[int]] | None = None,
    share: float = 1,
) -> list[tuple[bytes, bytes]]:
    """For each text, the scores of the engine at the positions wanted (or all), and the trace."""
    tokens, places, scores, trace = (folder / name for name in ("tokens", "places", "s", "t"))
    write_lines(tokens, texts)
    write_lines(places, wanted or [list(range(len(text))) for text in texts])
    engine(version, "--share", str(share), "scores", model, tokens, scores, trace, places)
    with scores.open("rb") as a, trace.open("rb") as b:
        return list(together(pieces(a, wanted or texts), pieces(b, texts)))


def write_lines(path: Path, lines: list[list[int]]) -> None:
    path.write_text("".join(" ".join(map(str, line)) + "\n" for line in lines))


def pieces(file: BinaryIO, lines: list[list[int]]) -> list[bytes]:
    """The parts of a file that belong to each line, if every item has the same size."""
    size = Path(file.name).stat().st_size // sum(map(len, lines))
    return [file.read(size * len(line)) for line in lines]


def positions(length: int, everything: bool) -> list[int]:
    if everything:
        return list(range(length))
    near = {at + step for at in AROUND for step in (-1, 0, 1)} | {2, length - 1}
    return sorted(at for at in near if 0 <= at < length)


def check(version: Version, case: Case, folder: Path, everything: bool) -> bool:
    """Lets the reference check the engine. Stops at the first token that is wrong."""
    good = True
    model = case.model
    for name, text in case.texts.items():
        wanted = positions(len(text), everything)
        [ours] = run(version, model, [text], folder, [wanted])
        files = [folder / name for name in ("text", "ours", "did")]
        files[0].write_text(" ".join(map(str, text)))
        files[1].write_bytes(ours[0])
        files[2].write_bytes(ours[1])
        worst = dict.fromkeys(LIMITS, 0.0)
        count = 0
        with subprocess.Popen(
            [REFERENCE, model, *files, *map(str, wanted)], stdout=subprocess.PIPE, text=True
        ) as program:
            assert program.stdout is not None
            for line in program.stdout:
                row = json.loads(line)
                count += 1
                worst = {what: max(value, row[what]) for what, value in worst.items()}
                good = all(row[what] <= limit for what, limit in LIMITS.items())
                if not good:
                    program.kill()
                    break
        good = good and count == len(wanted) and program.returncode == 0
        print(
            f"    {name}: {count} of {len(text)} tokens checked,",
            ", ".join(f"{what} {value:.1e}" for what, value in worst.items()),
            "ok" if good else "WRONG",
            flush=True,
        )
        if not good:
            break
    return good


def check_writing(version: Version, case: Case, folder: Path) -> bool:
    """Writes ahead of the CPU, then reads that one by one, then in another way with less memory."""
    model, texts = case.model, [text[:60] for text in case.texts.values()]
    files = [folder / name for name in ("tokens", "scores", "trace")]
    write_lines(files[0], texts)
    out = engine(version, "write", model, files[0], str(WRITTEN), *files[1:])
    written = [json.loads(line)["tokens"] for line in out.splitlines()]
    longer = [text + more for text, more in together(texts, written)]
    ends = [path.read_bytes() for path in files[1:]]
    first = run(version, model, longer, folder)
    best = 0
    for text, more, (raw, _) in together(texts, written, first):
        scores = array("f", raw)
        words = len(scores) // (len(text) + len(more))
        for i, token in enumerate(more, len(text) - 1):
            row = scores[i * words : (i + 1) * words]
            best += row[token] == max(row)
    total = WRITTEN * len(texts)
    parts = [
        b"".join(each[-(len(each) // len(text)) :] for each, text in together(all_of, longer))
        for all_of in together(*first)
    ]
    good = best == total and parts == ends
    print(f"    writes the best token {best} of {total} times,", end=" ")
    print("ends with the same bits" if parts == ends else "ENDS WITH OTHER NUMBERS", end=" ")
    print("ok" if good else "WRONG", flush=True)
    if not good:
        return False
    good = run(version, model, longer[::-1], folder, share=SHARE)[::-1] == first
    print(f"    {SHARE:.0%} of the experts in memory, texts in another order:", end=" ")
    print("the same bits ok" if good else "OTHER NUMBERS WRONG", flush=True)
    return good


def passes(case: Case, folder: Path, everything: bool) -> bool:
    print(f"== {case.model.name}", flush=True)
    try:
        good = check(Version(), case, folder, everything) and check_writing(Version(), case, folder)
    except EngineError as error:
        print("   ", str(error).strip(), "WRONG", flush=True)
        return False
    return good


def is_noticed(mutant: Mutant, cases: list[Case], folder: Path) -> bool:
    version = broken(mutant, folder)
    if mutant.test not in ("reading", "writing"):
        copy = version.program.parent.parent
        test, _, rest = mutant.test.partition(" ")
        command = ["python3", f"tests/{test}.py", rest] if rest else [test]
        done = subprocess.run(command, cwd=copy, capture_output=True, text=True)
        said = (done.stdout + done.stderr).strip()
        print("   ", said.splitlines()[0] if said else "says nothing", flush=True)
        return done.returncode != 0 and ("Assertion failed" in said or "WRONG" in said)
    for case in cases:
        print(f"    in {case.model.name}", flush=True)
        try:
            if mutant.test == "reading":
                good = check(version, case, folder, False)
            else:
                good = check_writing(version, case, folder)
        except EngineError as error:
            print("   ", str(error).strip()[:300], flush=True)
            return bool(mutant.says) and mutant.says in str(error)  # else, who knows why
        if not good:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--mutants", action="store_true")
    parser.add_argument("--only", default="", help="mutants with this in their name or file")
    parser.add_argument("--all", action="store_true", help="check each token, not only some")
    parser.add_argument("models", nargs="*", type=Path)
    options = parser.parse_args()
    make(ROOT, "build/rowhide", "build/reference")
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        cases = [real_case(model) for model in options.models] or tiny_cases(folder)
        if not options.mutants:
            good = all([passes(case, folder, options.all) for case in cases])
        else:
            missed = []
            mutants = [m for m in MUTANTS if options.only in m.name or options.only in m.file]
            for mutant in mutants:
                print(f"== {mutant.name}", flush=True)
                if not is_noticed(mutant, cases, folder):
                    print("    NOT NOTICED", flush=True)
                    missed.append(mutant.name)
            print(
                f"{len(mutants) - len(missed)} of {len(mutants)} mutants noticed; missed:", missed
            )
            good = not missed
    print("PASSED" if good else "FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
