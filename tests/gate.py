"""Does the engine still calculate what the model says? No change goes in that does not pass this.

    python3 tests/gate.py [--all | --mutants [--file FILE]] [MODEL.gguf ...]

Without models, it takes those in the folder models/. The engine reads texts one token at a time,
and then again with many at once. For some of the tokens (with --all, for each), a slow program in
double precision checks the result, see tests/reference.cpp. Then the engine goes on writing. It
passes if
  - the errors of the scores and of what it keeps for later tokens are below LIMITS,
  - it never leaves an expert out that is better than a chosen one by more than the limit,
  - it writes, several tokens ahead of the CPU, the same tokens that it finds best one by one, and
    ends with the same numbers, bit for bit,
  - it does not matter, bit for bit, how a text is divided when the engine reads many at once, and
  - it finds the same numbers, bit for bit, when the texts come in another order, only a part of the
    experts fits into memory, and the SSD has to bring the others.
With --mutants, it breaks the engine in many small ways instead, and each of them has to fail.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src"
REFERENCE = ROOT / "build" / "reference"
KERNELS = ("shared.h", "kernels.metal", "batch.metal")  # one after the other
TEXTS = sorted((ROOT / "tests" / "texts").glob("*.txt"), key=lambda path: path.stat().st_size)

# The largest values of a good engine so far are 3e-11, 0 and 5e-11.
LIMITS = {"error": 5e-10, "choice": 1e-6, "state": 1e-10}
AROUND = (0, 32, 64, 128, 256, 512, 1024, 2048)  # positions where a kernel may go wrong
WRITTEN = 50  # tokens
SHARE = 0.25  # of the experts in memory
PARTS = (1024, 100, 7)  # tokens at once


@dataclass(frozen=True)
class Mutant:
    name: str
    old: str
    new: str
    file: str = "kernels.metal"
    writes: bool = False  # it only shows when the engine writes ahead or needs the SSD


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
    Mutant("no fence", "[encoder waitForFence:in.fence];", "", "gpu.mm", True),
    Mutant("no barriers", "if (step.waits) [encoder", "if (false) [encoder", "gpu.mm"),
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
        True,
    ),
    Mutant(
        "the old places of experts",
        "chosen[i].down = unit(2);",
        "chosen[i].down = unit(1);",
        "model.cpp",
        True,
    ),
    Mutant(
        "no waiting for the SSD",
        "if (Reader::wait(slot.pending",
        "if (true || Reader::wait(slot.pending",
        "store.cpp",
        True,
    ),
    Mutant("the wrong expert goes", "= experts[i];", "= experts[0];", "store.cpp", True),
    # these only show when many tokens are read at once
    Mutant("other tokens", "(listed ? list[entry] : entry)", "(entry)", "batch.metal"),
    Mutant("a token twice", "tile.count - 1)", "tile.count - 2)", "batch.metal"),
    Mutant("only half of the rows", "r < height ? tile.gate", "true ? tile.gate", "batch.metal"),
    Mutant(
        "a block left out",
        "simdgroup_load(b[i], px + 64*(4*i + k)",
        "simdgroup_load(b[i], px + 64*(4*i + k%3)",
        "batch.metal",
    ),
    Mutant(
        "later tokens are seen",
        "<= args.at + token0 + t ? x : NEVER",
        "<= last ? x : NEVER",
        "batch.metal",
    ),
    Mutant(
        "32 rows are forgotten",
        "lane == t ? keep[h][t]",
        "lane == t && row0 != 64 ? keep[h][t]",
        "batch.metal",
    ),
    Mutant("a sum of 32 rows", "total[h][t]*keep[h][t] +", "total[h][t] +", "batch.metal"),
    Mutant(
        "the same turn for all",
        "turns[(long)position*(D/2)",
        "turns[(long)args.at*(D/2)",
        "batch.metal",
    ),
    Mutant(
        "one result missing", "i = begins[group.y]; i", "i = begins[group.y] + 1; i", "batch.metal"
    ),
    Mutant("the input before", "in.at(t - 2, j)*w[0]", "in.at(t - 1, j)*w[0]", "batch.metal"),
    Mutant(
        "the wrong inputs stay", "in.at(args[1] - 2, j)", "in.at(args[1] - 1, j)", "batch.metal"
    ),
    Mutant(
        "6 bits in the wrong order",
        "(high >> 2*k & 0x03030303u)",
        "(high >> 2*(3 - k) & 0x03030303u)",
        "batch.metal",
    ),
    Mutant("chunks at the same place", "in.length + first, n,", "in.length, n,", "batch.cpp"),
    Mutant(
        "the first chunk again",
        "static_cast<size_t>(first * in.shape.width)",
        "static_cast<size_t>(0 * in.shape.width)",
        "batch.h",
    ),
    Mutant(
        "a group without its last",
        "count += static_cast<int>(its_items.size());",
        "count += std::max(0, static_cast<int>(its_items.size()) - 1);",
        "batch.cpp",
    ),
    Mutant(
        "the scores of another token",
        "static_cast<size_t>(n - 1) * static_cast<size_t>(s.width)",
        "static_cast<size_t>(n / 2) * static_cast<size_t>(s.width)",
        "batch.cpp",
    ),
    Mutant(
        "experts leave too early",
        "while (!flights.empty() && in.gpu.done(flights.front().number))",
        "while (!flights.empty())",
        "batch.cpp",
    ),
    Mutant(
        "no waiting for a sweep",
        "if (pending.left.load(std::memory_order_acquire) > 0) return false;",
        "",
        "store.cpp",
    ),
]

MANY = 18  # of them, the last ones: see there


@dataclass(frozen=True)
class Version:
    """An engine, and other kernels than its own, if any."""

    program: Path = ROOT / "build" / "rowhide"
    kernels: Path | None = None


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
    if mutant.file in KERNELS:
        kernels = folder / "kernels"
        kernels.write_text(
            "".join(
                changed if name == mutant.file else (SOURCE / name).read_text() for name in KERNELS
            )
        )
        return Version(kernels=kernels)
    copy = folder / "copy"  # with what is already built, so that only the changed file is new
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("models", ".git", "o", "known"))
    (copy / "src" / mutant.file).write_text(changed)
    make(copy, "build/rowhide")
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
        raise EngineError(f"the engine failed: {done.stderr}")
    return done.stdout


def tokens_of(model: Path) -> list[list[int]]:
    texts = [engine(Version(), "tokens", model, text) for text in TEXTS]
    if not texts:
        raise RuntimeError("no texts")
    return [[int(token) for token in text.split()] for text in texts]


def run(
    version: Version,
    model: Path,
    texts: list[list[int]],
    folder: Path,
    wanted: list[list[int]] | None = None,
    share: float = 1,
    single: bool = True,
) -> list[tuple[bytes, bytes]]:
    """For each text, the scores of the engine at the positions wanted (or all), and the trace.

    If it may read many tokens at once, each of the positions wanted ends such a part.
    """
    tokens, places, scores, trace = (folder / name for name in ("tokens", "places", "s", "t"))
    write_lines(tokens, texts)
    write_lines(places, wanted or [list(range(len(text))) for text in texts])
    how = ["--single"] if single else []
    engine(version, *how, "--share", str(share), "scores", model, tokens, scores, trace, places)
    with scores.open("rb") as a, trace.open("rb") as b:
        return list(zip(pieces(a, wanted or texts), pieces(b, texts), strict=True))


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


def check(
    version: Version,
    model: Path,
    texts: list[list[int]],
    folder: Path,
    everything: bool,
    single: bool,
) -> bool:
    """Lets the reference check the engine. Stops at the first token that is wrong."""
    good = True
    for path, text in zip(TEXTS, texts, strict=True):  # a broken engine fails at a short one
        wanted = positions(len(text), everything)
        [ours] = run(version, model, [text], folder, [wanted], single=single)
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
                worst = {name: max(value, row[name]) for name, value in worst.items()}
                good = all(row[name] <= limit for name, limit in LIMITS.items())
                if not good:
                    program.kill()
                    break
        good = good and count == len(wanted) and program.returncode == 0
        print(
            f"    {path.stem}, {'one by one' if single else 'many at once'}:",
            f"{count} of {len(text)} tokens checked,",
            ", ".join(f"{name} {value:.1e}" for name, value in worst.items()),
            "ok" if good else "WRONG",
            flush=True,
        )
        if not good:
            break
    return good


def check_writing(version: Version, model: Path, texts: list[list[int]], folder: Path) -> bool:
    """Writes ahead of the CPU, then reads that one by one, then in another way with less memory."""
    files = [folder / name for name in ("tokens", "scores", "trace")]
    write_lines(files[0], texts)
    out = engine(version, "--single", "write", model, files[0], str(WRITTEN), *files[1:])
    written = [json.loads(line)["tokens"] for line in out.splitlines()]
    longer = [text + more for text, more in zip(texts, written, strict=True)]
    ends = [path.read_bytes() for path in files[1:]]
    first = run(version, model, longer, folder)
    best = 0
    for text, more, (raw, _) in zip(texts, written, first, strict=True):
        scores = array("f", raw)
        words = len(scores) // (len(text) + len(more))
        for i, token in enumerate(more, len(text) - 1):
            row = scores[i * words : (i + 1) * words]
            best += row[token] == max(row)
    total = WRITTEN * len(texts)
    parts = [
        b"".join(
            each[-(len(each) // len(text)) :] for each, text in zip(all_of, longer, strict=True)
        )
        for all_of in zip(*first, strict=True)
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


def check_parts(version: Version, model: Path, texts: list[list[int]], folder: Path) -> bool:
    """Reads the texts in parts of different sizes, also with experts on the SSD. The last token
    always ends one."""
    parts = [
        [sorted({*range(size - 1, len(text), size), len(text) - 1}) for text in texts]
        for size in PARTS
    ]
    ends = [
        [
            (raw[-(len(raw) // len(at)) :], trace)
            for at, (raw, trace) in zip(wanted, all_of, strict=True)
        ]
        for share in (1, SHARE)
        for wanted in parts
        for all_of in [run(version, model, texts, folder, wanted, single=False, share=share)]
    ]
    good = all(each == ends[0] for each in ends)
    print(
        f"    in parts of {', '.join(map(str, PARTS))} tokens, all or {SHARE:.0%} of the", end=" "
    )
    print("experts in memory:", end=" ")
    print("the same bits ok" if good else "OTHER NUMBERS WRONG", flush=True)
    return good


def passes(
    version: Version, model: Path, texts: list[list[int]], folder: Path, only: str, everything: bool
) -> bool:
    short = [text[:60] for text in texts]
    try:
        for single in (True, False):
            if only == "writing" or (single and only == "batch"):
                continue
            if not check(version, model, texts, folder, everything, single):
                return False
        if only != "writing" and not check_parts(version, model, texts, folder):
            return False
        return only in ("reading", "batch") or check_writing(version, model, short, folder)
    except EngineError as error:
        print("   ", str(error).strip(), "WRONG", flush=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--mutants", action="store_true")
    parser.add_argument("--file", help="only the mutants of this file; several with commas")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("models", nargs="*", type=Path)
    options = parser.parse_args()
    models = options.models or sorted(ROOT.glob("models/*/*-Q4_K_M.gguf"))
    if not models:
        parser.error("no models")
    make(ROOT, "build/rowhide", "build/reference")
    good = True
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        caught: dict[str, bool] = {}
        for model in models:
            texts = tokens_of(model)
            if not options.mutants:
                print(f"== {model.name}", flush=True)
                good = passes(Version(), model, texts, folder, "", options.all) and good
                continue
            for mutant in MUTANTS:
                if options.file and mutant.file not in options.file.split(","):
                    continue
                if caught.get(mutant.name):
                    continue  # one model is enough
                print(f"== {model.name}, {mutant.name}", flush=True)
                only = (
                    "writing"
                    if mutant.writes
                    else "batch"
                    if mutant in MUTANTS[-MANY:]
                    else "reading"
                )
                version = broken(mutant, folder)
                caught[mutant.name] = not passes(version, model, texts, folder, only, False)
        if options.mutants:
            missed = [name for name, found in caught.items() if not found]
            print(f"{len(caught) - len(missed)} of {len(caught)} mutants caught; missed:", missed)
            good = not missed
    print("PASSED" if good else "FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
