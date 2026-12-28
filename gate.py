"""Does the engine still calculate what the model says? No change goes in that does not pass this.

The engine reads texts one token at a time. A slow program (tests/reference.cpp) does the same in
double precision, with the experts that the engine chose, and compares. The engine passes if
  - the scores of all words differ by at most ERROR (sum of squared differences over the squares),
  - no expert that it left out is better than one that it chose by more than CHOICE,
  - it writes, several tokens ahead of the CPU, the same tokens that it finds best one by one, and
  - it finds the same numbers again, bit for bit, when it runs twice.
With --mutants, it breaks the kernels in many small ways instead, and each of them has to fail.

    python engine/gate.py [--mutants] [MODEL.gguf ...]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build" / "engine"
ENGINE, REFERENCE = BUILD / "engine", BUILD / "reference"
KNOWN = BUILD / "known"  # what the reference found, for the choices of experts that it was given
MODELS = [
    HERE.parent / "build" / "models" / name / f"{name}-Q4_K_M.gguf"
    for name in ("LFM2.5-8B-A1B", "MiniCPM5-15B-A2.5B")
]
TEXTS = sorted((HERE / "tests" / "texts").glob("*.txt"))

# The largest error of the first version was 1.4e-6, and its worst choice 1.4e-5.
ERROR, CHOICE = 1e-5, 1e-4
WRITTEN = 100  # tokens


@dataclass(frozen=True)
class Mutant:
    name: str
    old: str
    new: str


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
    Mutant("a wrong rotation", "-1.0f/D*(2*n)", "-1.0f/D*(2*n + 1)"),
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
]


def tokens_of(model: Path) -> list[str]:
    """One line of ids for each text."""
    lines = [
        subprocess.run(
            [ENGINE, "tokens", model, text], check=True, capture_output=True, text=True
        ).stdout.strip()
        for text in TEXTS
    ]
    if not lines:
        raise RuntimeError("no texts")
    return lines


def run(
    model: Path, texts: list[str], folder: Path, kernels: str | None
) -> tuple[bytes, list[str]]:
    """The scores for all tokens of all texts, and the experts, one item for each text."""
    tokens, scores, experts = (folder / name for name in ("tokens", "scores", "experts"))
    tokens.write_text("\n".join(texts) + "\n")
    environment = dict(os.environ)
    if kernels is not None:
        (folder / "kernels").write_text(kernels)
        environment["ENGINE_KERNELS"] = str(folder / "kernels")
    subprocess.run(
        [ENGINE, "scores", model, tokens, scores, experts],
        check=True,
        capture_output=True,
        env=environment,
    )
    lines = experts.read_text().splitlines()
    counts = [len(text.split()) for text in texts]
    layers = len(lines) // sum(counts)
    each, at = [], 0
    for count in counts:
        each.append("\n".join(lines[at : at + count * layers]) + "\n")
        at += count * layers
    return scores.read_bytes(), each


def errors(ours: bytes, theirs: bytes, count: int) -> list[float]:
    a, b = array("f", ours), array("f", theirs)
    words = len(b) // count
    found = []
    for i in range(count):
        x, y = a[i * words : (i + 1) * words], b[i * words : (i + 1) * words]
        apart = sum((p - q) ** 2 for p, q in zip(x, y, strict=True))
        found.append(apart / sum(q * q for q in y))
    return found


def judge(model: Path, text: str, ours: bytes, experts: str, folder: Path) -> dict[str, Any]:
    """The verdict of the reference, from its memory if it has seen these choices before."""
    key = hashlib.sha256(
        json.dumps([model.name, model.stat().st_size, text, experts]).encode()
        + REFERENCE.read_bytes()
    ).hexdigest()[:24]
    known, verdict = KNOWN / f"{key}.f32", KNOWN / f"{key}.json"
    if verdict.exists():
        found: dict[str, Any] = json.loads(verdict.read_text())
        found["errors"] = errors(ours, known.read_bytes(), len(text.split()))
    else:
        (folder / "text").write_text(text)
        (folder / "ours").write_bytes(ours)
        (folder / "chosen").write_text(experts)
        files = [folder / name for name in ("text", "ours", "chosen", "theirs")]
        out = subprocess.run(
            [REFERENCE, model, *files, str(ERROR), str(CHOICE)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        found = json.loads(out)
        if found["good"]:
            KNOWN.mkdir(parents=True, exist_ok=True)
            known.write_bytes((folder / "theirs").read_bytes())
            verdict.write_text(out)
    found["good"] = max(found["errors"]) <= ERROR and found["worst"] <= CHOICE
    return found


def check(model: Path, texts: list[str], folder: Path, kernels: str | None = None) -> bool:
    scores, experts = run(model, texts, folder, kernels)
    size = len(scores) // sum(len(text.split()) for text in texts)
    at, good = 0, True
    for number, (text, chosen) in enumerate(zip(texts, experts, strict=True)):
        count = len(text.split())
        found = judge(model, text, scores[at : at + count * size], chosen, folder)
        at += count * size
        good = good and found["good"]
        print(
            f"    {TEXTS[number].stem}: {len(found['errors'])} of {count} tokens, error"
            f" {max(found['errors']):.1e}, worst choice {found['worst']:.1e}",
            "ok" if found["good"] else "WRONG",
            flush=True,
        )
        if not good:
            return False
    return good


def check_writing(model: Path, texts: list[str], folder: Path) -> bool:
    """Writes ahead of the CPU, then reads what it wrote one by one, twice."""
    (folder / "tokens").write_text("\n".join(texts) + "\n")
    out = subprocess.run(
        [ENGINE, "write", model, folder / "tokens", str(WRITTEN)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    written = [json.loads(line)["tokens"] for line in out.splitlines()]
    longer = [
        f"{text} {' '.join(map(str, more))}" for text, more in zip(texts, written, strict=True)
    ]
    first, chosen = run(model, longer, folder, None)
    again, chosen_again = run(model, longer, folder, None)
    twice = first == again and chosen == chosen_again
    scores = array("f", first)
    words = len(scores) // sum(len(text.split()) for text in longer)
    same = at = 0
    for text, more in zip(texts, written, strict=True):
        at += len(text.split())
        for i, token in enumerate(more):
            row = scores[(at + i - 1) * words : (at + i) * words]
            same += row[token] == max(row)
        at += len(more)
    total = WRITTEN * len(texts)
    print(f"    writes the best token {same} of {total} times;", end="")
    print(" the same numbers twice" if twice else " OTHER NUMBERS the second time", flush=True)
    return same == total and twice


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--mutants", action="store_true")
    parser.add_argument("models", nargs="*", type=Path, default=MODELS)
    options = parser.parse_args()
    source = "".join((HERE / name).read_text() for name in ("shared.h", "kernels.metal"))
    good = True
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        caught: dict[str, bool] = {}
        for model in options.models:
            texts = tokens_of(model)
            if not options.mutants:
                print(f"== {model.name}")
                good = check(model, texts, folder) and check_writing(model, texts, folder) and good
                continue
            for mutant in MUTANTS:
                if source.count(mutant.old) == 0:
                    raise RuntimeError(f"nothing to break for: {mutant.name}")
                print(f"== {model.name}, {mutant.name}")
                broken = source.replace(mutant.old, mutant.new)
                found = not check(model, texts, folder, broken)
                caught[mutant.name] = caught.get(mutant.name, False) or found
        if options.mutants:
            missed = [name for name, found in caught.items() if not found]
            print(f"{len(caught) - len(missed)} of {len(caught)} mutants caught; missed:", missed)
            good = not missed
    print("PASSED" if good else "FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
