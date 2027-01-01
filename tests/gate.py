"""Does the engine still calculate what the model says? No change goes in that does not pass this.

    python3 tests/gate.py [--all | --mutants [--only PART_OF_A_NAME]] [MODEL.gguf ...]

Without models, it makes tiny ones with random weights, which takes seconds. A real model takes
half an hour to two hours, and shows errors that only large sums have. The engine reads texts one
token at a time, and then again with many at once. For some of the tokens (with --all, for each), a
slow program in double precision checks the result, see tests/reference.cpp. Then the engine goes
on writing. It passes if
  - the errors of the scores and of what it keeps for later tokens are below LIMITS, except for a
    few tokens of real models, see SPREAD,
  - it never leaves an expert out that is better than a chosen one by more than the limit,
  - it writes, several tokens ahead of the CPU, the same tokens that it finds best one by one, and
    ends with the same numbers, bit for bit,
  - it does not matter, bit for bit, how a text is divided when the engine reads many at once (in
    parts of two tokens or more, as other kernels read a single one), and
  - it finds the same numbers, bit for bit, when the texts come in another order, only a part of the
    experts fits into memory, and the SSD has to bring the others.
With --mutants, it breaks the engine in many small ways instead, and the tests have to notice each
of them: this one, or for some the others next to it. An engine that fails with another reason than
the expected one, or that does not compile, does not count as noticed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from broken import WORDS, gguf, tiny

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src"
REFERENCE = ROOT / "build" / "reference"
TEXTS = sorted((ROOT / "tests" / "texts").glob("*.txt"), key=lambda path: path.stat().st_size)

# The largest values of a good engine so far are 1.7e-10, 2.5e-8 and 6.5e-11.
LIMITS = {"error": 5e-10, "choice": 1e-6, "state": 1e-10}
# But in real models, a few tokens make every tiny error grow. For these, the limit is SPREAD times
# the error of the reference when something shakes all of its numbers as much as the engine does,
# and at most MOST.
# docs/log.md tells where the number comes from. Only one token of a text may be like that, and one
# more for every 20 that are checked.
SPREAD = 11
MOST = 1e-5
TALKS = 100  # conversations
AROUND = (0, 32, 42, 64, 84, 128, 256, 512, 1024, 2048)  # positions where a kernel may go wrong
KERNELS = ("shared.h", "kernels.metal", "batch.metal")  # one after the other
PARTS = (1024, 513, 100, 7)  # tokens at once, at most 40 times and then the rest
TINY_TEXTS = (3, 17, 40, 300, 2100)  # tokens; the engine makes room for as many
LONG_TEXT = 4096 + 512 + 1  # more than it reads at once, and a single one is left in the end
WRITTEN = 50  # tokens
SHARE = 0.25  # of the experts in memory
GUESSING = (0.15, 0.08)  # the same, where wrong guesses often take the place of what is needed
ROOM = 0.55  # of the memory of this computer, for a model
CPU = 0.4  # of the experts that the CPU calculates, for texts of any length
BLOCK = 256  # tokens, see src/shared.h


@dataclass(frozen=True)
class Mutant:
    name: str
    old: str
    new: str
    file: str = "kernels.metal"
    # The test that has to notice it: "reading", "many" (at once), "guesses", "writing" (if it only
    # shows when the engine writes ahead or needs the SSD) and "again" (it goes back, or draws a
    # token) are the parts of this one, and the others are programs with arguments.
    test: str = "reading"
    says: tuple[str, ...] = ()  # parts of messages, one of which comes if the engine notices it


CORES = ("cores.cpp", "build/test_cores")
OWN = ("reading", "many", "guesses", "access", "writing", "again", "lent", "copy")  # see Mutant

# What the engine says if it gets numbers that are none: at the end, or when it chooses experts, for
# one token or for many
NONE = (
    "the scores are no numbers",
    "a step names an expert twice",
    "the scores of the experts are no numbers",
)

MUTANTS = [
    Mutant("no eps", "/width + eps)", "/width)"),
    Mutant("ten times eps", "/width + eps)", "/width + 10*eps)"),
    Mutant("no residual", "add ? r[first + i] + sums[i] : sums[i]", "sums[i]"),
    Mutant("0.1% too large", "part[row] += weight*(dot", "part[row] += 1.001f*weight*(dot"),
    Mutant("a norm without its end", "s += 32*i + lane < n4", "s += 32*i + lane < n4 - 1"),
    Mutant("the next expert", "{found[c].x, found", "{found[(c + 1)%args.chosen].x, found"),
    Mutant("all experts alike", "weight[c]*scale}", "args.scale/args.chosen}"),
    Mutant("one expert missing", "i < n_chosen*n", "i < (n_chosen - 1)*n"),
    Mutant("no bias", ": left[i] + 1/(1 + exp(-p[i]))", ": 1/(1 + exp(-p[i]))"),
    Mutant(
        "scores that are rounded as roughly as a large bias",
        "numbers[i] -= most;",
        "numbers[i] -= 0 * most;",
        "model.cpp",
        "many",
    ),
    Mutant(
        "scores that are rounded because of one large bias",
        "return std::abs(rest) <= std::abs(each) &&",
        "return",
        "model.cpp",
        "many",
    ),
    Mutant("SiLU without its gate", "/(1 + exp(-sums[0][i]))", ""),
    Mutant("a wrong rotation", "turns[args.at*(D/2) + n]", "turns[args.at*(D/2) + (n ^ 1)]"),
    Mutant("the key is not kept", "[lane] = new_k;", "[lane] = 0;"),
    Mutant("the value is not kept", "[lane] = new_v;", "[lane] = 0;"),
    Mutant("only 64 rows of the cache", "while (j0 < rows)", "while (j0 < min(rows, 64))"),
    Mutant("only 128 rows of the cache", "while (j0 < rows)", "while (j0 < min(rows, 128))"),
    Mutant("an old key", "j0 + r >= args.at ? new_k : kk[r]", "kk[r]"),
    Mutant("the next token is seen", "s[r] = j0 + r <= args.at ? s[r] : float2(NEVER);", ""),
    Mutant("halves for the query", "qq[i] = tq[32*i + lane]", "qq[i] = F(H(tq[32*i + lane]))"),
    Mutant("the state stays", "kept[kept_at(args.at, n) + j] = now;", "", "kernels.metal"),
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
    Mutant(
        "the position is late",
        "&length, sizeof(length));",
        "std::array{length / 2}.data(), sizeof(length));",
        "model.cpp",
    ),
    Mutant(
        "a text keeps the old state",
        "stays(int position) { return (position",
        "stays(int position) { return position >= 0 && (position",
        "shared.h",
        "again",
    ),
    Mutant(
        "the old places of experts",
        "chosen[i].down = unit(i, 2);",
        "chosen[i].down = unit(i, 1);",
        "model.cpp",
        "writing",
        NONE,
    ),
    Mutant(
        "no waiting for the SSD",
        "if (!store.wait(static_cast<int>(which), 0)) throw std::runtime_error("
        '"cannot read an expert");',
        "",
        "model.cpp",
        "writing",
        ("a step has to wait for the one before",),
    ),
    Mutant(
        "what was calculated without an expert stays",
        "if (!bring(m, part)) prepare(m + 1), submit(end(m) + 1, end(m + 1));",
        "bring(m, part), part.clear();",
        "model.cpp",
        "writing",
        NONE,
    ),
    Mutant(
        "the layer is not finished again",
        "submit(end(m) + 1, end(m + 1));",
        "submit(end(m + 1) - 1, end(m + 1));",
        "model.cpp",
        "writing",
        NONE,
    ),
    Mutant(
        "an expert in the place of another",
        "run.places[3].offset += i *",
        "run.places[3].offset += 0 *",
        "model.cpp",
        "writing",
        NONE,
    ),
    Mutant(
        "the GPU does not run ahead",
        "kLayersAhead = 12,",
        "kLayersAhead = 0,",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "guesses for the wrong layer",
        "store.prepare(static_cast<int>(layer), chosen_ones(layer));",
        "store.prepare(static_cast<int>(layer), chosen_ones(which));",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "old rows that are infinite",
        "F(j0 + r >= args.at ? new_v : vv[r])",
        "F(j0 + r == args.at ? new_v : vv[r])",
        test="build/test_gpu",
    ),
    Mutant(
        "a slot that a guess still fills",
        "if (each < 0 || !other.slots[i]->quiet()) continue;",
        "if (each < 0) continue;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "guesses in all slots",
        "if (busy + experts.size() >= group.slots) return;",
        "",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "what the last step needed goes to another layer",
        "named == other.call : named >= other.call;",
        "false : named > other.call;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "guesses go to another layer",
        "named == other.call : named >= other.call;",
        "named == other.call : named == other.call;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "no guess ever goes to another layer",
        "slot = work.free_slot(layer, Work::Needs::last_step);",
        "slot = work.free_slot(layer, Work::Needs::last_step_and_guesses);",
        "store.cpp",
        "build/test_store",
        ("no slot is free",),
    ),
    Mutant(
        "empty slots of another layer stay empty",
        "if (open != other.slots.end()) {",
        "if (&other == &layer && open != other.slots.end()) {",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "guesses do not see those of other layers",
        "for (const int other : group.layers) {",
        "for (const int other : {number}) {",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "waits for the slots of the first layer only",
        "for (const int number : groups[group].layers) {",
        "for (const int number : {groups[group].layers[0]}) {",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a guess that is gone still counts as right",
        "old.slot = nullptr, old.guessed = false, slot->expert = -1;\n    }",
        "old.slot = nullptr, slot->expert = -1;\n    }",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "some layers stay ahead after a sweep that stopped",
        "work.layer(number).step = last;",
        "work.layer(number).step = std::min(last, work.layer(number).step);",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a layer without slots",
        "if (&other != &layer && other.slots.size() == 1) continue;",
        "",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the layer forgets a slot that it gave away",
        "owner->slots.pop_back();",
        "",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a slot that is too small",
        "groups.emplace(slot_bytes(file), groups.size())",
        "groups.emplace(0, groups.size())",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a step in the middle of a sweep",
        "if (!layer.asked.empty() || !work.sweeps.empty()) {",
        "if (!layer.asked.empty()) {",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a copy with another place",
        "  CC_SHA256_Update(&sum, &head, offsetof(Head, sum));\n",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "a copy that is not whole",
        "whole = head_of(part.get(), kept.size, kept.offset, kept.bytes) == kept;",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "the copy of another part",
        "if (!whole || !(kept == missing)) {",
        "if (!whole) {",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "a damaged copy without a word",
        "if ((marked || found < 0) && "
        "(copy.size() == 0 || (is_head(kept) && fits(kept)))) return false;",
        "return false;",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "a copy that nobody can read, without a word",
        "(is_head(kept) && fits(kept))",
        "(!is_head(kept) || fits(kept))",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "an attribute that tells nothing, without a word",
        "if ((marked || found < 0) && (",
        "if ((",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "takes away what is no copy",
        "if (!whole && (!marked || fits(missing))) {",
        "if (!whole && !marked) {",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "nobody looks at the part that it brought back",
        "  if (!fits(missing)) throw spoiled(copy.path);\n",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "loses what another program writes meanwhile",
        "    if (!same(file.now(), last_change)) {\n",
        "    if (at == 0 && !same(file.now(), last_change)) {\n",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "takes a change by another program for its own",
        "      last_change = file.now();\n      file.settle();\n",
        "      file.settle();\n      last_change = file.now();\n",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "hides that another program has changed the file",
        "  if (same(file.now(), last_change)) futimens(",
        "  futimens(",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "an old attribute hides a newer hole",
        "if (!marked || (whole && !(kept == missing) && fits(missing))) missing = kept;",
        "if (!marked) missing = kept;",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "the part that it brought back is not on the SSD",
        "  file.write(part.get(), missing.bytes, missing.offset);\n  file.settle();\n",
        "  file.write(part.get(), missing.bytes, missing.offset);\n",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "a file with another size",
        "  if (missing.size != file.size()) throw changed;\n",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "puts a part into another file",
        "std::memcmp(&old.get()[at], &part.get()[at], bytes) != 0 &&",
        "old.get() == nullptr &&",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "nobody repairs the file",
        "  const bool repaired = repair(file, copy);\n",
        "  const bool repaired = path.empty() && repair(file, copy);\n",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "the file does not tell that a part is missing",
        " || getxattr(path.c_str(), kMissing, nullptr, 0, 0, 0) >= 0",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "the part goes before its copy is there",
        "    copy.write(ours.get(), kPage + bytes, 0);\n",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "the part goes before its copy is on the SSD",
        "    copy.settle();\n",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "the next copy comes before the part is on the SSD",
        "      last_change = file.now();\n      file.settle();\n",
        "      last_change = file.now();\n",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "the copy goes while the part is missing",
        "    copy.needed = true;\n",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "nobody compares what the SSD gives back",
        "      if (std::memcmp(back.get(), part, bytes) != 0) return false;\n",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "a file that another program uses",
        "  if (others_use(path)) throw",
        "  if (others_use(path) && path.empty()) throw",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "two at once",
        "if (flock(id, LOCK_EX | LOCK_NB) != 0) {",
        "if (flock(id, LOCK_SH | LOCK_NB) != 0) {",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "looks for others before they can see it",
        "  Copy copy(name_of_copy(path));\n  if (others_use(path)) throw "
        'std::runtime_error("another program uses " + path);\n',
        '  if (others_use(path)) throw std::runtime_error("another program uses " + '
        "path);\n  Copy copy(name_of_copy(path));\n",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "fills the SSD",
        " && disk.f_bavail * disk.f_bsize > kLeast",
        " && disk.f_bavail * disk.f_bsize > 0 * kLeast",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "writes what is whole",
        "before * kSmall <= bytes || before == 1 || ",
        "",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "goes on without any use",
        "if (done.written >= kFirst && is > was / 2)",
        "if (done.written >= 1000 * kFirst && is > was / 2)",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "does not stop when it should",
        "!progress(static_cast<double>(at) / static_cast<double>(file.size()))) done.over = false;",
        "!progress(static_cast<double>(at) / static_cast<double>(file.size()))) done.over = true;",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "a new time for the same bytes",
        "  if (same(file.now(), last_change)) futimens(",
        "  if (times.empty()) futimens(",
        "pieces.cpp",
        "build/test_pieces",
    ),
    Mutant(
        "places from before the guesses",
        "if (!bring(m, part)) prepare(m + 1), submit(",
        "if (!bring(m, part)) submit(",
        "model.cpp",
        "guesses",
        says=("a step has to wait for the one before",),
    ),
    Mutant(
        "a guess that has begun is dropped",
        "each.pending == &pending && each.given == 0; };",
        "each.pending == &pending; };",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a lost guess",
        "      work.put(layer, experts[i], *expert.slot, true);\n    }",
        "    }",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "all threads read guesses",
        "if (own.patient >= setup.patient) return {};",
        "",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "useless reads of a sweep go on",
        "if (slot.quiet() || !reader.drop(slot.pending)) return;",
        "return;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "filled slots of another expert",
        "work_->put(layer, static_cast<int>(i), *layer.slots[i], false);",
        "work_->put(layer, static_cast<int>(i), *layer.slots[i], false),"
        " std::swap(layer.slots[i]->expert, layer.slots[0]->expert);",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a dropped guess that was begun",
        "if (count == 0 || count != pending.left.load(std::memory_order_relaxed)) return false;",
        "if (count == 0) return false;",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a dropped guess keeps its slot",
        "old.slot = nullptr, old.guessed = false, slot->expert = -1;\n    work.counts",
        "old.guessed = false;\n    work.counts",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a right guess is dropped",
        "if (!old.guessed || old.call == work.call || ",
        "if (!old.guessed || ",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a lost guess in a sweep",
        "expert.slot->lost()",
        "false",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "what a sweep read ahead is lost",
        "expert.spare->lost()",
        "false",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "nobody looks at a lost guess again",
        "sweep.next = std::min(sweep.next, static_cast<int>(e));",
        "",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a sweep reads twice",
        "if (expert.slot != nullptr || expert.spare != nullptr) continue;",
        "if (expert.slot != nullptr) continue;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the SSD is not awaited in the store",
        "if (Reader::wait(slot->pending",
        "if (true || Reader::wait(slot->pending",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the wrong expert goes",
        "slot.expert = expert;",
        "slot.expert = 0;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant("a higher floor for the router", "max(sum, 6.103515625e-5f)", "max(sum, 1e-2f)"),
    Mutant("only 1200 rows of the cache", "while (j0 < rows)", "while (j0 < min(rows, 1200))"),
    Mutant(
        "every file has the usual gaps",
        '? static_cast<uint64_t>(integer("general.alignment")) : 32',
        "? uint64_t{32} : 32",
        "gguf.cpp",
        says=("does not begin where the one before it ends",),
    ),
    Mutant(
        "a model that stays open as a copy of its own",
        "Gguf::Gguf(const std::string &path) : file_(path, O_RDONLY), size_(file_.size()) {",
        'extern "C" void *mmap(void *, size_t, int, int, int, off_t);\n'
        "Gguf::Gguf(const std::string &path) : file_(path, O_RDONLY), size_(file_.size()) {\n"
        "  mmap(nullptr, 1 << 24, 1, 2, file_.id, 0);",  # private, to read
        "gguf.cpp",
        "build/test_gguf",
    ),
    Mutant(
        "long settings begin again and again",
        "head_.size() - had, had);",
        "head_.size() - had, 0);",
        "gguf.cpp",
        "build/test_gguf",
    ),
    Mutant(
        "settings of any size",
        "kMost = 1 << 28",
        "kMost = size_t{1} << 40",
        "gguf.cpp",
        "build/test_gguf",
    ),
    Mutant(
        "too many threads",
        "static_cast<int>(step.threads) > step.kernel.most_threads",
        "false",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "a step with one threadgroup can be taken back, too",
        "loose && step.groups_x * step.groups_y > 1",
        "loose",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "a step with a few threadgroups always runs, too",
        "loose && step.groups_x * step.groups_y > 1",
        "loose && step.groups_x * step.groups_y > 2",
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
        "if (!store.wait(static_cast<int>(which), 0)) throw",
        "if (!store.wait(static_cast<int>(which), 0) && false) throw",
        "model.cpp",
        "broken lost_ends",
    ),
    Mutant(
        "an expert for many tokens that cannot be read",
        "if (slot.lost()) throw",
        "if (slot.lost() && false) throw",
        "store.cpp",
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
    Mutant(
        "any form of conversation",
        "if (encode(mark, false, true).size() == 1) continue;",
        "if (mark) continue;",
        "tokenizer.cpp",
        "broken another form",
    ),
    Mutant("any setting", "known.count(each) == 0", "false", "model.cpp", "broken nobody knows"),
    # these only show when many tokens are read at once
    Mutant("other tokens", "(listed ? list[entry] : entry)", "(entry)", "batch.metal", "many"),
    Mutant("a token twice", "tile.count - 1)", "tile.count - 2)", "batch.metal", "many"),
    Mutant(
        "only half of the rows", "r < height ? tile.gate", "true ? tile.gate", "batch.metal", "many"
    ),
    Mutant(
        "a block left out",
        "simdgroup_load(b[i], px + 64*(4*i + k)",
        "simdgroup_load(b[i], px + 64*(4*i + k%3)",
        "batch.metal",
        "many",
    ),
    Mutant(
        "later tokens are seen",
        "<= args.at + token0 + t ? x : NEVER",
        "<= last ? x : NEVER",
        "batch.metal",
        "many",
    ),
    Mutant(
        "32 rows are forgotten",
        "lane == t ? keep[h][t]",
        "lane == t && row0 != 64 ? keep[h][t]",
        "batch.metal",
        "many",
    ),
    Mutant("a sum of 32 rows", "total[h][t]*keep[h][t] +", "total[h][t] +", "batch.metal", "many"),
    Mutant(
        "the same turn for all",
        "turns[(long)position*(D/2)",
        "turns[(long)args.at*(D/2)",
        "batch.metal",
        "many",
    ),
    Mutant(
        "one result missing",
        "i = begins[group.y]; i",
        "i = begins[group.y] + 1; i",
        "batch.metal",
        "many",
    ),
    Mutant(
        "the input before", "in.at(t - 2, j)*w[0]", "in.at(t - 1, j)*w[0]", "batch.metal", "many"
    ),
    Mutant(
        "the wrong inputs stay",
        "in.at(args[2] + at.y, at.x)",
        "in.at(args[2], at.x)",
        "batch.metal",
        "many",
    ),
    Mutant(
        "6 bits in the wrong order",
        "(high >> 2*k & 0x03030303u)",
        "(high >> 2*(3 - k) & 0x03030303u)",
        "batch.metal",
        "many",
    ),
    Mutant(
        "one token alone",
        "return std::max(2, (1 << 15)",
        "return std::max(1, 0 * (1 << 15)",
        *CORES,
    ),
    Mutant(
        "the fifth expert's scale",
        "(b.scales[j + 8] & 15) | (",
        "(b.scales[j + 8] >> 4) | (",
        *CORES,
    ),
    Mutant("high bits of the neighbor", "int8_t>(-2 * part)", "int8_t>(-2 * (part ^ 1))", *CORES),
    Mutant("SiLU of little precision", "1.6666665459e-1f", "1.66e-1f", *CORES),
    Mutant(
        "the old sum stays",
        "there ? vld1q_f32(to + j) : vdupq_n_f32(0)",
        "vld1q_f32(to + j)",
        *CORES,
    ),
    Mutant(
        "no zeros without experts", "if (!in.seen[t]) std::fill_n", "if (false) std::fill_n", *CORES
    ),
    Mutant(
        "added as they come",
        "job.done = true;",
        "job.done = true; std::stable_partition(jobs.begin(), jobs.end(), "
        "[](const auto &each) { return each->done; });",
        *CORES,
    ),
    Mutant("named for each part", "--parts[name] == 0", "--parts[name] >= 0", *CORES),
    Mutant("named twice", "std::exchange(inside_->finished, {})", "inside_->finished", *CORES),
    Mutant("does not wait for the sum", "return false;\n  }\n", "return true;\n  }\n", *CORES),
    Mutant(
        "an expert of the CPU for the next token",
        "x + size(e.uses[static_cast<size_t>(i)].token, width)",
        "x + size(std::max(0, e.uses[static_cast<size_t>(i)].token - 1), width)",
        "cores.cpp",
        "many",
    ),
    Mutant(
        "the sum of the CPU comes too early",
        "while (!cores->wait(100)) let_go();",
        "cores->wait(1);",
        "batch.cpp",
        "many",
        NONE,
    ),
    Mutant(
        "old names of experts after an error",
        "cores->wait(), cores->finished();",
        "cores->wait();",
        "batch.cpp",
        "server lost_end",
    ),
    Mutant("nobody adds the sum", "  add(r, aside);\n", "", "batch.cpp", "many"),
    Mutant(
        "the number of tokens decides which experts",
        "in.weights.cpu >= 0 ? in.weights.cpu :",
        "",
        "batch.cpp",
        "many",
    ),
    Mutant(
        "an expert leaves before the CPU has finished",
        "      give(e, &locations[3 * e]);\n",
        "      give(e, &locations[3 * e]), store.leave(l, static_cast<int>(e));\n",
        "batch.cpp",
        "many",
        ("the sweep does not need this expert",),
    ),
    Mutant(
        "chunks at the same place", "in.length + first, n,", "in.length, n,", "batch.cpp", "many"
    ),
    Mutant(
        "no room for whole blocks of tokens",
        "static_cast<size_t>(whole(std::min(kMost, context)))",
        "static_cast<size_t>(std::min(kMost, context))",
        "batch.cpp",
        "many",
        says=("no room for its products",),
    ),
    Mutant(
        "the first chunk again",
        "static_cast<size_t>(first * in.shape.width)",
        "static_cast<size_t>(0 * in.shape.width)",
        "batch.h",
        "many",
    ),
    Mutant(
        "a group without its last",
        "count += static_cast<int>(its_items.size());",
        "count += std::max(0, static_cast<int>(its_items.size()) - 1);",
        "batch.cpp",
        "many",
    ),
    Mutant(
        "the scores of another token",
        "static_cast<size_t>(n - 1) * static_cast<size_t>(s.width)",
        "static_cast<size_t>(n / 2) * static_cast<size_t>(s.width)",
        "batch.cpp",
        "many",
    ),
    Mutant(
        "experts leave too early",
        "while (!flights.empty() && in.gpu.done(flights.front().number))",
        "while (!flights.empty())",
        "batch.cpp",
        "many",
        NONE,
    ),
    Mutant(
        "no waiting for a sweep",
        "if (!slot.quiet()) return false;",
        "",
        "store.cpp",
        "many",
        NONE,
    ),
    Mutant(
        "one too far back",
        "needed < in.inputs_from && !stays",
        "needed < in.inputs_from - 1 && !stays",
        "model.cpp",
        "again",
    ),
    Mutant(
        "dropped tokens do not count",
        "inputs_from = std::max(inputs_from, length - KEPT_INPUTS);",
        "inputs_from = length - KEPT_INPUTS;",
        "model.cpp",
        "again",
    ),
    Mutant(
        "dropped tokens do not count for many",
        "in.inputs_from = std::max(in.inputs_from, in.length - KEPT_INPUTS);",
        "in.inputs_from = in.length - KEPT_INPUTS;",
        "batch.cpp",
        "again",
    ),
    Mutant(
        "too few inputs to go back",
        "std::min(n, KEPT_INPUTS)",
        "std::min(n, 2)",
        "batch.cpp",
        "again",
    ),
    Mutant(
        "the same noise for each token",
        "uint4(i/4, args.at, 0, 0)",
        "uint4(i/4, 0, 0, 0)",
        test="again",
    ),
    Mutant(
        "half of the seed",
        "static_cast<uint32_t>(sampling.seed >> 32)",
        "0",
        "model.cpp",
        "again",
    ),
    Mutant(
        "no smallest probability", "below < -args.margin ? NEVER : ", "", test="build/test_sampling"
    ),
    Mutant(
        "the temperature upside down",
        "below/args.temperature",
        "below*args.temperature",
        test="build/test_sampling",
    ),
    Mutant(
        "an error harms the next text",
        "if (inside_->doubtful) std::memset(inside_->work.data + begin, 0, "
        "static_cast<size_t>(rows) * bytes);",
        "(void)begin, (void)rows, (void)bytes;",
        "model.cpp",
        "server broken_token",
    ),
    Mutant(
        "only one input at the end of a block",
        "const int rows = each.inputs ? 2 : BLOCK;",
        "const int rows = each.inputs ? 1 : BLOCK;",
        "model.cpp",
        "again",
    ),
    Mutant(
        "blocks without their inputs",
        "end - 2 < n - last; end += BLOCK",
        "end - 2 < 0; end += BLOCK",
        "batch.cpp",
        "again",
    ),
    Mutant(
        "back to inputs that are gone",
        "needed < in.inputs_from && !stays(needed)",
        "needed < 0 && !stays(needed)",
        "model.cpp",
        "again",
    ),
    Mutant(
        "a block without those before",
        "CC_SHA256_Update(&sum, last.data(), static_cast<CC_LONG>(last.size()));",
        "",
        "shelf.cpp",
        "build/test_shelf",
    ),
    Mutant(
        "damage on the SSD",
        "head->sum == sum &&",
        "head->sum + 1 != sum &&",
        "shelf.cpp",
        "build/test_shelf",
    ),
    Mutant(
        "damaged numbers stay in the memory",
        "for (const std::span<char> piece : pieces) std::memset(piece.data(), 0, piece.size());",
        "",
        "shelf.cpp",
        "build/test_shelf",
    ),
    Mutant(
        "the newest goes first",
        "return a.second.used < b.second.used;",
        "return a.second.used > b.second.used;",
        "shelf.cpp",
        "build/test_shelf",
    ),
    Mutant(
        "a longer text than it was",
        "read_ = from;",
        "read_ = from + BLOCK;",
        "talk.cpp",
        "server shelf",
    ),
    Mutant(
        "a mark with other inputs",
        "each.row(mark.length - back)",
        "each.row(mark.length - 2 * back)",
        "model.cpp",
        "again",
    ),
    Mutant(
        "a mark from another text",
        "marks_.back().length > after)",
        "marks_.back().length > after + 1000)",
        "talk.cpp",
        "server conversation",
    ),
    Mutant(
        "text that is not the same",
        "model_.written(same) == known[static_cast<size_t>(same)]",
        "true",
        "talk.cpp",
        "server conversation",
    ),
    Mutant(
        "a stop that goes out",
        "return take(end);",
        "return take(end + 1);",
        "server.cpp",
        "server stop",
    ),
    Mutant(
        "the beginning of a stop goes out",
        "sure = std::min(sure, waiting_.size() - part);",
        "",
        "server.cpp",
        "server stop",
    ),
    Mutant(
        "for every host",
        'if (name != "localhost" && name != "127.0.0.1")',
        "if (name.empty())",
        "server.cpp",
        "server refusals",
    ),
    Mutant(
        "the seed of the last one",
        "arc4random_buf(&wish.sampling.seed, sizeof(wish.sampling.seed));",
        "",
        "server.cpp",
        "server choice",
    ),
    Mutant(
        "nobody notices who has left",
        "return there && !pieces.stopped();",
        "return !pieces.stopped() || there;",
        "server.cpp",
        "server connections",
    ),
    Mutant(
        "more experts than there are spare slots",
        " || group.size() == store.spares() / 2",
        "",
        "batch.cpp",
        "many",
        ("the engine hangs",),
    ),
    Mutant(
        "a long text loses its end",
        "tokens = tokens.subspan(some);",
        "tokens = tokens.subspan(some - 1);",
        "model.cpp",
        "many",
    ),
    Mutant(
        "the token before a chunk",
        "if (token < 0) return kept",
        "if (token < -1) return kept",
        "batch.metal",
        "many",
        NONE,
    ),
    Mutant("only 1024 numbers", "256*group.x + lane", "0*group.x + lane", "batch.metal", "many"),
    Mutant(
        "no eps for queries",
        "simd_sum(squares)/D + args.eps",
        "simd_sum(squares)/D",
        "batch.metal",
        "many",
    ),
    Mutant(
        "no expert is any good",
        "left[i] = !there ? NEVER",
        "left[i] = true ? NEVER",
        "kernels.metal",
        "many",
        NONE,
    ),
    Mutant(
        "read ahead for nothing",
        "expert.slot != nullptr && expert.slot->good()",
        "expert.slot != nullptr",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a slot that the SSD still fills",
        "if (slot->expert < 0) Reader::wait(slot->pending, 0);",
        "if (slot->expert < -1) Reader::wait(slot->pending, 0);",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "an expert stays that could not be read",
        "slot->expert >= 0) work.release(layer, slot->expert);",
        "slot->expert >= 0) slot->pending.failed = false;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "three tokens too many",
        "std::min(wish.most, room)",
        "std::min(wish.most + 3, room)",
        "server.cpp",
        "server answers",
    ),
    Mutant(
        "it always says stop",
        ': "\\"length\\"";',
        ': "\\"stop\\"";',
        "server.cpp",
        "server answers",
    ),
    Mutant(
        "half a character",
        "take(whole_characters(std::string_view(waiting_).substr(0, sure)))",
        "take(sure)",
        "server.cpp",
        "server ends",
    ),
    Mutant("the end stays behind", "out(pieces.rest());", "", "server.cpp", "server stop"),
    Mutant(
        "only the last stop counts",
        "end = std::min(end, waiting_.find(stop));",
        "end = waiting_.find(stop);",
        "server.cpp",
        "server stop",
    ),
    Mutant(
        "min-p does nothing",
        'wish.sampling.min_p = number_of(*json, "min_p");',
        'number_of(*json, "min_p");',
        "server.cpp",
        "server choice",
    ),
    Mutant(
        "the system is a user",
        "wish.messages.push_back({name, ",
        'wish.messages.push_back({name == "system" ? "user" : name, ',
        "server.cpp",
        "server choice",
    ),
    Mutant(
        "an error without a word",
        'client.send("data: " + message + "\\n\\n");',
        "",
        "server.cpp",
        "server broken_token",
    ),
    Mutant(
        "the seed of the program does nothing",
        "} else if (!serving.seeded) {",
        "} else {",
        "server.cpp",
        "server start",
    ),
    Mutant(
        "wishes that it does not know",
        'if (found == neutral.end()) refuse(name + " is not supported yet");',
        "if (found == neutral.end()) continue;",
        "server.cpp",
        "server refusals",
    ),
    Mutant(
        "the port of another program",
        "serving.port > 0 && taken",
        "serving.port < 0 && taken",
        "server.cpp",
        "server start",
    ),
    Mutant(
        "marks of a text that is gone",
        "drop_marks(block * BLOCK);",
        "",
        "talk.cpp",
        "again",
    ),
    Mutant(
        "inputs that never came from the SSD",
        "in.length = in.inputs_from = length, in.scored = false;",
        "in.length = length, in.scored = false;",
        "model.cpp",
        "again",
    ),
    Mutant(
        "what another model remembers",
        "mark + all_of_program()",
        "all_of_program()",
        "main.cpp",
        "server shelf",
    ),
    Mutant(
        "what other kernels have found",
        "mark + all_of_program()",
        "mark + all_of_program().substr(0, 0)",
        "main.cpp",
        "server shelf",
    ),
    Mutant(
        "a head with another size",
        "head->bytes == bytes && ",
        "",
        "shelf.cpp",
        "build/test_shelf",
    ),
    Mutant(
        "all experts, however little memory is free",
        "there > 0 ? share_that_fits(needs, std::min(there, most)) : 1;",
        "there < 0 ? share_that_fits(needs, std::min(there, most)) : 1;",
        "main.cpp",
        "broken wrong_shares",
    ),
    Mutant(
        "a random number that rounds to 1",
        ", 0x1.fffffep-1f);",
        ", 2.0f);",
        test="build/test_sampling",
    ),
    Mutant(
        "nobody can turn something off",
        "off.contains(name) && value.kind",
        "value.kind",
        "server.cpp",
        "server refusals",
    ),
    Mutant(
        "a wish that a greedy answer ignores",
        '(name == "top_p" || name == "top_k") && best',
        '(name == "top_p" || name == "top_k") && (best || !name.empty())',
        "server.cpp",
        "server refusals",
    ),
    Mutant(
        "a text needs no memory",
        "static_cast<double>(rowhide::memory_for_text(file, context))",
        "0 * static_cast<double>(rowhide::memory_for_text(file, context))",
        "main.cpp",
        "broken wrong_shares",
    ),
    Mutant(
        "neighbors half a head apart",
        "return neighbors ? ushort2(2*n, 2*n + 1) :",
        "return !neighbors ? ushort2(n, n + D/2) :",
    ),
    Mutant("no softmax", "if (args.softmax) {", "if (args.softmax > 1) {"),
    Mutant("the best score of a lane", "top = simd_max(top);", ""),
    Mutant(
        "the experts of a softmax without their order",
        "args.softmax ? p[i] : left[i]",
        "args.softmax ? -p[i] : left[i]",
    ),
    Mutant(
        "no pair turns slower",
        "(slower ? static_cast<double>(slower[i]) : 1)",
        "(slower ? 1 : 1)",
        "model.cpp",
    ),
    Mutant(
        "all pairs turn slower alike",
        "static_cast<double>(slower[i])",
        "static_cast<double>(slower[0])",
        "model.cpp",
    ),
    Mutant(
        "no room for the chunks of a dense layer",
        "tokens / Batch::kChunk + 1);",
        "std::min(tokens, size_t{1}));",
        "batch.cpp",
        "many",
        ("too many groups",),
    ),
    Mutant(
        "a dense layer without its last chunk",
        "for (int from = 0; from < n; from += kChunk) {",
        "for (int from = 0; from < std::max(1, n - kChunk); from += kChunk) {",
        "batch.cpp",
        "many",
    ),
    Mutant(
        "numbers of three digits",
        "tables->split.digits = 1;",
        "tables->split.digits = 3;",
        "tokenizer.cpp",
        "broken qwen3",
    ),
    Mutant(
        "a table with other words",
        "file.texts(table).size() != static_cast<size_t>(s.words)",
        "file.texts(table).empty()",
        "model.cpp",
        "broken qwen3",
    ),
    Mutant(
        "only the first buffer",
        "place < second ? w + (long)place*UNIT",
        "true ? w + (long)place*UNIT",
        test="access",
        says=NONE,
    ),
    Mutant(
        "the second buffer begins later",
        "(long)(place - second)*UNIT",
        "(long)(place - second + 1)*UNIT",
        test="access",
        says=NONE,
    ),
    Mutant(
        "the GPU writes through both buffers",
        "std::min(first - both, written / page * page)",
        "std::min(first - both, written + first)",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "the two buffers do not overlap",
        "std::min(first - both, written / page * page)",
        "std::min(first, written / page * page)",
        "gpu.mm",
        "access",
        NONE,
    ),
    Mutant(
        "a step only knows the first buffer",
        "const bool second = place.offset >= from.second_begins;",
        "const bool second = false;",
        "gpu.mm",
        "access",
        NONE,
    ),
    Mutant(
        "the memory for the work in two buffers, too",
        "if (bytes <= most || longest == 0 || second == 0",
        "if (bytes <= most || second == 0",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "what was lent is only taken back if the part covers it",
        "if (slot.lent && slot.begin < part.end && slot.end > part.begin) all.push_back",
        "if (slot.lent && slot.begin >= part.begin && slot.end <= part.end) all.push_back",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "an expert that loses its slot is forgotten",
        "rank(*other, to.expert) < rank(owner, leaving.expert);",
        "false;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "an expert that loses its slot always gets another",
        "rank(*other, to.expert) < rank(owner, leaving.expert);",
        "true;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "memory goes back while the SSD writes there",
        "for (const Work::Leaving &each : all) Reader::wait(each.slot->pending, 0);",
        "",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "a slot that is lent only in part",
        "if (slot.lent || slot.begin < part.begin || slot.end > part.end) continue;",
        "if (slot.lent || slot.begin < part.begin || slot.begin >= part.end) continue;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "only two matrices move",
        "for (size_t m = 0; m < 3; m++) std::memcpy(memory + there[m]",
        "for (size_t m = 0; m < 2; m++) std::memcpy(memory + there[m]",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the spare slots are lent during a sweep",
        "  work_->check_spares();\n",
        "",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "guesses count on slots that are gone",
        "slot.lent = false, groups[slot.group].slots--;",
        "slot.lent = false;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the end does not wait for lent memory",
        "  for (Work::Slot &slot : work_->more) Reader::wait(slot.pending, 0);\n",
        "",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the first lent slot is overlooked",
        "if (slot.lent && slot.end > part.begin) first",
        "if (slot.lent && slot.begin > part.begin) first",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "old experts in the cache",
        "    std::memset(weights.memory.data + begin, 0, next - begin);\n",
        "",
        "model.cpp",
        "lent",
        NONE,
    ),
    Mutant(
        "old experts after the last token",
        "static_cast<size_t>(whole(n) - n) * row);",
        "0 * row);",
        "batch.cpp",
        "lent",
        NONE,
    ),
    Mutant(
        "a text grows into lent memory",
        "  need(length + 1);\n",
        "",
        "model.cpp",
        "lent",
        NONE,
    ),
    Mutant(
        "many tokens go into lent memory",
        "  in.need(in.length + n);\n",
        "",
        "batch.cpp",
        "lent",
        NONE,
    ),
    Mutant(
        "the room for reading stays lent",
        "    in.lending->take_room();\n",
        "",
        "batch.cpp",
        "lent",
        # Experts get the numbers of a text, or it gets theirs. Then the GPU may also never end.
        (*NONE, "the engine hangs", "the GPU failed"),
    ),
    Mutant(
        "a text from the SSD goes into lent memory",
        "    inside_->need(end);\n",
        "",
        "model.cpp",
        "lent",
        (*NONE, "the model knows a block that it has never read"),
    ),
    Mutant(
        "the cache gets its rows too late",
        "return tokens + 64;",
        "return tokens;",
        "inside.h",
        "lent",
        NONE,
    ),
    Mutant(
        "a layer loses its last expert",
        "bool moves = owner.slots.empty();",
        "bool moves = false;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "what the last step needed keeps its slot for nothing",
        "if (needs != Needs::nothing && (named == call",
        "if ((named == call",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "experts that never came count",
        "guessed--;\n    expert.guessed = false, slot.expert = -1;",
        "guessed--;\n    expert.guessed = false, slot.expert = -1;\n"
        "    counts.missing++, counts.dropped--;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "spare slots are lent while the SSD writes there",
        "Reader::wait(spare.pending, 0);",
        "(void)spare;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the first layer gets all that is lent",
        "group.layers[group.turn++ % group.layers.size()]",
        "group.layers[0]",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "an old error spoils an expert that moves",
        "to->expert = leaving.expert, to->pending.failed.store(false, std::memory_order_relaxed);",
        "to->expert = leaving.expert;",
        "store.cpp",
        "build/test_store",
    ),
    Mutant(
        "the cache gets more than the store gives back",
        "const size_t next = store.first_lent(part(begin, end)) + weights.store_start;",
        "const size_t next = end;",
        "model.cpp",
        "lent",
        NONE,
    ),
    Mutant(
        "two models in the same memory",
        "if (weights.text_context == context && !weights.text_used) {",
        "if (weights.text_context == context) {",
        "model.cpp",
        "lent",
        NONE,
    ),
    Mutant(
        "the cache gets rows whose experts the GPU still uses",
        "gpu.finish();  // it may still use the experts there, also for another model",
        "",
        "model.cpp",
        "lent",
        NONE,
    ),
    Mutant(
        "a new model lends what the last one has lent",
        "explicit Lending(const Weights &w) : weights(w) { weights.text_used = true; }",
        "explicit Lending(const Weights &w) : weights(w) { weights.text_used = true; }\n"
        "  ~Lending() { weights.text_used = false; }",
        "inside.h",
        "lent",
        NONE,
    ),
    Mutant(
        "nothing is taken back",
        "steps - 1)]).store(0, std::memory_order_release);",
        "steps - 1)]).fetch_add(0);",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "the first steps are taken back first",
        "groups[in.row(in.count - back) + 3 * (steps - 1)]",
        "groups[in.row(in.count - (in.loose.size() - 1 - back)) + "
        "3 * (in.loose[back] > 0 ? in.loose[back] - 1 : 0)]",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "all steps can be taken back",
        "loose = loose && steps.size() <= kMostLoose;",
        "loose = steps.size() <= kMostLoose;",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "steps on trial never run",
        "its[0] = step.groups_x,",
        "its[0] = 0,",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "room for fewer steps than on trial",
        "loose = loose && steps.size() <= kMostLoose;",
        "",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "the GPU runs ahead only once for each text",
        "  scouted = 0;\n",
        "",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "the guesses of a layer are those of the next",
        "runs.push_back({last, next++}),",
        "runs.push_back({last, ++next}),",
        "model.cpp",
        "guesses",
        ("the store has no layer",),
    ),
    Mutant(
        "the GPU runs ahead only while the SSD has much to read",
        "store.waiting() < kMostWaiting",
        "store.waiting() >= kMostWaiting",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "a piece waits as a whole until its last part has begun",
        "bytes += job.piece.bytes - job.given;",
        "bytes += job.piece.bytes;",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "urgent pieces count as those that can wait",
        "for (const Work::Job &job : drive.later) bytes",
        "for (const Work::Job &job : drive.urgent) bytes",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "the model lets the GPU write a text through both buffers",
        "text_start > 0 ? text_start : SIZE_MAX);",
        "SIZE_MAX);",
        "model.cpp",
        "access",
    ),
    Mutant(
        "steps on trial go on when the experts are there",
        "  taken_back += gpu.take_back();\n",
        "",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "the GPU runs ahead for the same layers again",
        "next = std::max(which + 2, scouted);",
        "next = which + 2;",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "guesses are read before the GPU has made them",
        "if (!runs.empty() && gpu.done(runs.front().number)) {",
        "if (!runs.empty()) {",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "the next layer is never guessed",
        "if (which + 1 < meetings.size()) runs.push_back({ahead, which + 1});",
        "",
        "model.cpp",
        "writing",
    ),
    Mutant(
        "steps on trial get the sizes of later ones",
        "return number % (kKept + 1) * kMostLoose * 3;",
        "return number % 4 * kMostLoose * 3;",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "a step with one threadgroup moves the numbers of the others",
        "      } else {\n        [encoder dispatchThreadgroups:",
        "      } else {\n        place_of_groups += loose ? 3 : 0;\n"
        "        [encoder dispatchThreadgroups:",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "a step with one column of threadgroups always runs",
        "if (loose && step.groups_x * step.groups_y > 1) {",
        "if (loose && step.groups_x > 1) {",
        "gpu.mm",
        "build/test_gpu",
    ),
    Mutant(
        "both SSDs bring the same half",
        "const Piece rest = {piece.offset + front,",
        "const Piece rest = {piece.offset,",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "the place in the copy is that in the file",
        "good = fetch(drive.file, place, bytes, to, own);",
        "good = fetch(drive.file, offset, bytes, to, own);",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "the copy has more than it has",
        "std::min(piece.offset + front, piece.offset + there) / kBlock * kBlock;",
        "(piece.offset + front) / kBlock * kBlock;",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a block belongs to both SSDs",
        "std::min(piece.offset + front, piece.offset + there) / kBlock * kBlock;",
        "std::min(piece.offset + front, piece.offset + there);",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a lost copy fails",
        "    if (!good) {\n      good = fetch(drives[0].file,",
        "    if (!good && &drive == &drives[0]) {\n      good = fetch(drives[0].file,",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a lost copy is asked again and again",
        "if (lost.load(std::memory_order_relaxed)) return 0;",
        "",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "no SSD helps the other one",
        "if (queue.empty() || static_cast<double>(other.waiting)",
        "if (true || static_cast<double>(other.waiting)",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "an SSD helps at once",
        "static_cast<double>(setup.help) * times) return false;",
        "0 * times) return false;",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "only one half becomes urgent",
        "drive.later, job);\n    work_->wake();",
        "drive.later, job);\n    return work_->wake();",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a faster copy gets less to do",
        "const double part = speeds[1] /",
        "const double part = speeds[0] /",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "the copy lacks the last block of a matrix",
        "runs.push_back({begin, end - begin, 0});",
        "runs.push_back({begin, (end - begin) / kBlock * kBlock, 0});",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "a half without a care for the experts",
        "tensor->shape[2]) : 1, bytes",
        "tensor->shape[2]) * 0 + 1 : 1, bytes",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "writes over a file",
        "O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW",
        "O_RDWR | O_CREAT | O_NOFOLLOW",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "what is not complete stays there",
        "unlink(copy.path.c_str());",
        "{}",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "the copy of a model with other settings",
        "CC_SHA256_Update(&sum, settings.get(), static_cast<CC_LONG>(start));",
        "",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "the copy of a model with other weights",
        "if (!same(model, copy, run, from, part, room.get())) throw wrong",
        "if (!same(model, copy, run, from, part, room.get()) && false) throw wrong",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "looks only at the first weights",
        "uint64_t from = place - run->place;",
        "uint64_t from = 0 * place;",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "looks at too few of the weights",
        "constexpr uint64_t kSamples = 64;",
        "constexpr uint64_t kSamples = 20;",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "does not look at the last weights",
        "  places.push_back(end - 1);\n",
        "",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "a copy that lacks a part because of tidy",
        'if (is_half_tidy(path)) throw wrong("is not whole',
        'if (false) throw wrong("is not whole',
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "a copy that the SSD has changed",
        "if (same(model, copy, run, at, part, room.get())) return go_on(part);",
        "if (same(model, copy, run, at, part, room.get()) || true) return go_on(part);",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "a copy of two versions of a model",
        'throw std::runtime_error("the model has changed meanwhile");',
        "",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "says too early that the copy is complete",
        "  uint64_t bytes = 0, done = 0;\n",
        "  uint64_t bytes = 0, done = 0;\n"
        "  copy.write(reinterpret_cast<const char *>(runs.data()),"
        " runs.size() * sizeof(Copy::Run), sizeof(Head));\n"
        "  copy.write(reinterpret_cast<const char *>(&head), sizeof(Head), 0);\n",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "nobody can read a piece, without a word",
        "    if (!good) job->pending",
        "    if (!good && &drive == &drives[0]) job->pending",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a question without the copy",
        "rowhide::Weights weights(gpu, file, share, size, copy);",
        "rowhide::Weights weights(gpu, file, share, size);",
        "main.cpp",
        "broken copies",
    ),
    Mutant(
        "a copy that has become longer",
        "head.all != copy.size() || head.runs == 0",
        "head.runs == 0",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "a copy that nobody has finished",
        "copy.write(reinterpret_cast<const char *>(&head), sizeof(Head), 0);",
        "",
        "copy.cpp",
        "build/test_copy",
        ("is no complete copy",),
    ),
    Mutant(
        "a copy that nobody uses",
        "std::make_unique<Reader>(file.path(), reading, copy);",
        "std::make_unique<Reader>(file.path(), reading);",
        "model.cpp",
        "copy",
    ),
    Mutant(
        "the copy of a model that has changed since then",
        "if (head.date != date_of(model.about)) {",
        "if (false) {",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "whatever has the name of the copy now",
        "copy->path, copy->file.get());",
        "copy->path, nullptr);",
        "reader.cpp",
        "build/test_copy",
    ),
    Mutant(
        "looks at places that are too far from each other",
        "std::min<uint64_t>((end - runs.front().place) / kSamples + 1, kPart - 4 * kBlock);",
        "(end - runs.front().place) / kSamples + 1;",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "nobody hears that the next piece is one for the copy",
        "    wake();  // nobody may have been free",
        "    // nobody may have been free",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "nobody hears that the first piece is gone",
        "  work_->wake();\n  return true;",
        "  return true;",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "only its own SSD hears that a piece is urgent",
        "work_->wake();  // also the other one",
        "drive.wake.notify_one();  // also the other one",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "closes the model while the copy may still need it",
        "  for (Drive &drive : drives) drive.wake.notify_all();\n",
        "  for (Drive &drive : drives) drive.wake.notify_all();\n"
        "  close(drives[0].file), drives[0].file = -1;\n",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a copy that somebody has stopped stays there",
        "stop_on({SIGINT, SIGTERM, SIGHUP});",
        "stop_on({SIGINT});",
        "main.cpp",
        "broken stopped_copies",
    ),
    Mutant(
        "whatever has the name of the model now",
        "copy != nullptr ? copy->model.get() : nullptr",
        "nullptr",
        "reader.cpp",
        "build/test_copy",
    ),
    Mutant(
        "a much slower SSD gets a little of each piece",
        "kLeastShare = 0.1;",
        "kLeastShare = 0;",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a much slower SSD helps like any other",
        "static_cast<double>(setup.help) * times)",
        "static_cast<double>(setup.help) * (times > 0 ? 1 : 0))",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "the speed of an SSD that has hardly read anything",
        "spent.count() > work_->setup.known",
        "spent.count() > 0",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "says for each piece that the copy is lost",
        "if (!good && !lost.exchange(true)) {",
        "if (!good && (lost.exchange(true) || true)) {",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "a much slower SSD still gets the end of each piece",
        "share >= 1 && there >= piece.bytes",
        "false",
        "reader.cpp",
        "build/test_reader",
    ),
    Mutant(
        "deletes whatever has the name of a copy that stops",
        "ours.st_ino == there.st_ino && ours.st_dev == there.st_dev",
        "ours.st_dev == there.st_dev",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "looks at each expert of a matrix without weights",
        "bytes > 0 && i < count",
        "i < count",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "the settings of one model and the weights of another",
        "if (rowhide::mark_of_file(file.path()) != mark) {",
        "if (false) {",
        "main.cpp",
        "broken changed_models",
    ),
    Mutant(
        "looks too late which model it is",
        "const std::string mark = rowhide::mark_of(file.about());",
        "const std::string mark = rowhide::mark_of_file(file.path());",
        "main.cpp",
        "broken changed_models",
    ),
    Mutant(
        "nobody sees who waits with a model",
        "    uint64_t at = start;",
        """    dup2(open("/dev/null", O_RDONLY), file_.id);
    uint64_t at = start;""",
        "gguf.cpp",
        "broken early_tidy",
    ),
    Mutant(
        "a copy for which there is no room",
        "if (free < head.all + spare) {",
        "if (false) {",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "tells somebody to delete the model",
        'if (std::memcmp(head.kind, "GGUF", 4) == 0) throw',
        "if (false) throw",
        "copy.cpp",
        "build/test_copy",
    ),
    Mutant(
        "stops although nohup is there",
        "if (std::signal(each, SIG_IGN) != SIG_IGN) std::signal",
        "std::signal(each, SIG_IGN), std::signal",
        "main.cpp",
        "broken stopped_copies",
    ),
    Mutant(
        "any share of a copy",
        "if (!(share > 0 && share <= 1)) throw",
        "if (false) throw",
        "copy.cpp",
        "build/test_copy",
    ),
]


@dataclass(frozen=True)
class Version:
    """An engine, and other kernels than its own, if any."""

    program: Path = ROOT / "build" / "rowhide"
    kernels: Path | None = None
    # So many experts may be in each part of the memory that lies idle. Only real models get as many
    # as there is room for, as usual: small ones would not need the SSD any more.
    lent: int | None = 0
    copy: Path | None = None  # of the model, as if on a second SSD
    whole: int | None = 1  # smaller matrices do not get divided. Without it, as usual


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
    if mutant.file in KERNELS and mutant.test in OWN:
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
    make(copy, *([mutant.test] if mutant.test.startswith("build/") else ["build/rowhide"]))
    return Version(copy / "build" / "rowhide")


class EngineError(Exception):
    pass


def own_environment() -> dict[str, str]:
    """Without the settings for tests that somebody may have left there"""
    return {name: value for name, value in os.environ.items() if not name.startswith("ROWHIDE_")}


def engine(version: Version, *arguments: str | Path) -> str:
    environment = own_environment()
    if version.kernels:
        environment["ROWHIDE_KERNELS"] = str(version.kernels)
    if version.lent is not None:
        environment["ROWHIDE_LEND"] = str(version.lent)
    if version.copy and version.whole is not None:
        environment["ROWHIDE_DIVIDED"] = str(version.whole)
    if version.copy:
        arguments = ("--copy", version.copy, *arguments)
    good = version.program == Version().program and not version.kernels
    patience = None if good else 150  # a broken one may never end
    for more_tries in range(9, -1, -1):
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
        try:
            done = subprocess.run(
                [version.program, "--cpu", str(CPU), *arguments],
                capture_output=True,
                text=True,
                env=environment,
                timeout=patience,
            )
            break
        except subprocess.TimeoutExpired as late:
            # If it had to wait for another program, that says nothing, and it gets another try. But
            # not if it was busy for half of the time: it does not rest while it waits for the GPU.
            busy = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - before
            waited = b"waiting until another program" in (late.stderr or b"")
            if not waited or busy > 75:
                raise EngineError("the engine hangs") from None
            if more_tries == 0:
                sys.exit("other programs use the GPU all the time, so this says nothing")
    if done.returncode != 0:
        raise EngineError(f"the engine failed with code {done.returncode}: {done.stderr}")
    return done.stdout


@dataclass(frozen=True)
class Case:
    model: Path
    texts: dict[str, list[int]]  # tokens; short ones first, where a broken engine fails, too
    real: bool = False  # not one of random numbers


def real_case(model: Path) -> Case:
    found = {path.stem: engine(Version(), "tokens", model, path).split() for path in TEXTS}
    if not found:
        raise RuntimeError("no texts")
    return Case(model, {name: list(map(int, text)) for name, text in found.items()}, real=True)


def tiny_cases(folder: Path) -> list[Case]:
    """All kinds of models, with random tokens. The numbers of the first do not lie in the file as
    usual. The second has more experts than the store has spare slots. In the third, no expert is
    good for some of the tokens, and it cannot read many at once. The fourth is wider, its queries
    and keys are so small that the smallest numbers in a formula matter, and one of its layers uses
    the same expert for all tokens, because of a large bias."""
    kinds = {
        "lfm2moe": tiny("lfm2moe", align=4096),
        "minicpm5_moe": tiny("minicpm5_moe", experts=160),
        "no good expert": tiny("minicpm5_moe", experts=24),
        "wide": tiny("lfm2moe", width=1280),
        # with layers for the GPU to run ahead, and with room in memory for the experts it guesses
        "qwen3moe": tiny("qwen3moe", experts=64, layers=10),
        "qwen3": tiny("qwen3"),
        "llama": tiny("llama"),
    }
    for name in ("q", "k"):
        kinds["wide"] = kinds["wide"].matrix(f"blk.1.attn_{name}.weight", spread=0.003)
    kinds["wide"] = kinds["wide"].matrix("blk.2.exp_probs_b.bias", spread=0, first=100000)
    for layer in (1, 2):
        router = f"blk.{layer}.ffn_gate_inp.weight"
        kinds["no good expert"] = kinds["no good expert"].matrix(router, mean=0.7)
    rng = random.Random(0)
    cases = []
    for name, model in kinds.items():
        path = folder / f"{name}.gguf"
        path.write_bytes(gguf(model))
        few = TINY_TEXTS[:-1]
        sizes = {"lfm2moe": (*TINY_TEXTS, LONG_TEXT), "no good expert": few, "wide": few}
        texts = {
            f"{size} tokens": [rng.randrange(WORDS) for _ in range(size)]
            for size in sizes.get(name, TINY_TEXTS)
        }
        cases.append(Case(path, texts))
    return cases


def most(model: Path) -> float:
    """All of the experts, or as many as this computer has room for, together with long texts"""
    room = ROOM * os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    size = model.stat().st_size
    return 1 if size < room else math.floor(80 * room / size) / 100


def run(
    version: Version,
    model: Path,
    texts: list[list[int]],
    folder: Path,
    wanted: list[list[int]] | None = None,
    share: float | None = None,
    single: bool = True,
    cpu: float = CPU,
    context: int = 0,
) -> list[tuple[bytes, bytes]]:
    """For each text, the scores of the engine at the positions wanted (or all), and the trace.
    With as many experts in memory as possible, unless there is a share.

    If it may read many tokens at once, each of the positions wanted ends such a part.
    """
    tokens, places, scores, trace = (folder / name for name in ("tokens", "places", "s", "t"))
    write_lines(tokens, texts)
    write_lines(places, wanted or [list(range(len(text))) for text in texts])
    how = ["--single"] if single else []
    how += ["--share", str(share or most(model)), "--cpu", str(cpu)]
    how += ["--context", str(context)] if context else []
    engine(version, *how, "scores", model, tokens, scores, trace, places)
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


def growth(row: dict[str, float], what: str) -> float:
    """How many times as large an error is as those that the token makes of tiny ones."""
    shaken = row.get(f"shaken_{what}", 0)
    return row[what] / shaken if shaken > 0 else math.inf


def check(
    version: Version, case: Case, folder: Path, everything: bool, single: bool, cpu: float = CPU
) -> bool:
    """Lets the reference check the engine. Stops at the first token that is wrong."""
    good = True
    model = case.model
    for name, text in case.texts.items():
        wanted = positions(len(text), everything)
        [ours] = run(version, model, [text], folder, [wanted], single=single, cpu=cpu)
        files = [folder / name for name in ("text", "ours", "did")]
        files[0].write_text(" ".join(map(str, text)))
        files[1].write_bytes(ours[0])
        files[2].write_bytes(ours[1])
        worst = dict.fromkeys(LIMITS, 0.0)
        count = rough = 0
        most = 0.0
        with subprocess.Popen(
            [REFERENCE, model, *files, *map(str, wanted)], stdout=subprocess.PIPE, text=True
        ) as program:
            assert program.stdout is not None
            for line in program.stdout:
                row = json.loads(line)
                count += 1
                worst = {what: max(value, row[what]) for what, value in worst.items()}
                over = [what for what, limit in LIMITS.items() if not row[what] <= limit]
                most = max([most, *(growth(row, what) for what in over)])
                good = not over or (
                    case.real and most <= SPREAD and all(row[what] <= MOST for what in over)
                )
                rough += bool(over)
                good = good and rough <= 1 + len(wanted) // 20
                if not good:
                    program.kill()
                    break
        good = good and count == len(wanted) and program.returncode == 0
        print(
            f"    {name}, {'one by one' if single else f'many at once, {cpu:.0%} by the CPU'}:",
            f"{count} of {len(text)} checked,",
            ", ".join(f"{what} {value:.1e}" for what, value in worst.items()),
            *(
                [f"({rough} of them where errors grow, up to {most:.1f} times)"]
                if rough and good
                else []
            ),
            "ok" if good else "WRONG",
            flush=True,
        )
        if not good:
            break
    return good


def check_writing(version: Version, case: Case, folder: Path) -> bool:
    """Writes ahead of the CPU, then reads that one by one, then in another way with less memory.
    Writes the same with experts on the SSD."""
    model, texts = case.model, [text[:60] for text in case.texts.values()]
    files = [folder / name for name in ("tokens", "scores", "trace")]
    write_lines(files[0], texts)
    how = ["--single", "--share", str(most(model))]
    out = engine(version, *how, "write", model, files[0], str(WRITTEN), *files[1:])
    written = [json.loads(line)["tokens"] for line in out.splitlines()]
    longer = [text + more for text, more in together(texts, written)]
    ends = [path.read_bytes() for path in files[1:]]
    # Does it write the same if experts have to come from the SSD?
    how = ["--single", "--share", str(SHARE)]
    out = engine(version, *how, "write", model, files[0], str(WRITTEN), *files[1:])
    good = [json.loads(line)["tokens"] for line in out.splitlines()] == written
    good = good and [path.read_bytes() for path in files[1:]] == ends
    print(f"    {SHARE:.0%} of the experts in memory, writes:", end=" ")
    print("the same tokens and bits ok" if good else "OTHER ONES WRONG", flush=True)
    if not good:
        return False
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
    if not good:
        return False
    # Does the GPU run ahead while it waits, and is that of any use? The numbers do not show it.
    less = engine(version, "--share", str(SHARE), "write", model, files[0], str(WRITTEN))
    rows = [json.loads(line) for line in less.splitlines()]
    missing, guessed, right, ahead, back = (
        sum(row[name] for row in rows) for name in ("missing", "guessed", "right", "ahead", "back")
    )
    if model.stem in ("no good expert", "qwen3", "llama"):  # no room for guesses, or no experts
        return True
    good = guessed > missing / 4 and right > guessed / 2
    # The small one of this kind has experts in only two layers, so there is none to run ahead for.
    good = good and (ahead > total / 2 or model.stem == "minicpm5_moe")
    # The one with ten layers has eight of them ahead for each token, most of them only once. And
    # the experts often come before the end of what the GPU does meanwhile.
    good = good and (ahead < 12 * total or case.real) and (back > 0 or ahead < 4 * total)
    print(f"    {missing} experts from the SSD, {guessed} of them guessed, {right} right,", end=" ")
    print(f"{ahead} layers ahead, {back} steps taken back:", end=" ")
    print("ok" if good else "WRONG", flush=True)
    return good


def check_guesses(version: Version, case: Case, folder: Path) -> bool:
    """With less and less memory, wrong guesses push out what a layer still needs. It depends on the
    time that the SSD takes whether that happens while the GPU looks at it, so this tries often."""
    texts = [text[:400] for text in case.texts.values()]
    first = run(version, case.model, texts, folder)
    for share in GUESSING * 3:
        if run(version, case.model, texts, folder, share=share) != first:
            print(f"    {share:.0%} of the experts in memory: OTHER NUMBERS WRONG", flush=True)
            return False
    some = ", ".join(f"{share:.0%}" for share in GUESSING)
    print(f"    {some} of the experts in memory, 3 times each: the same bits ok", flush=True)
    return True


def check_parts(version: Version, case: Case, folder: Path) -> bool:
    """Reads the texts in parts of different sizes, also with experts on the SSD. The last token
    always ends one. And reads each text alone, so that there is no more memory than it needs."""
    model, texts = case.model, list(case.texts.values())
    parts = [
        [
            # A token that is read alone gets another rounding, so none may be left in the end.
            sorted({*range(size - 1, min(len(text) - 2, 40 * size), size), len(text) - 1})
            for text in texts
        ]
        for size in PARTS
    ]
    ends = [
        [(raw[-(len(raw) // len(at)) :], trace) for at, (raw, trace) in together(wanted, all_of)]
        for share in (most(model), SHARE)
        for wanted in parts
        for all_of in [run(version, model, texts, folder, wanted, single=False, share=share)]
    ]
    alone = [run(version, model, [text], folder, [[len(text) - 1]], single=False) for text in texts]
    ends.append([its for [its] in alone])
    good = all(each == ends[0] for each in ends)
    print(
        f"    in parts of {', '.join(map(str, PARTS))} tokens,",
        f"{most(model):.0%} or {SHARE:.0%} of the",
        end=" ",
    )
    print("experts in memory, or alone:", end=" ")
    print("the same bits ok" if good else "OTHER NUMBERS WRONG", flush=True)
    return good


def check_back(version: Version, case: Case, folder: Path) -> bool:
    """Goes back in the texts and reads the ends again."""
    tokens = folder / "tokens"
    good = True
    # one by one takes long, and everything there is comes in the first blocks
    for how, longest in (([], None), (["--single"], 600)):
        write_lines(tokens, [text[:longest] for text in case.texts.values()])
        for share in (most(case.model), SHARE):
            said = engine(version, *how, "--share", str(share), "again", case.model, tokens)
            good = good and said.split() == ["same"] * len(case.texts)
    print("    goes back and reads the end again:", end=" ")
    print("the same bits ok" if good else "OTHER NUMBERS WRONG", flush=True)
    return good


def check_shelf(version: Version, case: Case, folder: Path) -> bool:
    """Puts texts on the SSD and goes on with them in a new process."""
    tokens = folder / "tokens"
    write_lines(tokens, list(case.texts.values()))
    good = True
    for how, left in ([], 2), (["--single"], 1):  # tokens that it has to read at least
        blocks = [(len(text) - left) // BLOCK for text in case.texts.values()]
        with tempfile.TemporaryDirectory(dir=folder) as place:
            first, second = (
                engine(version, *how, "--share", str(share), "shelf", case.model, tokens, place)
                for share in (most(case.model), SHARE)
            )
            size = sum(file.stat().st_size for file in Path(place).iterdir())
        found = [[int(word) for word in line.split()] for line in second.splitlines()]
        new = [[int(word) for word in line.split()] for line in first.splitlines()]
        good &= [line[0] for line in new] == [0] * len(blocks)
        good &= [line[0] for line in found] == blocks
        good &= [line[1:] for line in new] == [line[1:] for line in found]
    print(f"    goes on with {sum(blocks)} blocks from the SSD, {size / 1e6:.0f} MB:", end=" ")
    print("the same bits ok" if good else "OTHER NUMBERS WRONG", flush=True)
    return good


def check_talks(
    version: Version, case: Case, folder: Path, share: float | None = None, count: int = TALKS
) -> bool:
    """Random conversations that go on, go back, start again and use the SSD, against a model that
    reads each of them anew."""
    tokens = folder / "tokens"
    write_lines(tokens, [[1]])
    with tempfile.TemporaryDirectory(dir=folder) as place:
        how = ["--share", str(share or most(case.model))]
        out = engine(version, *how, "talks", case.model, tokens, place, str(count))
    found = json.loads(out)
    good = bool(found["same"] == count and found["kept"] > 0.2)
    print(
        f"    {count} random conversations, {found['kept']:.0%} of the tokens known already:",
        f"{found['same']} with the same bits",
        "ok" if good else "WRONG",
        flush=True,
    )
    return good


def random_bits(c: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, int, int, int]:
    """Philox 4x32 with 10 rounds, see also tests/test_sampling.cpp"""
    low = 0xFFFFFFFF
    for i in range(10):
        a, b = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        k = (key[0] + i * 0x9E3779B9) & low, (key[1] + i * 0xBB67AE85) & low
        c = (b >> 32) ^ c[1] ^ k[0], b & low, (a >> 32) ^ c[3] ^ k[1], a & low
    return c


def check_drawing(version: Version, case: Case, folder: Path) -> bool:
    """Lets the engine draw its tokens, and draws them again here from the same scores."""
    temperature, min_p, seed = 0.8, 0.01, (3 << 32) + 5
    how = ["--temperature", str(temperature), "--min-p", str(min_p), "--seed", str(seed)]
    texts = [text[:60] for text in case.texts.values()]
    tokens = folder / "tokens"
    write_lines(tokens, texts)
    outs = [
        engine(version, *how, "--single", "--share", str(share), "write", case.model, tokens, "50")
        for share in (most(case.model), SHARE)
    ]
    written, other = ([json.loads(line)["tokens"] for line in out.splitlines()] for out in outs)
    longer = [text + more for text, more in together(texts, written)]
    good = count = 0
    for text, more, (raw, _) in together(texts, written, run(version, case.model, longer, folder)):
        scores = array("f", raw)
        words = len(scores) // (len(text) + len(more))
        for i in range(min(len(more), max(1, 100_000 // words))):  # this is slow
            at = len(text) + i
            row = scores[(at - 1) * words : at * words]
            top = max(row)
            drawn = {}
            for word, score in enumerate(row):
                if score - top < math.log(min_p):
                    continue
                bits = random_bits((word // 4, at, 0, 0), (seed & 0xFFFFFFFF, seed >> 32))
                rare = -math.log1p(-(bits[word % 4] + 0.5) / 2**32)
                drawn[word] = (score - top) / temperature - math.log(rare)
            good += drawn.get(more[i], -math.inf) > max(drawn.values()) - 1e-4
            count += 1
    fine = good == count and written == other
    print(f"    draws the right token {good} of {count} times, also with less memory:", end=" ")
    print("ok" if fine else "WRONG", flush=True)
    return fine


def check_access(version: Version, case: Case, folder: Path) -> bool:
    """Puts the weights into two buffers. The second one begins at different places, as a wrong use
    of both shows only at some. Then lets Metal look at each access of the kernels, as the GPU
    itself says nothing about a wrong one. That takes long, so only for small models."""
    texts = [text[:600] for text in case.texts.values() if len(text) > 1]
    tokens, places, *out = (folder / name for name in ("tokens", "places", "s", "t"))
    write_lines(tokens, texts)
    write_lines(places, [[len(text) - 1] for text in texts])
    two = [{"ROWHIDE_BUFFER": part} for part in ("0.57", "0.66", "0.73", "0.78", "0.88", "0.7")]
    watched = {"MTL_SHADER_VALIDATION": "1", "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}
    watched |= {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_ERROR_MODE": "nslog"}
    own = {"ROWHIDE_KERNELS": str(version.kernels)} if version.kernels else {}
    same = clean = True
    some = ["--share", str(SHARE), "--context", "4000"]  # so that memory for the text is lent
    for how in (["--share", "1"], some, [*some, "--single"]):
        ends = []
        for more in ({}, *two, two[-1] | watched):
            command: list[str | Path] = [version.program, *how, "--cpu", str(CPU), "scores"]
            command += [case.model, tokens, *out, places]
            environment = own_environment() | own | more
            try:
                done = subprocess.run(
                    command, capture_output=True, text=True, env=environment, timeout=3600
                )
            except subprocess.TimeoutExpired:
                raise EngineError("the engine hangs") from None
            if done.returncode != 0:
                raise EngineError(done.stderr)
            ends.append([path.read_bytes() for path in out])
        # Metal watches other kernels, which round differently.
        same = same and all(each == ends[0] for each in ends[:-1])
        clean = clean and "GPU Validation Enabled" in done.stderr
        clean = clean and "Invalid" not in done.stderr and "missing" not in done.stderr
    print("    in two buffers:", "the same bits," if same else "OTHER NUMBERS,", end=" ")
    print("no access outside ok" if same and clean else f"clean: {clean} WRONG", flush=True)
    return same and clean


def check_lent(version: Version, case: Case, folder: Path) -> bool:
    """Memory that lies idle holds experts until a text needs it. Reads in parts, and writes until
    the text has reached those in the cache, with up to so many in each part of the memory. Then it
    goes back in the texts, too."""
    model, every = case.model, [token for text in case.texts.values() for token in text]
    every = (4 * every)[:1100]
    texts = [every, every[100:140], every[200:700]]
    # The cache of a layer has room for two experts or more. In the wide model, one begins at row
    # 612 or 876. A part of the first text ends just before, and kernels work on 32 rows at a time.
    # The last text gets there word by word.
    context, size = (8192, 256) if case.real else (2624, 87)
    parts = [[*range(size - 1, len(text) - 1, size), len(text) - 1] for text in texts]
    tokens, *out = (folder / name for name in ("tokens", "scores", "trace"))
    how = ["--share", str(SHARE), "--context", str(context)]
    ends, missing = [], []
    for lent in (0, None) if case.real else (0, 1, 2, 1000):
        its = replace(version, lent=lent)
        read = run(its, model, texts, folder, parts, SHARE, single=False, context=context)
        write_lines(tokens, texts[1:])
        said = engine(its, *how, "write", model, tokens, "400", *out)
        rows = [json.loads(line) for line in said.splitlines()]
        ends.append([read, [row["tokens"] for row in rows], *(path.read_bytes() for path in out)])
        missing.append(sum(row["missing"] for row in rows))
    good = all(each == ends[0] for each in ends)
    # Small models have room for most of the others there, real ones only for a few more.
    less = missing[-1] < missing[0] * (1 if case.real else 0.5) or missing[0] == 0
    print(f"    in idle memory: {', '.join(map(str, missing))} experts from the SSD,", end=" ")
    print("the same bits" if good else "OTHER NUMBERS", end=" ")
    print("ok" if good and less else "WRONG" if less else "but NO USE WRONG", flush=True)
    good = good and less
    if case.real:  # what follows comes anyway
        return good
    some = replace(version, lent=1)
    return good and check_back(some, case, folder) and check_talks(some, case, folder, SHARE, 40)


def check_copy(version: Version, case: Case, folder: Path) -> bool:
    """With a copy of the model, or of a part of each matrix, that brings some of the bytes. Small
    models have small matrices, which would stay whole. The copy of a real one needs a lot of space,
    so there is only the small one."""
    model, texts = case.model, list(case.texts.values())
    tokens, *out = (folder / name for name in ("tokens", "scores", "trace"))
    ends, brought = [], []
    for share in (None, 0.25) if case.real else (None, 1, 0.25):
        copy = folder / "second"
        copy.unlink(missing_ok=True)
        if share:
            engine(version, "copy", model, copy, str(share))
        its = replace(version, copy=copy if share else None, whole=None if case.real else 1)
        read = run(its, model, texts, folder, share=SHARE, single=False)
        write_lines(tokens, texts)
        said = engine(its, "--share", str(SHARE), "write", model, tokens, str(WRITTEN), *out)
        rows = [json.loads(line) for line in said.splitlines()]
        ends.append([read, [row["tokens"] for row in rows], *(path.read_bytes() for path in out)])
        brought.append(sum(row["copy_mb"] for row in rows))
    good = all(each == ends[0] for each in ends)
    with model.open("rb") as file:
        experts = b"_exps." in file.read(1 << 25)  # the settings of a real one have 5 to 9 MB
    used = brought[0] == 0 and (not experts or brought[-1] > 0)
    used = used and (not experts or case.real or brought[2] < 0.9 * brought[1])
    print(
        f"    with a copy: {', '.join(f'{each:.1f}' for each in brought)} MB from there,", end=" "
    )
    print("the same bits" if good else "OTHER NUMBERS", end=" ")
    print("ok" if good and used else "WRONG" if used else "but NO USE WRONG", flush=True)
    return good and used


def passes(case: Case, folder: Path, everything: bool) -> bool:
    print(f"== {case.model.name}", flush=True)
    now = Version(lent=None) if case.real else Version()
    try:
        good = (
            check(now, case, folder, everything, single=True)
            # Results after each token would make the engine read these one by one, too.
            and check(now, case, folder, False, single=False, cpu=0)
            and check(now, case, folder, False, single=False)
            and check_parts(now, case, folder)
            and (case.real or check_guesses(now, case, folder))
            and check_lent(now, case, folder)
            and check_copy(now, case, folder)
            and (case.real or check_access(now, case, folder))
            and check_writing(now, case, folder)
            and check_back(now, case, folder)
            and check_shelf(now, case, folder)
            and check_talks(now, case, folder)
            and check_drawing(now, case, folder)
        )
    except EngineError as error:
        print("   ", str(error).strip(), "WRONG", flush=True)
        return False
    return good


def is_noticed(mutant: Mutant, cases: list[Case], folder: Path) -> bool:
    version = broken(mutant, folder)
    if mutant.test not in OWN:
        copy = version.program.parent.parent
        test, _, rest = mutant.test.partition(" ")
        command = ["python3", f"tests/{test}.py", rest] if rest else [test]
        done = subprocess.run(command, cwd=copy, capture_output=True, text=True)
        said = (done.stdout + done.stderr).strip()
        print("   ", said.splitlines()[0] if said else "says nothing", flush=True)
        expected = ("Assertion failed", "WRONG", *mutant.says)
        return done.returncode != 0 and any(part in said for part in expected)
    for case in cases:
        print(f"    in {case.model.name}", flush=True)
        try:
            if mutant.test == "reading":
                good = check(version, case, folder, False, single=True)
            elif mutant.test == "many":
                good = check(version, case, folder, False, single=False)
                good = good and check_parts(version, case, folder)
            elif mutant.test == "guesses":
                good = check_guesses(version, case, folder)
            elif mutant.test == "lent":
                good = check_lent(version, case, folder)
            elif mutant.test == "copy":
                good = check_copy(version, case, folder)
            elif mutant.test == "access":
                good = check_access(version, case, folder)
            elif mutant.test == "again":
                good = check_back(version, case, folder) and check_shelf(version, case, folder)
                good = good and check_talks(version, case, folder)
                good = good and check_drawing(version, case, folder)
            else:
                good = check_writing(version, case, folder)
        except EngineError as error:
            print("   ", str(error).strip()[:300], flush=True)
            return any(part in str(error) for part in mutant.says)  # else, who knows why
        if not good:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--mutants", action="store_true")
    parser.add_argument(
        "--only",
        default="",
        help="mutants with this in their name or file, or small models with this name",
    )
    parser.add_argument("--all", action="store_true", help="check each token, not only some")
    parser.add_argument("models", nargs="*", type=Path)
    options = parser.parse_args()
    # also takes its files away, which can be large, if something ends it
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    make(ROOT, "build/rowhide", "build/reference")
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        cases = [real_case(model) for model in options.models] or tiny_cases(folder)
        if not options.mutants:
            cases = [case for case in cases if options.only in ("", case.model.stem)]
            if not cases:
                raise RuntimeError("no such model")
            good = all([passes(case, folder, options.all) for case in cases])
        else:
            missed = []
            mutants = [m for m in MUTANTS if options.only in m.name or options.only in m.file]
            # A test that complains about the engine as it is would seem to notice everything.
            for mutant in {each.test: each for each in mutants}.values():
                print(f"== {mutant.test}, nothing broken", flush=True)
                if is_noticed(replace(mutant, new=mutant.old, says=("",)), cases, folder):
                    raise RuntimeError(f"no use as a test: {mutant.test}")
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
