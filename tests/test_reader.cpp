// Compares pieces that the reader brings with a file of random bytes that the test writes itself.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "reader.h"
#include "temporary.h"

namespace {

using rowhide::Pending;
using rowhide::Piece;
using rowhide::Reader;

constexpr size_t kMega = 1 << 20;
constexpr size_t kSize = 48 * kMega + 12345;  // the last block of the file is not a whole one
constexpr char kGuard = 0x5a;

std::string path = temporary("test_reader");
std::vector<char> truth(kSize);  // what is in the file

void make_file() {
  const int file = mkstemp(path.data());
  assert(file >= 0);
  std::signal(SIGABRT, [](int) { unlink(path.c_str()); });  // also if an assert fails
  std::mt19937_64 random(1);
  for (size_t i = 0; i + 8 <= kSize; i += 8) {
    const uint64_t value = random();
    std::memcpy(&truth[i], &value, 8);
  }
  for (size_t at = 0; at < kSize;) {
    const ssize_t n = write(file, &truth[at], kSize - at);
    assert(n > 0);
    at += static_cast<size_t>(n);
  }
  assert(fsync(file) == 0);
  close(file);
}

// Drops the file from the page cache, or only counts its pages that are there.
size_t cached_pages(bool drop) {
  const int file = open(path.c_str(), O_RDONLY);
  void *const map = mmap(nullptr, kSize, PROT_READ, MAP_SHARED, file, 0);
  assert(map != MAP_FAILED);
  close(file);
  if (drop) assert(msync(map, kSize, MS_INVALIDATE) == 0);
  const auto page = static_cast<size_t>(getpagesize());
  std::vector<char> in((kSize + page - 1) / page);
  assert(mincore(map, kSize, in.data()) == 0);
  munmap(map, kSize);
  return static_cast<size_t>(
      std::count_if(in.begin(), in.end(), [](char c) { return (c & MINCORE_INCORE) != 0; }));
}

bool same(const char *to, uint64_t offset, size_t bytes) {
  return std::memcmp(to, &truth[offset], bytes) == 0;
}

struct Arena {
  explicit Arena(size_t bytes) : room(bytes, kGuard) {}
  // Every byte must be from its piece or still the guard.
  void check(const std::vector<Piece> &pieces) {
    size_t at = 0;
    const auto guard = [&](size_t end) {
      while (at < end) assert(room[at++] == kGuard);
    };
    for (const Piece &piece : pieces) {
      guard(static_cast<size_t>(piece.to - room.data()));
      assert(same(piece.to, piece.offset, piece.bytes));
      at += piece.bytes;
    }
    guard(room.size());
    std::fill(room.begin(), room.end(), kGuard);
  }
  std::vector<char> room;
};

// Any offset, length and target, with at least one byte of guard around each.
std::vector<Piece> random_pieces(std::mt19937_64 &random, Arena &arena, size_t largest) {
  std::vector<Piece> pieces;
  for (size_t at = 1;;) {
    const size_t bits = random() % 24;
    const size_t bytes = std::min<size_t>(1 + random() % (size_t{1} << bits), largest);
    uint64_t offset = random() % (kSize - bytes + 1);
    if (random() % 8 == 0) offset = kSize - bytes;
    at += random() % 9000;
    // half of them lie in memory as in the file, which the reader treats in another way
    const auto place = reinterpret_cast<uintptr_t>(&arena.room[0]) + at;
    if (random() % 2 == 0) at += (offset - place) % 4096;
    if (at + bytes >= arena.room.size()) return pieces;
    pieces.push_back({offset, bytes, &arena.room[at]});
    at += bytes + 1;
  }
}

void test_random_pieces() {
  std::mt19937_64 random(2);
  Arena arena(24 * kMega);
  const struct { Reader::Setup setup; size_t bytes; int rounds; } cases[] = {
      {{8, kMega}, 5 * kMega, 12}, {{1, 4 * kMega}, 5 * kMega, 4}, {{16, 65536}, 5 * kMega, 6},
      {{3, 300001}, 5 * kMega, 4}, {{4, 4096}, 100000, 1},         {{4, 5000}, 100000, 1},
      {{2, 7}, 300, 1}};
  cached_pages(true);
  for (const auto &[setup, largest, rounds] : cases) {
    Reader reader(path, setup);
    uint64_t sum = 0;
    for (int round = 0; round < rounds; round++) {
      std::vector<Piece> pieces = random_pieces(random, arena, largest);
      if (largest < 5 * kMega) pieces.resize(std::min<size_t>(pieces.size(), 400));
      Pending pending;
      for (const Piece &piece : pieces) {
        reader.read(piece, pending, random() % 2 == 0);
        sum += piece.bytes;
      }
      if (random() % 2 == 0) reader.hurry(pieces.back().to);
      assert(Reader::wait(pending, round % 2 == 0 ? 0 : 200) && pending.left == 0);
      arena.check(pieces);
      assert(reader.bytes_read() == sum);
    }
  }
  assert(cached_pages(false) == 0);
}

void test_end_of_file() {
  Arena arena(3 * kMega);
  Reader reader(path, {4, kMega});
  uint64_t sum = 0;
  for (const size_t bytes : {size_t{1}, size_t{57}, size_t{4096}, size_t{12345}, 2 * kMega + 3}) {
    for (const size_t shift : {size_t{1}, 4096 + (kSize - bytes) % 4096}) {
      Pending pending;
      const Piece piece{kSize - bytes, bytes, &arena.room[shift]};
      reader.read(piece, pending, true);
      assert(Reader::wait(pending, 0));
      arena.check({piece});
      sum += bytes;
      // the same, but one byte too far
      Pending beyond;
      reader.read({piece.offset + 1, bytes, piece.to}, beyond, true);
      assert(!Reader::wait(beyond, 0) && beyond.left == 0);
      arena.check({});
    }
  }
  for (const uint64_t offset : {uint64_t{kSize}, uint64_t{kSize} + 99999, ~uint64_t{0} - 5}) {
    Pending pending;
    reader.read({offset, 10, &arena.room[5]}, pending, false);
    assert(!Reader::wait(pending, 0) && pending.left == 0);
  }
  Pending nothing;
  reader.read({5, 0, &arena.room[5]}, nothing, false);
  assert(Reader::wait(nothing, 0));
  arena.check({});
  assert(reader.bytes_read() == sum);
}

void test_shorter_than_it_was() {
  Reader reader(path, {4, 65536});
  assert(truncate(path.c_str(), 20 * kMega + 5) == 0);
  Arena arena(3 * kMega);
  // the good one ends with the file, and the others do so after a while or before they begin
  Pending good, half, none;
  const Piece piece{19 * kMega, kMega + 5, &arena.room[1]};
  reader.read(piece, good, false);
  assert(Reader::wait(good, 0));
  arena.check({piece});
  reader.read({19 * kMega + 7, kMega, &arena.room[7]}, half, false);
  reader.read({30 * kMega, kMega, &arena.room[kMega + 100]}, none, false);
  assert(!Reader::wait(half, 0) && half.left == 0 && !Reader::wait(none, 0) && none.left == 0);
  const int file = open(path.c_str(), O_WRONLY);
  for (size_t at = 20 * kMega; at < kSize;) {
    const ssize_t n = pwrite(file, &truth[at], kSize - at, static_cast<off_t>(at));
    assert(n > 0);
    at += static_cast<size_t>(n);
  }
  assert(fsync(file) == 0);
  close(file);
}

void test_many_callers() {
  Reader reader(path, {8, 65536});
  Pending shared;
  std::vector<std::thread> callers;
  for (uint64_t caller = 0; caller < 12; caller++) {
    callers.emplace_back([&, caller] {
      std::mt19937_64 random(caller);
      Arena arena(3 * kMega);
      for (int round = 0; round < 8; round++) {
        const std::vector<Piece> pieces = random_pieces(random, arena, 200000);
        Pending own;
        for (const Piece &piece : pieces) {
          reader.read(piece, round % 4 == 3 ? shared : own, random() % 4 == 0);
          if (random() % 4 == 0) reader.hurry(pieces[random() % pieces.size()].to);
        }
        // those who share wait also for the others, and some do not need wait to see the bytes
        Pending &pending = round % 4 == 3 ? shared : own;
        while (caller % 2 == 0 && pending.left.load(std::memory_order_acquire) > 0) {
          std::this_thread::yield();
        }
        assert(caller % 2 == 0 ? !pending.failed : Reader::wait(pending, 20));
        arena.check(pieces);
      }
    });
  }
  for (std::thread &caller : callers) caller.join();
  assert(shared.left == 0 && !shared.failed);
}

// Keeps the only thread busy while others queue up. Says whether that was long enough.
class Blocker {
 public:
  explicit Blocker(Reader &reader, bool urgent = false) : room_(5 * kMega) {
    reader.read({7, room_.size(), room_.data()}, pending_, urgent);
    while (reader.bytes_read() == 0) std::this_thread::yield();
  }
  bool busy() const { return pending_.left == 1; }
  bool wait() { return Reader::wait(pending_, 0); }
  char *to() { return room_.data(); }

 private:
  std::vector<char> room_;
  Pending pending_;
};

void test_waiting() {
  constexpr size_t kBytes = 30000;
  for (int attempt = 0;; attempt++) {
    assert(attempt < 20);
    std::array<std::vector<char>, 3> rooms;
    Reader reader(path, {1, 8192});
    Blocker blocker(reader, true);
    std::array<Pending, 3> pending;
    const size_t before = reader.waiting();
    for (size_t i = 0; i < rooms.size(); i++) {
      rooms[i].resize(kBytes);
      reader.read({i * kBytes, kBytes, rooms[i].data()}, pending[i], false);
    }
    const size_t all = reader.waiting();
    reader.hurry(rooms[1].data());
    const size_t after_hurry = reader.waiting();
    const bool dropped = reader.drop(pending[2]);
    const size_t after_drop = reader.waiting();
    if (!blocker.busy()) continue;  // too late to say anything
    assert(before == 0 && all == 3 * kBytes && after_hurry == 2 * kBytes);
    assert(dropped && after_drop == kBytes);
    assert(blocker.wait() && Reader::wait(pending[0], 0) && Reader::wait(pending[1], 0));
    assert(reader.waiting() == 0);
    break;
  }
  Reader reader(path, {1, 8192});
  Blocker blocker(reader);  // not urgent, and a thread has begun it
  assert(reader.waiting() < 5 * kMega && blocker.wait() && reader.waiting() == 0);
}

// Two pieces for the same bytes of memory show which one came last.
void test_overtaking() {
  constexpr size_t kBytes = 30000, kPairs = 20;
  for (int attempt = 0;; attempt++) {
    assert(attempt < 20);
    std::vector<char> room(kPairs * kBytes), hurried(kPairs * kBytes);
    Reader reader(path, {1, 8192});
    Blocker blocker(reader);
    Pending pending, end;
    for (size_t i = 0; i < kPairs; i++) {
      reader.read({i * kBytes, kBytes, &room[i * kBytes]}, pending, false);
    }
    // each lies one byte further than the one before, so that hurry can tell them apart
    for (const size_t shift : {size_t{0}, size_t{1}}) {
      for (size_t i = 0; i < kPairs; i++) {
        reader.read({(i + 50 * shift) * kBytes, kBytes - 1, &hurried[i * kBytes + shift]},
                    pending, false);
      }
    }
    for (size_t i = 0; i < kPairs; i++) {
      reader.read({(kPairs + i) * kBytes, kBytes, &room[i * kBytes]}, pending, true);
    }
    for (size_t i = 0; i < kPairs; i += 2) reader.hurry(&hurried[i * kBytes + 1]);
    reader.hurry(&hurried[5]), reader.hurry(nullptr), reader.hurry(blocker.to());
    // goes before the rest of the piece that the thread has begun
    reader.read({9 * kMega, 100, blocker.to() + 5 * kMega - 100}, end, true);
    if (!blocker.busy()) continue;  // too late to say anything
    assert(Reader::wait(end, 0) && Reader::wait(pending, 0) && blocker.wait());
    assert(same(blocker.to(), 7, 5 * kMega));
    for (size_t i = 0; i < kPairs; i++) {
      assert(same(&room[i * kBytes], i * kBytes, kBytes));
      const bool first = i % 2 == 0;  // was hurried, and so the other one came last
      assert(same(&hurried[i * kBytes + 1], (first ? i : i + 50) * kBytes + first, kBytes - 2));
    }
    reader.hurry(&hurried[1]);  // has arrived long ago
    return;
  }
}

void test_destructor() {
  constexpr size_t kBytes = kMega / 2 + 1, kCount = 40;
  for (const int threads : {1, 3, 8}) {
    std::vector<char> room(kCount * kBytes);
    std::vector<Pending> each(kCount);
    Pending all;
    std::vector<std::thread> waiting;
    {
      Reader reader(path, {threads, 65536});
      const auto place = [&](size_t i) {
        return Piece{i * kBytes, kBytes / 2, &room[i * kBytes]};
      };
      for (size_t i = 0; i < kCount; i++) {
        reader.read(place(i), each[i], i % 3 == 0);
        const Piece piece = place(i);
        reader.read({piece.offset, piece.bytes, piece.to + piece.bytes}, all, i % 3 == 1);
      }
      for (const int spin_us : {0, 0, 1000000}) {
        waiting.emplace_back([&all, spin_us] { assert(!Reader::wait(all, spin_us)); });
      }
      if (threads == 3) std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    const std::vector<char> then = room;
    for (std::thread &thread : waiting) thread.join();
    assert(all.left == 0);
    for (size_t i = 0; i < kCount; i++) {
      assert(each[i].left == 0);
      if (!each[i].failed) assert(same(&room[i * kBytes], i * kBytes, kBytes / 2));
    }
    assert(then == room);  // nobody writes any more
  }
  const Reader idle(path, {4, kMega});
  assert(idle.bytes_read() == 0);
}

bool refuses(const std::string &name, Reader::Setup setup) {
  try {
    const Reader reader(name, setup);
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

// Four threads could begin four pieces at once, but only two of them may take what is not urgent.
// So the third and the fourth can still be dropped, and an urgent one does not have to wait.
void test_patience() {
  constexpr size_t kBytes = 11 * kMega;
  for (int tries = 0; tries < 200; tries++) {
    std::vector<char> room(4 * kBytes), more(1000);
    std::vector<Pending> pending(4);
    Pending urgent;
    Reader reader(path, {4, 16 * kMega, 2});
    for (size_t i = 0; i < 4; i++) reader.read({i * kBytes, kBytes, &room[i * kBytes]}, pending[i], false);
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    reader.read({7, more.size(), more.data()}, urgent, true);
    const bool good = Reader::wait(urgent, 0);
    const bool fourth = reader.drop(pending[3]), third = reader.drop(pending[2]);
    const bool begun = !reader.drop(pending[1]) && !reader.drop(pending[0]);
    if (!begun || pending[0].left.load() == 0 || pending[1].left.load() == 0) continue;  // too early or late
    assert(good && same(more.data(), 7, more.size()) && third && fourth);
    for (size_t i = 0; i < 2; i++) {
      assert(Reader::wait(pending[i], 0) && same(&room[i * kBytes], i * kBytes, kBytes));
    }
    return;
  }
  assert(false);
}

}  // namespace

// The first part of a long piece is on its way, and the others wait. It cannot be dropped any more.
void test_dropping_what_has_begun() {
  for (int tries = 0; tries < 200; tries++) {
    std::vector<char> room(kSize);
    Reader reader(path, {1, 4096});
    Pending pending;
    reader.read({0, kSize, room.data()}, pending, false);
    while (reader.bytes_read() == 0) {
    }
    const bool dropped = reader.drop(pending);
    if (pending.left.load(std::memory_order_acquire) == 0 && !dropped) continue;  // it was over already
    assert(!dropped && Reader::wait(pending, 0) && same(room.data(), 0, kSize));
    return;
  }
  assert(false);
}

// What nobody has begun can be dropped, and nothing else. The others arrive as if nothing had been.
void test_dropping() {
  constexpr size_t kBytes = 5000, kPairs = 40;
  for (int tries = 0; tries < 200; tries++) {
    std::vector<char> room(2 * kPairs * kBytes, 'x');
    Reader reader(path, {1, 8192});
    Blocker blocker(reader);
    std::vector<Pending> pending(kPairs + 2);
    Pending &mixed = pending[kPairs], &urgent = pending[kPairs + 1];
    for (size_t i = 0; i < 2 * kPairs; i++) {
      reader.read({i * kBytes, kBytes, &room[i * kBytes]}, pending[i % kPairs], false);
    }
    std::vector<char> more(3 * kBytes);
    reader.read({0, kBytes, &more[0]}, mixed, false), reader.read({1, kBytes, &more[kBytes]}, mixed, true);
    reader.read({2, kBytes, &more[2 * kBytes]}, urgent, true);
    std::vector<bool> dropped(kPairs);
    for (size_t i = 0; i < kPairs; i += 2) dropped[i] = reader.drop(pending[i]);
    const bool others = reader.drop(mixed) || reader.drop(urgent);
    if (!blocker.busy()) continue;  // too late to say anything
    assert(!others && blocker.wait());
    for (size_t i = 0; i < kPairs; i++) {
      assert(dropped[i] == (i % 2 == 0) && Reader::wait(pending[i], 0) && !reader.drop(pending[i]));
      for (const size_t at : {i * kBytes, (i + kPairs) * kBytes}) {
        const auto old = [](char each) { return each == 'x'; };
        const auto begin = room.begin() + static_cast<std::ptrdiff_t>(at);
        assert(dropped[i] ? std::all_of(begin, begin + kBytes, old) : same(&room[at], at, kBytes));
      }
    }
    assert(Reader::wait(mixed, 0) && Reader::wait(urgent, 0));
    for (size_t i = 0; i < 3; i++) assert(same(&more[i * kBytes], i, kBytes));
    return;
  }
  assert(false);
}

int main() {
  make_file();
  test_random_pieces();
  test_end_of_file();
  test_shorter_than_it_was();
  test_many_callers();
  test_waiting();
  test_overtaking();
  test_dropping();
  test_dropping_what_has_begun();
  test_patience();
  test_destructor();
  assert(refuses(path + ".not", {}) && refuses("/tmp", {}));
  assert(refuses(path, {0, kMega}) && refuses(path, {1, 0}) && refuses(path, {1, ~size_t{0}}));
  unlink(path.c_str());
  puts("reader: ok");
}
