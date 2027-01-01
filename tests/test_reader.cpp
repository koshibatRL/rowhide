// Compares pieces that the reader brings with a file of random bytes that the test writes itself.
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "reader.h"
#include "temporary.h"

// The reads of the reader go through this one, not through that of the system, so that a test can hold some
// of them back, and let them fail afterwards.
struct Gate {
  ino_t file = 0;    // whose reads wait here, 0 for those of any file
  off_t from = 0, to = 0;  // only those that begin there; for the copy, these are places in the copy
  bool fail = false;
  std::atomic<int> waiting{0};
  std::atomic<bool> closed{true};
};
std::atomic<Gate *> gates[4];
std::atomic<ino_t> slow{0};  // a file whose reads take 100 ms more
extern "C" ssize_t preadv(int file, const iovec *to, int count, off_t offset) {
  static const auto real =
      reinterpret_cast<ssize_t (*)(int, const iovec *, int, off_t)>(dlsym(RTLD_NEXT, "preadv"));
  struct stat about {};
  if (slow != 0 && fstat(file, &about) == 0 && about.st_ino == slow) usleep(100'000);
  for (std::atomic<Gate *> &each : gates) {
    Gate *const gate = each.load();
    if (gate == nullptr || offset < gate->from || offset >= gate->to) continue;
    if (gate->file != 0 && (fstat(file, &about) != 0 || about.st_ino != gate->file)) continue;
    gate->waiting++;
    while (gate->closed) std::this_thread::yield();
    if (gate->fail) return errno = EIO, -1;
  }
  return real(file, to, count, offset);
}

namespace {

using rowhide::Copy;
using rowhide::Pending;
using rowhide::Piece;
using rowhide::Reader;

constexpr size_t kMega = 1 << 20;
constexpr size_t kSize = 48 * kMega + 12345;  // the last block of the file is not a whole one
constexpr char kGuard = 0x5a;

std::string path = temporary("test_reader");
std::vector<char> truth(kSize);  // what is in the file

// Copies of it, as if on a second SSD: all of it, and about half of it in many parts, in any order.
// Between them are bytes that nobody should see.
Copy whole{temporary("test_reader"), {}}, parts{temporary("test_reader"), {}};
void remove_all() { unlink(path.c_str()), unlink(whole.path.c_str()), unlink(parts.path.c_str()); }

void make_file() {
  const int file = mkstemp(path.data());
  assert(file >= 0);
  std::signal(SIGABRT, [](int) { remove_all(); });  // also if an assert fails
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

void make_copy(Copy &copy, bool all) {
  const int file = mkstemp(copy.path.data());
  assert(file >= 0);
  std::mt19937_64 random(3);
  uint64_t at = 0;
  if (all) copy.runs = {{0, kSize, 8192}};
  while (!all && at < kSize) {
    at += random() % 200000;
    if (at >= kSize) break;
    const uint64_t bytes = std::min<uint64_t>(1 + random() % 400000, kSize - at);
    copy.runs.push_back({at, bytes, 0});
    at += bytes + 1;
  }
  std::vector<size_t> order(copy.runs.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = i;
  std::shuffle(order.begin(), order.end(), random);
  std::string bytes(8192, 'z');
  for (const size_t i : order) {
    Copy::Run &run = copy.runs[i];
    bytes.append((run.offset - bytes.size()) % 4096, 'z');
    run.place = bytes.size();
    bytes.append(&truth[run.offset], run.bytes);
  }
  assert(write(file, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size()));
  assert(fsync(file) == 0);
  close(file);
}

// Drops the file from the page cache, or only counts its pages that are there.
size_t cached_pages(bool drop, const std::string &name = path) {
  const int file = open(name.c_str(), O_RDONLY);
  const auto size = static_cast<size_t>(lseek(file, 0, SEEK_END));
  void *const map = mmap(nullptr, size, PROT_READ, MAP_SHARED, file, 0);
  assert(map != MAP_FAILED);
  close(file);
  if (drop) assert(msync(map, size, MS_INVALIDATE) == 0);
  const auto page = static_cast<size_t>(getpagesize());
  std::vector<char> in((size + page - 1) / page);
  assert(mincore(map, size, in.data()) == 0);
  munmap(map, size);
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

void test_random_pieces(const Copy *copy) {
  std::mt19937_64 random(2);
  Arena arena(24 * kMega);
  const struct { Reader::Setup setup; size_t bytes; int rounds; } cases[] = {
      {{8, kMega}, 5 * kMega, 12}, {{1, 4 * kMega}, 5 * kMega, 4}, {{16, 65536}, 5 * kMega, 6},
      {{3, 300001}, 5 * kMega, 4}, {{4, 4096}, 100000, 1},         {{4, 5000}, 100000, 1},
      {{2, 7}, 300, 1}};
  cached_pages(true);
  if (copy != nullptr) cached_pages(true, copy->path);
  for (auto [setup, largest, rounds] : cases) {
    setup.divided = random() % 2 == 0 ? 0 : 100000;
    setup.help = random() % 2 == 0 ? 0 : kMega;
    Reader reader(path, setup, copy);
    uint64_t sum = 0;
    for (int round = 0; round < rounds; round++) {
      if (round % 3 > 0) reader.divide(static_cast<double>(random() % 101) / 100);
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
    if (largest >= 100000) assert((reader.bytes_of_copy() > 0) == (copy != nullptr));
  }
  assert(cached_pages(false) == 0);
  if (copy != nullptr) assert(cached_pages(false, copy->path) == 0);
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

void test_many_callers(const Copy *copy) {
  Reader reader(path, {8, 65536, 3, 30000, 200000}, copy);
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
  explicit Blocker(Reader &reader, bool urgent = false, bool two = false) : room_(5 * kMega), all_(two ? 2 : 1) {
    reader.read({7, room_.size(), room_.data()}, pending_, urgent);
    while (reader.bytes_read() == reader.bytes_of_copy()) std::this_thread::yield();
    while (two && reader.bytes_of_copy() == 0) std::this_thread::yield();
  }
  bool busy() const { return pending_.left == all_; }
  bool wait() { return Reader::wait(pending_, 0); }
  char *to() { return room_.data(); }

 private:
  std::vector<char> room_;
  int all_;  // pieces, or halves
  Pending pending_;
};

void test_waiting(const Copy *copy) {
  constexpr size_t kBytes = 30000;
  for (int attempt = 0;; attempt++) {
    assert(attempt < 20);
    std::array<std::vector<char>, 3> rooms;
    Reader reader(path, {1, 8192, 3, 0, SIZE_MAX}, copy);
    Blocker blocker(reader, true, copy != nullptr);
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
  Reader reader(path, {1, 8192}, copy);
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

void test_destructor(const Copy *copy) {
  constexpr size_t kBytes = kMega / 2 + 1, kCount = 40;
  for (const int threads : {1, 3, 8}) {
    std::vector<char> room(kCount * kBytes);
    std::vector<Pending> each(kCount);
    Pending all;
    std::vector<std::thread> waiting;
    {
      Reader reader(path, {threads, 65536}, copy);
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

// Which SSD brings how much
void test_dividing() {
  constexpr size_t kBytes = 5 * kMega;
  const auto of_copy = [&](const Copy &copy, double share, size_t help, uint64_t offset, bool urgent) {
    std::vector<char> room(kBytes);
    Reader reader(path, {4, 65536, 2, 100000, help}, &copy);
    if (share >= 0) reader.divide(share);
    Pending pending;
    reader.read({offset, kBytes, room.data()}, pending, urgent);
    assert(Reader::wait(pending, 0) && same(room.data(), offset, kBytes) && reader.bytes_read() == kBytes);
    return reader.bytes_of_copy();
  };
  for (const bool urgent : {false, true}) {
    // ends with a block
    assert(of_copy(whole, -1, SIZE_MAX, 4096, urgent) == kBytes / 2);
    assert(of_copy(whole, 0.25, SIZE_MAX, 10000, urgent) == (10000 + kBytes / 4) / 4096 * 4096 - 10000);
    assert(of_copy(whole, 1, SIZE_MAX, 4096, urgent) == kBytes);
    assert(of_copy(whole, 0, SIZE_MAX, 4096, urgent) == 0);
    // with help, both have something to do
    for (const double share : {0.0, 1.0}) {
      const uint64_t some = of_copy(whole, share, kMega, 4096, urgent);
      assert(some > 0 && some < kBytes);
    }
  }
  // Only what the copy has, and only from the beginning of the piece on
  int tried = 0;
  for (const Copy::Run &run : parts.runs) {
    if (run.offset % 4096 != 0 && run.bytes > 5000 && run.offset + kBytes < kSize && tried++ < 10) {
      const uint64_t last = (run.offset + run.bytes) / 4096 * 4096;
      assert(of_copy(parts, 1, SIZE_MAX, run.offset, true) == last - run.offset);
      assert(of_copy(parts, 1, SIZE_MAX, run.offset - 1, true) == 0);
    }
  }
  std::vector<char> room(100);
  Reader reader(path, {4, 65536, 2, 101}, &whole);
  Pending pending;
  reader.read({4090, 100, room.data()}, pending, true);  // too small to be divided
  assert(pending.left <= 1 && Reader::wait(pending, 0) && reader.bytes_of_copy() == 0);
  reader.divide(1);  // but the copy can have all of it
  reader.read({4090, 100, room.data()}, pending, true);
  assert(Reader::wait(pending, 0) && reader.bytes_of_copy() == 100);
}

// Whoever brings more in the same time gets more to do.
void test_balance() {
  for (const bool copy_is_slow : {false, true}) {
    std::vector<char> room(5 * kMega);
    Reader reader(path, {4, kMega, 2, 0, SIZE_MAX, 0}, &whole);
    const auto bring = [&](uint64_t offset, size_t bytes, bool from_copy) {
      reader.divide(from_copy ? 1 : 0);
      Pending pending;
      reader.read({offset, bytes, room.data()}, pending, true);
      assert(Reader::wait(pending, 0));
    };
    assert(reader.balance() == 0.5);  // nobody knows yet
    for (uint64_t i = 0; i < 100; i++) bring(4096 * 97 * i, 4096, copy_is_slow);  // the SSD likes no small ones
    assert(reader.balance() == (copy_is_slow ? 1 : 0));  // only one of them has done something
    for (uint64_t i = 0; i < 4; i++) bring(5 * kMega * i, 5 * kMega, !copy_is_slow);
    const double share = reader.balance();
    assert(copy_is_slow ? share < 0.4 : share > 0.6);
    const uint64_t before = reader.bytes_of_copy();
    Pending pending;
    reader.read({0, 5 * kMega, room.data()}, pending, true);
    assert(Reader::wait(pending, 0));
    assert(std::abs(static_cast<double>(reader.bytes_of_copy() - before) / (5 * kMega) - share) < 0.01);
  }
}

ino_t number_of(const std::string &name) {
  struct stat about {};
  assert(stat(name.c_str(), &about) == 0);
  return about.st_ino;
}

// A drive that is much slower than the other one gets nothing, and only helps if really much waits.
void test_slow_drive() {
  for (const bool copy_is_slow : {false, true}) {
    slow = number_of(copy_is_slow ? whole.path : path);
    std::vector<char> room(20 * kMega);
    Reader reader(path, {4, kMega, 2, 0, kMega / 2, 0}, &whole);
    const auto bring = [&](size_t bytes) {
      const uint64_t before = reader.bytes_of_copy();
      Pending pending;
      reader.read({0, bytes, room.data()}, pending, true);
      assert(Reader::wait(pending, 0) && same(room.data(), 0, bytes));
      return reader.bytes_of_copy() - before;
    };
    for (const double share : {0.0, 1.0}) {
      reader.divide(share);
      assert(bring(kMega / 4) == (share > 0 ? kMega / 4 : 0));  // so little that the other one does not help
    }
    assert(reader.balance() == (copy_is_slow ? 0 : 1));
    // also what is no multiple of a block
    for (const size_t bytes : {6 * kMega, 6 * kMega + 1000, size_t{700}}) {
      assert(bring(bytes) == (copy_is_slow ? 0 : bytes));
    }
    slow = 0;
  }
}

// A small part of a small model is there at once, and that says nothing about the speed.
void test_hardly_known() {
  std::vector<char> room(3 * kMega);
  Reader reader(path, {4, kMega, 2, 0, SIZE_MAX, 0.05}, &whole);
  const auto bring = [&](size_t bytes, bool from_copy, bool slowly) {
    slow = slowly ? number_of(from_copy ? whole.path : path) : 0;
    reader.divide(from_copy ? 1 : 0);
    Pending pending;
    reader.read({0, bytes, room.data()}, pending, true);
    assert(Reader::wait(pending, 0));
    slow = 0;
    reader.divide(0.5);
  };
  bring(4096, true, false), bring(4096, false, false);
  assert(reader.balance() == 0.5);
  bring(kMega, true, true);
  assert(reader.balance() == 0.5);  // now one is known
  bring(3 * kMega, false, true);
  const double share = reader.balance();
  assert(share > 0.15 && share < 0.35);
}

// What the program says on stderr meanwhile. There must be no assert in it, as nobody would see that.
std::string said_by(const std::function<void()> &what) {
  std::fflush(stderr);
  FILE *const file = std::tmpfile();
  const int before = dup(STDERR_FILENO);
  assert(file != nullptr && before >= 0 && dup2(fileno(file), STDERR_FILENO) >= 0);
  what();
  std::fflush(stderr);
  assert(dup2(before, STDERR_FILENO) >= 0 && close(before) == 0);
  std::string text(1 << 16, '\0');
  std::rewind(file);
  text.resize(std::fread(text.data(), 1, text.size(), file));
  std::fclose(file);
  return text;
}

// The copy cannot be read any more. Everything arrives nevertheless.
void test_losing_the_copy() {
  Copy copy = whole;
  copy.path = temporary("test_reader");
  std::vector<char> bytes(8192 + kSize);
  std::memcpy(&bytes[8192], truth.data(), kSize);
  const int file = mkstemp(copy.path.data());
  assert(file >= 0 && write(file, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size()));
  std::mt19937_64 random(4);
  Arena arena(24 * kMega);
  Reader reader(path, {4, 65536, 3, 10000, kMega}, &copy);
  uint64_t before = 0;
  for (int round = 0; round < 4; round++) {
    const std::vector<Piece> pieces = random_pieces(random, arena, 5 * kMega);
    Pending pending;
    for (const Piece &piece : pieces) reader.read(piece, pending, random() % 2 == 0);
    if (round == 1) assert(ftruncate(file, 0) == 0);
    if (round == 3) {  // it is there again, but nobody knows what has happened to it
      assert(pwrite(file, bytes.data(), bytes.size(), 0) == static_cast<ssize_t>(bytes.size()));
    }
    assert(Reader::wait(pending, 0));
    arena.check(pieces);
    assert(round < 2 || reader.bytes_of_copy() == before);
    before = reader.bytes_of_copy();
    assert(before > 0);
  }
  close(file), unlink(copy.path.c_str());
}

void test_saying_it_once() {
  Copy copy{temporary("test_reader"), {{0, kMega, 0}}};
  const int file = mkstemp(copy.path.data());
  assert(file >= 0 && ftruncate(file, kMega) == 0);
  Reader reader(path, {4, 65536, 3, 10000, SIZE_MAX}, &copy);
  assert(ftruncate(file, 0) == 0);
  std::vector<char> room(kMega);
  bool good = true;
  slow = number_of(copy.path);  // so that all four threads have begun before the first one knows
  const std::string said = said_by([&] {
    for (int i = 0; i < 3; i++) {
      Pending pending;
      reader.read({0, kMega, room.data()}, pending, true);
      good = good && Reader::wait(pending, 0) && same(room.data(), 0, kMega);
    }
  });
  slow = 0;
  const std::string words = "cannot read the copy";
  assert(good && said.find(words) != std::string::npos && said.find(words) == said.rfind(words));
  close(file), unlink(copy.path.c_str());
}

// Neither the file nor the copy can be read any more. This must not look like success.
void test_losing_both() {
  Copy both = {temporary("test_reader"), {{0, kMega, 0}}};
  std::string file = temporary("test_reader");
  const int first = mkstemp(file.data()), second = mkstemp(both.path.data());
  for (const int each : {first, second}) assert(ftruncate(each, kMega) == 0);
  std::vector<char> room(kMega);
  Reader reader(file, {2, 65536, 1, 10000, SIZE_MAX}, &both);
  Pending good, bad;
  reader.read({0, kMega, room.data()}, good, true);
  assert(Reader::wait(good, 0));
  for (const int each : {first, second}) assert(ftruncate(each, 0) == 0 && close(each) == 0);
  reader.divide(1);  // then only the threads of the copy have to do with it
  reader.read({0, kMega, room.data()}, bad, true);
  assert(!Reader::wait(bad, 0));
  unlink(file.c_str()), unlink(both.path.c_str());
}

bool soon(const std::function<bool()> &what) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!what()) {
    if (std::chrono::steady_clock::now() > end) return false;
    std::this_thread::yield();
  }
  return true;
}

// Four threads could begin four pieces at once, but only two of them may take what is not urgent.
// So the third and the fourth can still be dropped, and an urgent one does not have to wait.
void test_patience() {
  constexpr size_t kBytes = 8000;
  std::vector<char> room(4 * kBytes), more(1000);
  std::vector<Pending> pending(4);
  Pending urgent;
  Gate gate{number_of(path), 8 * kMega, 12 * kMega};
  gates[0] = &gate;
  Reader reader(path, {4, 65536, 2});
  for (size_t i = 0; i < 4; i++) {
    reader.read({(8 + i) * kMega, kBytes, &room[i * kBytes]}, pending[i], false);
  }
  assert(soon([&] { return gate.waiting >= 2; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  assert(gate.waiting == 2);
  reader.read({7, more.size(), more.data()}, urgent, true);
  assert(soon([&] { return urgent.left == 0; }) && same(more.data(), 7, more.size()));
  assert(reader.drop(pending[3]) && reader.drop(pending[2]) && !reader.drop(pending[1]) && !reader.drop(pending[0]));
  gate.closed = false;
  for (size_t i = 0; i < 2; i++) {
    assert(Reader::wait(pending[i], 0) && same(&room[i * kBytes], (8 + i) * kMega, kBytes));
  }
  gates[0] = nullptr;
}

// The reader goes away while the copy still brings something, and just then the copy gets lost. What has
// begun must arrive, and so the threads of the copy need the file of the model until they end.
void test_losing_the_copy_at_the_end() {
  std::vector<char> room(20000);
  Pending pending;
  Gate gate{number_of(whole.path), 0, 1 << 30, true};
  gates[0] = &gate;
  auto reader = std::make_unique<Reader>(path, Reader::Setup{2, 65536, 1, 0, SIZE_MAX}, &whole);
  reader->divide(1);
  reader->read({5 * kMega, 16384, room.data()}, pending, true);
  assert(soon([&] { return gate.waiting > 0; }));
  std::thread end([&] { reader.reset(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  assert(pending.left > 0);
  gate.closed = false;
  end.join();
  gates[0] = nullptr;
  assert(pending.left == 0 && !pending.failed && same(room.data(), 5 * kMega, 16384));
}

// Whoever sleeps has to notice that there is something to do for it now. In each part, the threads of the
// file are busy, and a thread of the copy could bring the last piece.
void test_waking() {
  constexpr size_t kSmall = 500, kLarge = 8000;
  const Copy some{whole.path, {{0, kMega, 8192}}};  // of the model, the copy has only the first MB
  const ino_t model = number_of(path);
  // hurry() makes a piece urgent. Before, the thread of the copy that is free may not begin it, as another one
  // works on a piece that is not urgent.
  {
    std::vector<char> room(2 * kSmall), other(600), last(kLarge);
    Pending busy, patient, pending;
    Gate file{model, 20 * kMega, 21 * kMega}, copy{0, 8192 + 40960, 8192 + 40961};
    gates[0] = &file, gates[1] = &copy;
    Reader reader(path, {2, 65536, 1, 0, 1000}, &some);
    reader.divide(1);
    // The copy brings the 500 bytes up to the end of a block. They are too few for the file to help.
    reader.read({40960 + 3596, 600, other.data()}, patient, false);
    assert(soon([&] { return copy.waiting == 1; }));
    reader.divide(0);
    for (size_t i = 0; i < 2; i++) reader.read({20 * kMega + 8192 * i, kSmall, &room[i * kSmall]}, busy, true);
    assert(soon([&] { return file.waiting == 2; }));
    reader.read({4096, kLarge, last.data()}, pending, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    assert(pending.left == 1);
    reader.hurry(last.data());
    const bool came = soon([&] { return pending.left == 0; });
    file.closed = copy.closed = false;
    assert(came && Reader::wait(busy, 0) && Reader::wait(patient, 0) && Reader::wait(pending, 0));
    assert(same(last.data(), 4096, kLarge));
    gates[0] = gates[1] = nullptr;
  }
  // The copy does not have the first piece in the queue, but the second one. The first one goes away, because
  // a thread of the file begins it, or because nobody needs it any more.
  for (const bool drops : {false, true}) {
    std::vector<char> room(kSmall), second(kLarge), last(kLarge);
    Pending busy, first, pending;
    Gate file{model, 20 * kMega, 21 * kMega}, next{model, 30 * kMega, 31 * kMega};
    gates[0] = &file, gates[1] = &next;
    Reader reader(path, {1, 65536, 1, 0, 1000}, &some);
    reader.divide(0);
    reader.read({20 * kMega, kSmall, room.data()}, busy, true);
    assert(soon([&] { return file.waiting == 1; }));
    reader.read({30 * kMega, kLarge, second.data()}, first, false);
    reader.read({4096, kLarge, last.data()}, pending, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    assert(pending.left == 1);
    if (drops) assert(reader.drop(first));
    else file.closed = false;
    const bool came = soon([&] { return pending.left == 0; });
    file.closed = next.closed = false;
    assert(came && Reader::wait(busy, 0) && Reader::wait(pending, 0) && same(last.data(), 4096, kLarge));
    assert(Reader::wait(first, 0) && (drops || same(second.data(), 30 * kMega, kLarge)));
    gates[0] = gates[1] = nullptr;
  }
}

bool refuses_copy(Copy::Run run, const std::string &name = whole.path) {
  const Copy copy{name, {{0, 100, 0}, run}};
  try {
    const Reader reader(path, {}, &copy);
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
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
void test_dropping(const Copy *copy) {
  constexpr size_t kBytes = 5000, kPairs = 40;
  for (int tries = 0; tries < 200; tries++) {
    std::vector<char> room(2 * kPairs * kBytes, 'x');
    Reader reader(path, {1, 8192, 3, 0, SIZE_MAX}, copy);
    Blocker blocker(reader, false, copy != nullptr);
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
  make_copy(whole, true), make_copy(parts, false);
  assert(parts.runs.size() > 100);
  for (const Copy *copy : std::initializer_list<const Copy *>{nullptr, &whole, &parts}) {
    test_random_pieces(copy);
    test_many_callers(copy);
    test_destructor(copy);
  }
  for (const Copy *copy : std::initializer_list<const Copy *>{nullptr, &whole}) {
    test_waiting(copy);
    test_dropping(copy);
  }
  test_end_of_file();
  test_shorter_than_it_was();
  test_overtaking();
  test_dropping_what_has_begun();
  test_patience();
  test_dividing();
  test_balance();
  test_slow_drive();
  test_hardly_known();
  test_losing_the_copy();
  test_saying_it_once();
  test_losing_both();
  test_losing_the_copy_at_the_end();
  test_waking();
  assert(refuses(path + ".not", {}) && refuses("/tmp", {}));
  assert(refuses(path, {0, kMega}) && refuses(path, {1, 0}) && refuses(path, {1, ~size_t{0}}));
  assert(!refuses_copy({4097, 10, 1}) && refuses_copy({4097, 10, 2}) && refuses_copy({99, 10, 99}));
  assert(refuses_copy({4097, 0, 1}) && refuses_copy({4097, kSize, 1}));
  assert(refuses_copy({4096, 10, kSize / 4096 * 4096 + 12288}));
  assert(refuses_copy({4097, 10, 1}, path + ".not"));
  remove_all();
  puts("reader: ok");
}
