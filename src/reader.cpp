#include "reader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "file.h"

namespace rowhide {
namespace {

// F_NOCACHE alone is not enough: macOS copies a read through the page cache if the place in the
// file or in memory is not a multiple of this, and forgets only the first megabyte of it again.
constexpr size_t kBlock = 4096;
constexpr size_t kLargest = 1 << 30;  // a read of 2 GB or more is an error
constexpr double kLeastShare = 0.1;   // of a piece that an SSD brings, see balance()

// Changes whenever some Pending has reached zero. Those who sleep watch this and not their
// Pending, because it may be gone as soon as its owner has seen the zero.
std::atomic<uint32_t> finished{0};

void take_off(Pending &pending) {
  if (pending.left.fetch_sub(1, std::memory_order_release) != 1) return;
  finished.fetch_add(1, std::memory_order_release);
  finished.notify_all();
}

// Reads without a trace in the page cache, by asking only for whole blocks to places in memory
// that are a multiple of a block. The others go through spare, which has room for two blocks
// more than bytes.
bool fetch(int file, uint64_t offset, size_t bytes, char *to, char *spare) {
  while (bytes > 0) {
    const size_t front = offset % kBlock;  // in the first block, but before the part
    const size_t head = front > 0 ? std::min(kBlock - front, bytes) : 0;
    const size_t tail = (bytes - head) % kBlock, middle = bytes - head - tail;
    const bool direct = middle > 0 && reinterpret_cast<uintptr_t>(to + head) % kBlock == 0;
    iovec into[3];
    int count = 0;
    if (direct) {
      // one call, because each of its own would wait for the SSD once more
      if (head > 0) into[count++] = {spare, kBlock};
      into[count++] = {to + head, middle};
      if (tail > 0) into[count++] = {spare + kBlock, kBlock};
    } else {
      into[count++] = {spare, (front + bytes + kBlock - 1) / kBlock * kBlock};
    }
    const ssize_t all = preadv(file, into, count, static_cast<off_t>(offset - front));
    if (all < 0 && errno == EINTR) continue;
    if (all <= static_cast<ssize_t>(front)) return false;  // an error, or the file ends here
    const size_t got = std::min(static_cast<size_t>(all) - front, bytes);
    if (direct) {
      std::memcpy(to, spare + front, std::min(got, head));
      const size_t before = head + middle;
      if (got > before) std::memcpy(to + before, spare + kBlock, got - before);
    } else {
      std::memcpy(to, spare + front, got);
    }
    offset += got, to += got, bytes -= got;
  }
  return true;
}

}  // namespace

struct Reader::Work {
  struct Job {
    Piece piece;
    Pending *pending;
    const char *whole;  // where the piece begins of which this may be a half
    size_t given = 0;   // bytes that threads have begun or finished
    int busy = 0;       // threads that read a part of it now
  };
  using Jobs = std::list<Job>;  // because a job must stay in its place when it changes the queue

  // An SSD, with what it has to do
  struct Drive {
    int file = -1;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> bytes_read{0};
    std::condition_variable wake;  // the rest belongs to the mutex
    Jobs urgent, later;
    size_t waiting = 0;  // bytes in both that no thread has begun
    int patient = 0;     // threads that work on pieces that are not urgent
    int busy = 0;        // threads that work at all
    std::chrono::steady_clock::time_point since;  // when the first of them began
    std::chrono::duration<double> spent{0};       // before that, with at least one of them
  };
  struct Choice {
    Jobs *queue = nullptr;  // whose first job is next, or null
    Drive *owner = nullptr;
  };

  ~Work();
  void add(Drive &drive, const Job &job, bool urgent);
  Choice next(const Drive &drive);
  void wake();  // whoever sleeps although there is something to do now
  void run(Drive &drive, char *spare);
  void finish_if_done(Jobs::iterator job);  // a job in going
  // The bytes from an offset on that are in the copy without a gap, and where. None if it is lost.
  uint64_t in_copy(uint64_t offset, uint64_t &place) const;

  Setup setup;
  uint64_t size = 0;
  std::vector<Copy::Run> runs;
  std::unique_ptr<char, decltype(&std::free)> spare{nullptr, std::free};
  std::array<Drive, 2> drives;  // of the file and of the copy, if there is one
  std::atomic<bool> lost{false};  // the copy
  std::atomic<double> share{0.5};  // of a piece that the copy brings
  double speed = 1;  // of the copy, compared with the file; belongs to the mutex

  std::mutex mutex;  // for all below, and for the drives
  Jobs going;  // no part of these is left to begin
  bool stop = false;
};

uint64_t Reader::Work::in_copy(uint64_t offset, uint64_t &place) const {
  if (lost.load(std::memory_order_relaxed)) return 0;
  const auto after = std::upper_bound(runs.begin(), runs.end(), offset,
                                      [](uint64_t at, const Copy::Run &run) { return at < run.offset; });
  if (after == runs.begin()) return 0;
  const Copy::Run &run = *std::prev(after);
  if (offset - run.offset >= run.bytes) return 0;
  place = run.place + (offset - run.offset);
  return run.bytes - (offset - run.offset);
}

void Reader::Work::finish_if_done(Jobs::iterator job) {
  if (job->busy > 0 || job->given < job->piece.bytes) return;
  take_off(*job->pending);
  going.erase(job);
}

void Reader::Work::add(Drive &drive, const Job &job, bool urgent) {
  Jobs one{job};
  {
    const std::lock_guard lock(mutex);
    job.pending->left.fetch_add(1, std::memory_order_relaxed);
    Jobs &queue = urgent ? drive.urgent : drive.later;
    queue.splice(queue.end(), one);
    drive.waiting += job.piece.bytes;
  }
  const size_t parts = job.piece.bytes / setup.largest + 1;
  for (Drive &each : drives) {  // the other one may be able to help
    for (size_t i = 0; i < std::min(parts, each.threads.size()); i++) each.wake.notify_one();
  }
}

// What a thread of the drive should do now
Reader::Work::Choice Reader::Work::next(const Drive &drive) {
  const bool first = &drive == &drives[0];
  Drive &own = drives[first ? 0 : 1], &other = drives[first ? 1 : 0];
  const double times = first ? speed : 1 / speed;  // as fast as this one is the other one
  const auto helps = [&](const Jobs &queue) {
    if (queue.empty() || static_cast<double>(other.waiting) <= static_cast<double>(setup.help) * times) return false;
    if (first) return true;
    const Job &job = queue.front();
    uint64_t place = 0;
    return in_copy(job.piece.offset + job.given, place) >= std::min(job.piece.bytes - job.given, setup.largest);
  };
  if (!own.urgent.empty()) return {&own.urgent, &own};
  if (helps(other.urgent)) return {&other.urgent, &other};
  // The SSD divides its time among all reads. So only a few are for later, or urgent ones would crawl.
  if (own.patient >= setup.patient) return {};
  if (!own.later.empty()) return {&own.later, &own};
  if (helps(other.later)) return {&other.later, &other};
  return {};
}

void Reader::Work::wake() {
  for (Drive &each : drives) {
    if (next(each).queue != nullptr) each.wake.notify_one();
  }
}

void Reader::Work::run(Drive &drive, char *own) {
  std::unique_lock lock(mutex);
  for (;;) {
    Choice choice;
    drive.wake.wait(lock, [&] { return stop || (choice = next(drive)).queue != nullptr; });
    if (stop) return;
    const auto job = choice.queue->begin();
    const bool is_urgent = choice.queue == &choice.owner->urgent;
    const uint64_t offset = job->piece.offset + job->given;
    char *const to = job->piece.to + job->given;
    size_t bytes = job->piece.bytes - job->given;
    if (bytes > setup.largest) {
      // ends with a block, so that no two parts need the same one
      const uint64_t end = (offset + setup.largest) / kBlock * kBlock;
      bytes = end > offset ? static_cast<size_t>(end - offset) : setup.largest;
    }
    job->given += bytes;
    job->busy++;
    choice.owner->waiting -= bytes;
    drive.patient += !is_urgent;
    if (drive.busy++ == 0) drive.since = std::chrono::steady_clock::now();
    if (job->given == job->piece.bytes) going.splice(going.end(), *choice.queue, job);
    wake();  // nobody may have been free to begin the next one, or it is the first that the copy has
    lock.unlock();
    uint64_t place = 0;
    bool good = false;
    if (&drive == &drives[1] && in_copy(offset, place) >= bytes) {
      good = fetch(drive.file, place, bytes, to, own);
      if (good) drive.bytes_read.fetch_add(bytes, std::memory_order_relaxed);
      if (!good && !lost.exchange(true)) {
        std::fprintf(stderr, "cannot read the copy of the model any more, going on without it\n");
      }
    }
    if (!good) {
      good = fetch(drives[0].file, offset, bytes, to, own);
      if (good) drives[0].bytes_read.fetch_add(bytes, std::memory_order_relaxed);
    }
    lock.lock();
    if (!good) job->pending->failed.store(true, std::memory_order_relaxed);
    job->busy--;
    drive.patient -= !is_urgent;
    if (--drive.busy == 0) drive.spent += std::chrono::steady_clock::now() - drive.since;
    finish_if_done(job);
  }
}

Reader::Work::~Work() {
  {
    const std::lock_guard lock(mutex);
    stop = true;
    for (Drive &drive : drives) {
      for (Jobs *queue : {&drive.urgent, &drive.later}) {
        while (!queue->empty()) {
          const auto job = queue->begin();
          job->pending->failed.store(true, std::memory_order_relaxed);
          job->piece.bytes = job->given;  // the threads finish what they have begun
          going.splice(going.end(), *queue, job);
          finish_if_done(job);
        }
      }
    }
  }
  for (Drive &drive : drives) drive.wake.notify_all();
  for (Drive &drive : drives) {
    for (std::thread &thread : drive.threads) thread.join();
  }
  for (const Drive &drive : drives) {  // now that nobody reads: those of the copy may need the file, too
    if (drive.file >= 0) close(drive.file);
  }
}

Reader::Reader(const std::string &path, Setup setup, const Copy *copy) : work_(std::make_unique<Work>()) {
  if (setup.threads < 1 || setup.patient < 1 || setup.largest < 1 || setup.largest > kLargest) {
    throw std::runtime_error("a reader needs threads, and parts of 1 byte to 1 GB");
  }
  Work &work = *work_;
  work.setup = setup;
  const auto size_of = [](Work::Drive &drive, const std::string &name, const File *opened) {
    drive.file = opened != nullptr ? fcntl(opened->id, F_DUPFD_CLOEXEC, 0) : open(name.c_str(), O_RDONLY | O_CLOEXEC);
    if (drive.file < 0) throw std::runtime_error("cannot open " + name);
    struct stat about {};
    if (fstat(drive.file, &about) != 0 || !S_ISREG(about.st_mode) || fcntl(drive.file, F_NOCACHE, 1) != 0) {
      throw std::runtime_error("cannot read " + name);
    }
    return static_cast<uint64_t>(about.st_size);
  };
  work.size = size_of(work.drives[0], path, copy != nullptr ? copy->model.get() : nullptr);
  if (copy != nullptr) {
    const uint64_t size = size_of(work.drives[1], copy->path, copy->file.get());
    uint64_t end = 0;
    for (const Copy::Run &run : copy->runs) {
      const bool inside = run.bytes <= work.size && run.offset <= work.size - run.bytes && run.bytes <= size &&
                          run.place <= size - run.bytes;
      if (run.offset < end || run.bytes == 0 || !inside || run.offset % kBlock != run.place % kBlock) {
        throw std::runtime_error("no such parts in " + copy->path);
      }
      end = run.offset + run.bytes;
    }
    work.runs = copy->runs;
  }
  const size_t drives = copy != nullptr ? 2 : 1, count = static_cast<size_t>(setup.threads);
  const size_t each = (setup.largest + 3 * kBlock - 1) / kBlock * kBlock;
  work.spare.reset(static_cast<char *>(std::aligned_alloc(kBlock, drives * count * each)));
  if (work.spare == nullptr) throw std::runtime_error("no memory for a reader");
  char *spare = work.spare.get();
  for (size_t i = 0; i < drives; i++) {
    Work::Drive &drive = work.drives[i];
    const std::lock_guard lock(work.mutex);  // the threads look at each other's
    drive.threads.reserve(count);
    for (size_t k = 0; k < count; k++, spare += each) {
      drive.threads.emplace_back(&Work::run, &work, std::ref(drive), spare);
    }
  }
}

Reader::~Reader() = default;

void Reader::read(const Piece &piece, Pending &pending, bool urgent) {
  if (piece.bytes == 0) return;
  Work &work = *work_;
  if (piece.bytes > work.size || piece.offset > work.size - piece.bytes) {
    // beyond the end of the file: over before it began, so left stays as it is
    pending.failed.store(true, std::memory_order_release);
    return;
  }
  size_t front = 0;  // for the copy
  uint64_t place = 0;
  const uint64_t there = work.in_copy(piece.offset, place);
  const double share = work.share.load(std::memory_order_relaxed);
  if (share >= 1 && there >= piece.bytes) {
    front = piece.bytes;  // not even the end of a block for the file, which is much slower
  } else if (there > 0 && piece.bytes >= work.setup.divided) {
    front = static_cast<size_t>(static_cast<double>(piece.bytes) * share);
    // ends with a block, so that the two do not need the same one
    const uint64_t end = std::min(piece.offset + front, piece.offset + there) / kBlock * kBlock;
    front = end > piece.offset ? static_cast<size_t>(end - piece.offset) : 0;
  }
  const Piece rest = {piece.offset + front, piece.bytes - front, piece.to + front};
  if (front > 0) work.add(work.drives[1], {{piece.offset, front, piece.to}, &pending, piece.to}, urgent);
  if (rest.bytes > 0) work.add(work.drives[0], {rest, &pending, piece.to}, urgent);
}

void Reader::hurry(const char *to) {
  const std::lock_guard lock(work_->mutex);
  for (Work::Drive &drive : work_->drives) {
    const auto job = std::find_if(drive.later.begin(), drive.later.end(), [&](const Work::Job &each) {
      return each.whole == to && each.given == 0;
    });
    if (job == drive.later.end()) continue;
    drive.urgent.splice(drive.urgent.end(), drive.later, job);
    work_->wake();  // also the other one, which may be able to help
  }
}

bool Reader::drop(Pending &pending) {
  const std::lock_guard lock(work_->mutex);
  const auto mine = [&](const Work::Job &each) { return each.pending == &pending && each.given == 0; };
  std::ptrdiff_t count = 0;
  for (const Work::Drive &drive : work_->drives) {
    count += std::count_if(drive.later.begin(), drive.later.end(), mine);
  }
  if (count == 0 || count != pending.left.load(std::memory_order_relaxed)) return false;
  for (Work::Drive &drive : work_->drives) {
    drive.later.remove_if([&](const Work::Job &each) {
      if (!mine(each)) return false;
      drive.waiting -= each.piece.bytes;
      return true;
    });
  }
  for (; count > 0; count--) take_off(pending);
  work_->wake();
  return true;
}

size_t Reader::waiting() const {
  const std::lock_guard lock(work_->mutex);
  size_t bytes = 0;
  for (const Work::Drive &drive : work_->drives) {
    for (const Work::Job &job : drive.later) bytes += job.piece.bytes - job.given;
  }
  return bytes;
}

bool Reader::wait(Pending &pending, int spin_us) {
  const auto left = [&] { return pending.left.load(std::memory_order_acquire) > 0; };
  const auto start = std::chrono::steady_clock::now();
  while (left() && std::chrono::steady_clock::now() - start < std::chrono::microseconds(spin_us)) {
    __asm__ volatile("yield");
  }
  for (;;) {
    // in this order: a piece that arrives in between changes finished, and we do not sleep
    const uint32_t seen = finished.load(std::memory_order_acquire);
    if (!left()) break;
    finished.wait(seen, std::memory_order_acquire);
  }
  return !pending.failed.load(std::memory_order_relaxed);
}

uint64_t Reader::bytes_of_copy() const { return work_->drives[1].bytes_read.load(std::memory_order_relaxed); }

uint64_t Reader::bytes_read() const {
  return work_->drives[0].bytes_read.load(std::memory_order_relaxed) + bytes_of_copy();
}

void Reader::divide(double share) { work_->share.store(share, std::memory_order_relaxed); }

double Reader::balance() {
  const std::lock_guard lock(work_->mutex);
  std::array<double, 2> speeds{};
  for (size_t i = 0; i < speeds.size(); i++) {
    const Work::Drive &drive = work_->drives[i];
    std::chrono::duration<double> spent = drive.spent;
    if (drive.busy > 0) spent += std::chrono::steady_clock::now() - drive.since;
    const auto bytes = static_cast<double>(drive.bytes_read.load(std::memory_order_relaxed));
    if (spent.count() > work_->setup.known) speeds[i] = bytes / spent.count();
  }
  if (speeds[0] > 0 && speeds[1] > 0) {
    const double part = speeds[1] / (speeds[0] + speeds[1]);
    divide(part < kLeastShare ? 0 : part > 1 - kLeastShare ? 1 : part);
    work_->speed = speeds[1] / speeds[0];
  }
  return work_->share.load(std::memory_order_relaxed);
}

}  // namespace rowhide
