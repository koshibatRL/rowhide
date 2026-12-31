#include "reader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace rowhide {
namespace {

// F_NOCACHE alone is not enough: macOS copies a read through the page cache if the place in the
// file or in memory is not a multiple of this, and forgets only the first megabyte of it again.
constexpr size_t kBlock = 4096;
constexpr size_t kLargest = 1 << 30;  // a read of 2 GB or more is an error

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
    size_t given = 0;  // bytes that threads have begun or finished
    int busy = 0;      // threads that read a part of it now
  };
  using Jobs = std::list<Job>;  // because a job must stay in its place when it changes the queue

  ~Work();
  void run(char *spare);
  void finish_if_done(Jobs::iterator job);  // a job in going

  Setup setup;
  int file = -1;
  uint64_t size = 0;
  std::atomic<uint64_t> bytes_read{0};
  std::unique_ptr<char, decltype(&std::free)> spare{nullptr, std::free};
  std::vector<std::thread> threads;

  std::mutex mutex;  // for all below
  std::condition_variable wake;
  Jobs urgent, later;
  Jobs going;  // no part of these is left to begin
  int patient = 0;  // threads that work on pieces that are not urgent
  bool stop = false;
};

void Reader::Work::finish_if_done(Jobs::iterator job) {
  if (job->busy > 0 || job->given < job->piece.bytes) return;
  take_off(*job->pending);
  going.erase(job);
}

void Reader::Work::run(char *own) {
  std::unique_lock lock(mutex);
  for (;;) {
    // The SSD divides its time among all reads. So only a few are for later, or urgent ones would crawl.
    const auto may_wait = [&] { return !later.empty() && patient < setup.patient; };
    wake.wait(lock, [&] { return stop || !urgent.empty() || may_wait(); });
    if (stop) return;
    const bool is_urgent = !urgent.empty();
    Jobs &queue = is_urgent ? urgent : later;
    const auto job = queue.begin();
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
    patient += !is_urgent;
    if (job->given == job->piece.bytes) going.splice(going.end(), queue, job);
    if (!urgent.empty() || may_wait()) wake.notify_one();  // nobody may have been free to begin it
    lock.unlock();
    const bool good = fetch(file, offset, bytes, to, own);
    if (good) bytes_read.fetch_add(bytes, std::memory_order_relaxed);
    lock.lock();
    if (!good) job->pending->failed.store(true, std::memory_order_relaxed);
    job->busy--;
    patient -= !is_urgent;
    finish_if_done(job);
  }
}

Reader::Work::~Work() {
  {
    const std::lock_guard lock(mutex);
    stop = true;
    for (Jobs *queue : {&urgent, &later}) {
      while (!queue->empty()) {
        const auto job = queue->begin();
        job->pending->failed.store(true, std::memory_order_relaxed);
        job->piece.bytes = job->given;  // the threads finish what they have begun
        going.splice(going.end(), *queue, job);
        finish_if_done(job);
      }
    }
  }
  wake.notify_all();
  for (std::thread &thread : threads) thread.join();
  if (file >= 0) close(file);
}

Reader::Reader(const std::string &path, Setup setup) : work_(std::make_unique<Work>()) {
  if (setup.threads < 1 || setup.patient < 1 || setup.largest < 1 || setup.largest > kLargest) {
    throw std::runtime_error("a reader needs threads, and parts of 1 byte to 1 GB");
  }
  Work &work = *work_;
  work.setup = setup;
  work.file = open(path.c_str(), O_RDONLY);
  if (work.file < 0) throw std::runtime_error("cannot open " + path);
  struct stat about {};
  if (fstat(work.file, &about) != 0 || !S_ISREG(about.st_mode) ||
      fcntl(work.file, F_NOCACHE, 1) != 0) {
    throw std::runtime_error("cannot read " + path);
  }
  work.size = static_cast<uint64_t>(about.st_size);
  const auto count = static_cast<size_t>(setup.threads);
  const size_t each = (setup.largest + 3 * kBlock - 1) / kBlock * kBlock;
  work.spare.reset(static_cast<char *>(std::aligned_alloc(kBlock, count * each)));
  if (work.spare == nullptr) throw std::runtime_error("no memory for a reader");
  work.threads.reserve(count);
  for (size_t i = 0; i < count; i++) {
    work.threads.emplace_back(&Work::run, &work, work.spare.get() + i * each);
  }
}

Reader::~Reader() = default;

void Reader::read(const Piece &piece, Pending &pending, bool urgent) {
  if (piece.bytes == 0) return;
  if (piece.bytes > work_->size || piece.offset > work_->size - piece.bytes) {
    // beyond the end of the file: over before it began, so left stays as it is
    pending.failed.store(true, std::memory_order_release);
    return;
  }
  Work::Jobs job;
  job.push_back({piece, &pending});
  {
    const std::lock_guard lock(work_->mutex);
    pending.left.fetch_add(1, std::memory_order_relaxed);
    Work::Jobs &queue = urgent ? work_->urgent : work_->later;
    queue.splice(queue.end(), job);
  }
  const size_t parts = piece.bytes / work_->setup.largest + 1;
  for (size_t i = 0; i < std::min(parts, work_->threads.size()); i++) work_->wake.notify_one();
}

void Reader::hurry(const char *to) {
  const std::lock_guard lock(work_->mutex);
  Work::Jobs &later = work_->later;
  const auto job = std::find_if(later.begin(), later.end(), [&](const Work::Job &each) {
    return each.piece.to == to && each.given == 0;
  });
  if (job == later.end()) return;
  work_->urgent.splice(work_->urgent.end(), later, job);
  work_->wake.notify_one();
}

bool Reader::drop(Pending &pending) {
  const std::lock_guard lock(work_->mutex);
  Work::Jobs &later = work_->later;
  const auto mine = [&](const Work::Job &each) { return each.pending == &pending && each.given == 0; };
  const auto count = std::count_if(later.begin(), later.end(), mine);
  if (count == 0 || count != pending.left.load(std::memory_order_relaxed)) return false;
  later.remove_if(mine);
  for (auto i = count; i > 0; i--) take_off(pending);
  return true;
}

size_t Reader::waiting() const {
  const std::lock_guard lock(work_->mutex);
  size_t bytes = 0;
  for (const Work::Job &job : work_->later) bytes += job.piece.bytes - job.given;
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

uint64_t Reader::bytes_read() const { return work_->bytes_read.load(std::memory_order_relaxed); }

}  // namespace rowhide
