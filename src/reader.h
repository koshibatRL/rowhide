// Reads pieces of a file from the SSD into memory, many at once and without the page cache.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace rowhide {

// Counts pieces that are still on their way. The reader takes one off for each piece it has read.
struct Pending {
  std::atomic<int> left{0};
  std::atomic<bool> failed{false};
};

struct Piece {
  uint64_t offset;  // in the file; need not be a multiple of anything
  size_t bytes;
  char *to;         // stays valid until the piece has arrived
};

class Reader {
 public:
  // How the reader works. The defaults come from measurements on an M2 Pro.
  struct Setup {
    int threads = 8;
    size_t largest = 1 << 20;  // bytes that one thread asks the SSD for at once
    int patient = 3;           // threads that may work on pieces that are not urgent
  };

  Reader(const std::string &path, Setup setup);  // throws std::runtime_error
  ~Reader();  // waits for the pieces that a thread has begun, forgets the others

  // Never blocks for the SSD. Adds one to pending.left before it returns, and takes it off once
  // all bytes are there and visible to whoever then reads left with memory_order_acquire. Urgent
  // pieces overtake all that are not and that no thread has begun. Any thread may call it.
  void read(const Piece &piece, Pending &pending, bool urgent);

  // Makes a piece urgent that was not, if no thread has begun it. Harmless otherwise.
  void hurry(const char *to);

  // Forgets all pieces that pending counts, if none of them was urgent and no thread has begun one.
  // Says whether it did. Then nothing is left, and nobody writes into the memory any more.
  bool drop(Pending &pending);

  // The bytes that no thread has asked the SSD for yet, of all pieces that are not urgent.
  size_t waiting() const;

  // Waits until none is left, without sleeping for the first spin_us. Returns false if one failed.
  static bool wait(Pending &pending, int spin_us);

  uint64_t bytes_read() const;  // since the start

 private:
  struct Work;
  std::unique_ptr<Work> work_;
};

}  // namespace rowhide
