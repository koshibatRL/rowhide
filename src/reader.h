// Reads pieces of a file from the SSD into memory, many at once and without the page cache.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rowhide {

struct File;  // file.h

// Counts pieces that are still on their way, or the halves of one that two SSDs read.
struct Pending {
  std::atomic<int> left{0};
  std::atomic<bool> failed{false};
};

struct Piece {
  uint64_t offset;  // in the file; need not be a multiple of anything
  size_t bytes;
  char *to;         // stays valid until the piece has arrived
};

// The same file on a second SSD, or only parts of it, see copy.h.
struct Copy {
  struct Run {
    uint64_t offset, bytes;  // in the file
    uint64_t place;          // of the same bytes in the copy; as far into a block of 4096 as the offset
  };
  std::string path;
  std::vector<Run> runs;  // in rising order, and none touches the next one
  // The copy and the model that somebody has compared and still holds open, so that nobody can put another
  // file there before the reader has them, and rowhide tidy leaves them alone.
  std::shared_ptr<const File> file{}, model{};
};

// With a copy, two SSDs bring a piece together: one its beginning, the other the rest. If one needs much
// longer for what it has to do than the other, that one helps. If the copy cannot be read any more, for
// example because somebody has pulled the plug, the file alone does the rest.
class Reader {
 public:
  // How the reader works. The defaults come from measurements on an M2 Pro.
  struct Setup {
    int threads = 8;
    size_t largest = 1 << 20;  // bytes that one thread asks the SSD for at once
    int patient = 3;           // threads that may work on pieces that are not urgent
    // For two SSDs. Each has as many threads as above.
    size_t divided = 128 << 10;  // smaller pieces stay whole
    // One SSD helps the other one if that needs longer for what waits for it than the first one for this.
    size_t help = 4 << 20;
    double known = 0.01;  // seconds that each has to read before balance() believes its speed
  };

  // Throws std::runtime_error.
  Reader(const std::string &path, Setup setup, const Copy *copy = nullptr);
  ~Reader();  // waits for the pieces that a thread has begun, forgets the others

  // Never blocks for the SSD. Adds one to pending.left before it returns, or two for two SSDs, and
  // takes them off once all bytes are there and visible to whoever then reads left with
  // memory_order_acquire. Urgent pieces overtake all that are not and that no thread has begun. Any
  // thread may call it.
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
  uint64_t bytes_of_copy() const;  // those of them that came from the copy

  // From now on, the copy brings this share of a piece, if it has that. A half at first.
  void divide(double share);
  // The same with the share that lets both end at once, if they stay as fast as they were so far
  // while they had something to do. Returns it. Changes nothing if one of them has hardly read yet.
  // One that would get less than a tenth gets nothing: a piece would wait for it longer than it helps.
  double balance();

 private:
  struct Work;
  std::unique_ptr<Work> work_;
};

}  // namespace rowhide
