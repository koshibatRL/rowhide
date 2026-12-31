// Files that are read and written without the page cache, with an error for all that goes wrong.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

namespace rowhide {

struct Free {
  void operator()(char *memory) const { std::free(memory); }
};
using Bytes = std::unique_ptr<char, Free>;
inline Bytes make_bytes(size_t count) {
  void *memory = nullptr;
  if (posix_memalign(&memory, 16384, count) != 0) throw std::bad_alloc();
  std::memset(memory, 0, count);
  return Bytes(static_cast<char *>(memory));
}

inline std::runtime_error cannot(const std::string &what, const std::string &path) {
  return std::runtime_error("cannot " + what + " " + path + ": " + std::strerror(errno));
}

struct File {
  std::string path;
  int id;
  struct stat about {};

  File(const std::string &name, int how) : path(name), id(open(name.c_str(), how | O_CLOEXEC, 0600)) {
    if (id < 0 || fstat(id, &about) != 0) {
      const auto error = cannot("open", path);
      if (id >= 0) close(id);
      throw error;
    }
    fcntl(id, F_NOCACHE, 1);
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
  ~File() { close(id); }

  uint64_t size() const { return static_cast<uint64_t>(about.st_size); }
  struct stat now() const {
    struct stat found {};
    if (fstat(id, &found) != 0) throw cannot("look at", path);
    return found;
  }
  void read(char *to, size_t bytes, uint64_t offset) const {
    while (bytes > 0) {
      const ssize_t got = pread(id, to, bytes, static_cast<off_t>(offset));
      if (got < 0 && errno == EINTR) continue;
      if (got == 0) errno = EIO;  // the file has become shorter
      if (got <= 0) throw cannot("read", path);
      to += got, offset += static_cast<uint64_t>(got), bytes -= static_cast<size_t>(got);
    }
  }
  void write(const char *from, size_t bytes, uint64_t offset) const {
    for (int tries = 0; bytes > 0;) {
      const ssize_t done = pwrite(id, from, bytes, static_cast<off_t>(offset));
      if (done < 0 && errno == ENOSPC && ++tries < 100) {
        usleep(100'000);  // another program was faster, and may give some of it back
        continue;
      }
      if (done < 0 && errno != EINTR) throw cannot("write into", path);
      if (done > 0) from += done, offset += static_cast<uint64_t>(done), bytes -= static_cast<size_t>(done);
    }
  }
  // Until it is on the SSD, whatever happens to the computer
  void settle() const {
    if (fcntl(id, F_FULLFSYNC) != 0) throw cannot("write into", path);
  }
  // Holes, where there is nothing on the SSD, do not count. 0 if the system does not tell.
  size_t pieces(uint64_t from, uint64_t to) const {
    size_t count = 0;
    for (off_t last = -1; from < to;) {
      log2phys place{0, static_cast<off_t>(to - from), static_cast<off_t>(from)};
      if (fcntl(id, F_LOG2PHYS_EXT, &place) != 0 || place.l2p_contigbytes <= 0) {
        const off_t data = lseek(id, static_cast<off_t>(from), SEEK_DATA);
        if (data < 0 && errno == ENXIO) break;  // nothing but a hole up to the end
        if (data <= static_cast<off_t>(from)) return 0;
        from = static_cast<uint64_t>(data);
        continue;
      }
      count += place.l2p_devoffset != last;
      last = place.l2p_devoffset + place.l2p_contigbytes, from += static_cast<uint64_t>(place.l2p_contigbytes);
    }
    return std::max<size_t>(count, 1);
  }
};

}  // namespace rowhide
