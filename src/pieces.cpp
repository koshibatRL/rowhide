#include "pieces.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <libproc.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace rowhide {
namespace {

constexpr size_t kPart = 8 << 20, kPage = 16384, kBlock = 4096;
// A part with more pieces than this is scattered. On my SSD, 1 MB in up to 4 pieces takes as long as in
// one, about 0.5 ms. 1 MB in 65 to 128 pieces takes 1 ms, and in 129 to 256 pieces 4 ms.
constexpr size_t kMany = 32;
constexpr size_t kFirst = 8;          // parts that show whether it is of any use
constexpr uint64_t kLeast = 1 << 30;  // bytes that stay free on the SSD
constexpr char kKind[8] = {'R', 'o', 'w', 'h', 'T', 'i', 'd', '1'};

// The beginning of the copy of a part
struct Head {
  char kind[8];
  uint64_t file, size;     // the number of the file, and its bytes
  uint64_t offset, bytes;  // of the part
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> sum;  // of all this and the part
};

struct Free {
  void operator()(char *memory) const { std::free(memory); }
};
using Bytes = std::unique_ptr<char, Free>;
Bytes make_bytes() {
  void *memory = nullptr;
  if (posix_memalign(&memory, kPage, kPage + kPart) != 0) throw std::bad_alloc();
  std::memset(memory, 0, kPage + kPart);
  return Bytes(static_cast<char *>(memory));
}

std::runtime_error cannot(const std::string &what, const std::string &path) {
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
  bool read(char *to, size_t bytes, uint64_t offset) const {
    while (bytes > 0) {
      const ssize_t got = pread(id, to, bytes, static_cast<off_t>(offset));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) return false;
      to += got, offset += static_cast<uint64_t>(got), bytes -= static_cast<size_t>(got);
    }
    return true;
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

// Next to the file itself, also if the path is only a link to it
std::string name_of_copy(const std::string &path) {
  const std::unique_ptr<char, decltype(&std::free)> real(realpath(path.c_str(), nullptr), std::free);
  return (real ? std::string(real.get()) : path) + ".tidy";
}

bool others_use(const std::string &path) {
  std::array<pid_t, 64> found;
  const int bytes = proc_listpidspath(PROC_ALL_PIDS, 0, path.c_str(), PROC_LISTPIDSPATH_EXCLUDE_EVTONLY,
                                      found.data(), sizeof(found));
  const auto count = bytes > 0 ? static_cast<size_t>(bytes) / sizeof(pid_t) : 0;
  return std::any_of(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(std::min(count, found.size())),
                     [](pid_t each) { return each != 0 && each != getpid(); });
}

void add_up(const char *part, Head &head) {
  CC_SHA256_CTX sum;
  CC_SHA256_Init(&sum);
  CC_SHA256_Update(&sum, &head, offsetof(Head, sum));
  CC_SHA256_Update(&sum, part, static_cast<CC_LONG>(head.bytes));
  CC_SHA256_Final(head.sum.data(), &sum);
}

// If an earlier tidy() has stopped in the middle, the part that it was at may be missing. The copy is
// whole if so, because the part only goes when the copy is on the SSD.
void repair(const File &file, const File &copy, char *memory) {
  Head head;
  if (copy.size() < kPage || !copy.read(memory, kPage, 0)) return;
  std::memcpy(&head, memory, sizeof(head));
  if (std::memcmp(head.kind, kKind, sizeof(kKind)) != 0 || head.file != file.about.st_ino ||
      head.size != file.size() || head.bytes > kPart || head.offset > file.size() - head.bytes) {
    return;
  }
  Head right = head;
  if (!copy.read(memory + kPage, head.bytes, kPage)) return;
  add_up(memory + kPage, right);
  if (right.sum != head.sum) return;
  file.write(memory + kPage, head.bytes, head.offset);
  file.settle();
}

}  // namespace

bool is_half_tidy(const std::string &path) { return access(name_of_copy(path).c_str(), F_OK) == 0; }

double scattered(const std::string &path) {
  constexpr uint64_t kSample = 128;  // parts
  const File file(path, O_RDONLY);
  const uint64_t parts = file.size() / kPart, step = std::max<uint64_t>(parts / kSample, 1);
  size_t all = 0, many = 0;
  for (uint64_t i = 0; i < parts; i += step) {
    const size_t pieces = file.pieces(i * kPart, (i + 1) * kPart);
    if (pieces == 0) return 0;
    all++, many += pieces > kMany;
  }
  return all == 0 ? 0 : static_cast<double>(many) / static_cast<double>(all);
}

Tidied tidy(const std::string &path, const std::function<void(double)> &progress) {
  const File file(path, O_RDWR);
  if (!S_ISREG(file.about.st_mode)) throw std::runtime_error(path + " is not a file");
  if (others_use(path)) throw std::runtime_error("another program uses " + path);
  const std::string name = name_of_copy(path);
  const File copy(name, O_RDWR | O_CREAT | O_NOFOLLOW);
  const Bytes ours = make_bytes(), back = make_bytes();
  repair(file, copy, ours.get());

  Tidied done;
  size_t was = 0, is = 0;  // pieces of the parts that are written again
  for (uint64_t at = 0; at < file.size(); at += kPart) {
    const auto bytes = static_cast<size_t>(std::min<uint64_t>(kPart, file.size() - at));
    const size_t before = file.pieces(at, at + bytes);
    if (before == 0) throw cannot("see the pieces of", path);
    if (progress) progress(static_cast<double>(at) / static_cast<double>(file.size()));
    done.before += before;
    struct statfs disk;
    done.over = done.over && fstatfs(file.id, &disk) == 0 && disk.f_bavail * disk.f_bsize > kLeast;
    if (!done.over || before <= kMany || bytes % kBlock != 0) {
      done.after += before;
      continue;
    }
    // First a copy, then a hole in the file, then the same bytes there again: the system looks for
    // new places for them, and prefers large ones.
    char *const part = ours.get() + kPage;
    if (!file.read(part, bytes, at)) throw cannot("read", path);
    Head head{{}, file.about.st_ino, file.size(), at, bytes, {}};
    std::memcpy(head.kind, kKind, sizeof(kKind));
    add_up(part, head);
    std::memcpy(ours.get(), &head, sizeof(head));
    copy.write(ours.get(), kPage + bytes, 0);
    copy.settle();
    fpunchhole_t hole{0, 0, static_cast<off_t>(at), static_cast<off_t>(bytes)};
    if (fcntl(file.id, F_PUNCHHOLE, &hole) != 0) throw cannot("write anew", path);
    file.write(part, bytes, at);
    file.settle();
    if (!file.read(back.get(), bytes, at) || std::memcmp(back.get(), part, bytes) != 0) {
      throw std::runtime_error("the SSD does not give back what was written; the right bytes are in " + name);
    }
    const size_t after = file.pieces(at, at + bytes);
    done.after += after, done.written++, was += before, is += after;
    if (done.written >= kFirst && is > was / 2) done.over = false;
  }
  // As the bytes are the same, it is no new file for those who look at its time.
  const std::array<timespec, 2> times = {file.about.st_atimespec, file.about.st_mtimespec};
  futimens(file.id, times.data());
  file.settle();
  unlink(name.c_str());
  return done;
}

}  // namespace rowhide
