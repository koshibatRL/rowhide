#include "pieces.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <libproc.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/xattr.h>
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
// A part is scattered if its pieces are smaller than this on average. On my SSD, 1 MB in up to 4 pieces
// takes as long as in one, about 0.5 ms. 1 MB in 65 to 128 pieces takes 1 ms, and in 129 to 256 pieces 4 ms.
constexpr size_t kSmall = 256 << 10;
constexpr size_t kFirst = 8;          // parts that show whether it is of any use
constexpr uint64_t kLeast = 1 << 30;  // bytes that stay free on the SSD
constexpr char kKind[8] = {'R', 'o', 'w', 'h', 'T', 'i', 'd', '2'};
constexpr const char *kMissing = "rowhide.tidy";  // the attribute of a file that may lack a part: its Head

// What belongs into a part. The copy of the part begins with it.
struct Head {
  char kind[8];
  uint64_t size;           // of the file
  uint64_t offset, bytes;  // of the part
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> sum;  // of all this and the part
  bool operator==(const Head &) const = default;
};
static_assert(sizeof(Head) == 64);  // without gaps

struct Free {
  void operator()(char *memory) const { std::free(memory); }
};
using Bytes = std::unique_ptr<char, Free>;
Bytes make_bytes(size_t count) {
  void *memory = nullptr;
  if (posix_memalign(&memory, kPage, count) != 0) throw std::bad_alloc();
  std::memset(memory, 0, count);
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

// Next to the file itself, also if the path is only a link to it
std::string name_of_copy(const std::string &path) {
  const std::unique_ptr<char, decltype(&std::free)> real(realpath(path.c_str(), nullptr), std::free);
  return (real ? std::string(real.get()) : path) + ".tidy";
}

bool same(const struct stat &a, const struct stat &b) {
  return a.st_size == b.st_size && a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec &&
         a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec;
}

// Goes in the end, unless a part may be missing in the file.
struct Copy : File {
  bool needed = true;
  explicit Copy(const std::string &name) : File(name, O_RDWR | O_CREAT | O_NOFOLLOW) {
    if (flock(id, LOCK_EX | LOCK_NB) != 0) {
      if (errno == EWOULDBLOCK) throw std::runtime_error("rowhide tidy already runs for this file");
      const std::runtime_error error = cannot("lock", path);
      if (size() == 0) unlink(name.c_str());
      throw error;
    }
    if (fstat(id, &about) != 0) throw cannot("open", path);  // again, as nobody else changes it now
    needed = size() > 0;
    struct stat now {};
    if (stat(name.c_str(), &now) != 0 || now.st_ino != about.st_ino) {  // the other took it away just now
      throw std::runtime_error("rowhide tidy has just ended for this file, so try again");
    }
  }
  Copy(const Copy &) = delete;
  Copy &operator=(const Copy &) = delete;
  ~Copy() {
    if (!needed) unlink(path.c_str());
  }
};

bool others_use(const std::string &path) {
  std::array<pid_t, 64> found;
  const int bytes = proc_listpidspath(PROC_ALL_PIDS, 0, path.c_str(), PROC_LISTPIDSPATH_EXCLUDE_EVTONLY,
                                      found.data(), sizeof(found));
  if (bytes < 0) throw cannot("see who uses", path);
  const size_t count = std::min(static_cast<size_t>(bytes) / sizeof(pid_t), found.size());
  return std::any_of(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(count),
                     [](pid_t each) { return each != 0 && each != getpid(); });
}

Head head_of(const char *part, uint64_t size, uint64_t offset, uint64_t bytes) {
  Head head{{}, size, offset, bytes, {}};
  std::memcpy(head.kind, kKind, sizeof(kKind));
  CC_SHA256_CTX sum;
  CC_SHA256_Init(&sum);
  CC_SHA256_Update(&sum, &head, offsetof(Head, sum));
  CC_SHA256_Update(&sum, part, static_cast<CC_LONG>(bytes));
  CC_SHA256_Final(head.sum.data(), &sum);
  return head;
}

bool is_head(const Head &head) {
  return std::memcmp(head.kind, kKind, sizeof(kKind)) == 0 && head.bytes > 0 && head.bytes <= kPart &&
         head.offset < head.size && head.bytes <= head.size - head.offset;
}

std::runtime_error spoiled(const std::string &copy) {
  return std::runtime_error("the SSD does not give back what was written; the right bytes are in " + copy);
}

// If an earlier tidy() has stopped in the middle, the part that it was at may be missing. Returns whether
// it had to write into the file.
bool repair(const File &file, const Copy &copy) {
  Head missing{}, kept{};
  const ssize_t found = fgetxattr(file.id, kMissing, &missing, sizeof(missing), 0, 0);
  if (found < 0 && errno != ENOATTR && errno != ENOTSUP) throw cannot("read the attributes of", file.path);
  const bool marked = found == static_cast<ssize_t>(sizeof(missing)) && is_head(missing);
  const Bytes page = make_bytes(kPage), part = make_bytes(kPart), old = make_bytes(kPart);
  if (copy.size() >= sizeof(kept)) {
    copy.read(page.get(), std::min<size_t>(copy.size(), kPage), 0);
    std::memcpy(&kept, page.get(), sizeof(kept));
  }
  bool whole = is_head(kept) && copy.size() >= kPage + kept.bytes;
  if (whole) {
    copy.read(part.get(), kept.bytes, kPage);
    whole = head_of(part.get(), kept.size, kept.offset, kept.bytes) == kept;
  }
  const auto fits = [&](const Head &head) {  // whether this part of the file is there
    if (head.size != file.size()) return false;
    file.read(old.get(), head.bytes, head.offset);
    return head_of(old.get(), head.size, head.offset, head.bytes) == head;
  };
  const std::string remove = "run: xattr -d " + std::string(kMissing) + " \"" + file.path + "\"";
  const std::string by_hand = copy.size() == 0 ? remove : "delete " + copy.path + (found < 0 ? "" : " and " + remove);
  if (!whole && (!marked || fits(missing))) {
    // If it stopped while it wrote the copy, the file still has the part that the beginning of the copy
    // tells, whether that is the old or the new one. Without that, nobody knows.
    if ((marked || found < 0) && (copy.size() == 0 || (is_head(kept) && fits(kept)))) return false;
    throw std::runtime_error(
        file.path + " may lack a part, because rowhide tidy was stopped" +
        (copy.size() == 0 ? "" : ", and the copy of it, " + copy.path + ", is damaged, or something else") +
        ". Compare the SHA-256 of the file with that of the original. If it is the same, " + by_hand +
        ". If not, download the model again");
  }
  // The attribute gets lost on the way through some other file systems, or may be that of the part before.
  if (!marked || (whole && !(kept == missing) && fits(missing))) missing = kept;
  if (fits(missing)) return false;

  const std::runtime_error changed(
      file.path +
      (copy.size() == 0 ? " had another size when rowhide tidy was stopped"
                        : " does not fit " + copy.path + ", which rowhide tidy left there when it was stopped") +
      ". If you have another file under this name now and it is complete, " + by_hand +
      ". If not, download the model again");
  if (missing.size != file.size()) throw changed;
  if (!whole || !(kept == missing)) {
    throw std::runtime_error("a part of " + file.path + " is missing, because rowhide tidy was stopped. The copy of " +
                             "it is not in " + copy.path + ". Put it back there, or download the model again");
  }
  // Only what tidy() has left there: a hole, or some of the right bytes
  const std::array<char, kBlock> nothing{};
  for (size_t at = 0; at < missing.bytes; at += kBlock) {
    const size_t bytes = std::min<size_t>(kBlock, missing.bytes - at);
    if (std::memcmp(&old.get()[at], &part.get()[at], bytes) != 0 &&
        std::memcmp(&old.get()[at], nothing.data(), bytes) != 0) {
      throw changed;
    }
  }
  file.write(part.get(), missing.bytes, missing.offset);
  file.settle();
  if (!fits(missing)) throw spoiled(copy.path);
  return true;
}

}  // namespace

bool is_half_tidy(const std::string &path) {
  return access(name_of_copy(path).c_str(), F_OK) == 0 || getxattr(path.c_str(), kMissing, nullptr, 0, 0, 0) >= 0;
}

double scattered(const std::string &path) {
  constexpr uint64_t kSample = 128;  // parts
  const File file(path, O_RDONLY);
  const uint64_t parts = file.size() / kPart, step = std::max<uint64_t>(parts / kSample, 1);
  size_t all = 0, many = 0;
  for (uint64_t i = 0; i < parts; i += step) {
    const size_t pieces = file.pieces(i * kPart, (i + 1) * kPart);
    if (pieces == 0) return 0;
    all++, many += pieces * kSmall > kPart;
  }
  return all == 0 ? 0 : static_cast<double>(many) / static_cast<double>(all);
}

Tidied tidy(const std::string &path, const std::function<bool(double)> &progress, size_t part_bytes) {
  if (part_bytes == 0 || part_bytes > kPart || part_bytes % kPage != 0) throw std::runtime_error("no such part");
  const File file(path, O_RDWR);
  if (!S_ISREG(file.about.st_mode)) throw std::runtime_error(path + " is not a file");
  // First the copy, then a look at who uses the file. Rowhide opens the file first, and then looks
  // for the copy. So at least one of both notices the other.
  Copy copy(name_of_copy(path));
  if (others_use(path)) throw std::runtime_error("another program uses " + path);
  const std::runtime_error foreign("another program has written into " + path + " meanwhile");
  const struct stat begin = file.now();
  if (begin.st_size != file.about.st_size) throw foreign;
  const bool repaired = repair(file, copy);
  struct stat last_change = repaired ? file.now() : begin;  // by us
  copy.needed = false;
  if (fremovexattr(file.id, kMissing, 0) != 0 && errno != ENOATTR && errno != ENOTSUP) {
    throw cannot("change the attributes of", path);
  }

  const Bytes ours = make_bytes(kPage + part_bytes), back = make_bytes(part_bytes);
  char *const part = ours.get() + kPage;
  Tidied done;
  size_t was = 0, is = 0;  // pieces of the parts that are written again
  for (uint64_t at = 0; at < file.size(); at += part_bytes) {
    const auto bytes = static_cast<size_t>(std::min<uint64_t>(part_bytes, file.size() - at));
    const size_t before = file.pieces(at, at + bytes);
    if (before == 0) throw cannot("see the pieces of", path);
    done.before += before;
    if (progress && !progress(static_cast<double>(at) / static_cast<double>(file.size()))) done.over = false;
    struct statfs disk {};
    done.over = done.over && fstatfs(file.id, &disk) == 0 && disk.f_bavail * disk.f_bsize > kLeast;
    if (!done.over || before * kSmall <= bytes || before == 1 || bytes % kBlock != 0) {
      done.after += before;
      continue;
    }
    // First a copy, then a hole in the file, then the same bytes there again: the system looks for
    // new places for them, and prefers large ones.
    file.read(part, bytes, at);
    const Head head = head_of(part, file.size(), at, bytes);
    std::memcpy(ours.get(), &head, sizeof(head));
    copy.write(ours.get(), kPage + bytes, 0);
    copy.settle();
    copy.needed = true;
    if (fsetxattr(file.id, kMissing, &head, sizeof(head), 0, 0) != 0) {
      copy.needed = false;
      throw cannot("change the attributes of", path);
    }
    const auto nothing_missing = [&] {
      if (fremovexattr(file.id, kMissing, 0) != 0) throw cannot("change the attributes of", path);
      copy.needed = false;
    };
    const auto is_there = [&] {
      file.read(back.get(), bytes, at);
      if (std::memcmp(back.get(), part, bytes) != 0) return false;
      nothing_missing();
      return true;
    };
    if (!same(file.now(), last_change)) {
      nothing_missing();
      throw foreign;
    }
    fpunchhole_t hole{0, 0, static_cast<off_t>(at), static_cast<off_t>(bytes)};
    if (fcntl(file.id, F_PUNCHHOLE, &hole) != 0) {
      const std::runtime_error error = cannot("write anew", path);
      is_there();  // probably all of it, as there is no hole
      throw error;
    }
    try {
      file.write(part, bytes, at);
      last_change = file.now();
      file.settle();
    } catch (const std::runtime_error &error) {
      throw std::runtime_error(std::string(error.what()) + ". A part of the file is missing now, so no program can " +
                               "use it. The part is in " + copy.path + ". Make some room on the SSD, and start " +
                               "rowhide tidy again");
    }
    if (!is_there()) throw spoiled(copy.path);
    const size_t after = file.pieces(at, at + bytes);
    done.after += after, done.written++, was += before, is += after;
    if (done.written >= kFirst && is > was / 2) done.over = false;
  }
  // As the bytes are the same, it is no new file for those who look at its time.
  const std::array<timespec, 2> times = {begin.st_atimespec, begin.st_mtimespec};
  if (same(file.now(), last_change)) futimens(file.id, times.data());
  file.settle();
  return done;
}

}  // namespace rowhide
