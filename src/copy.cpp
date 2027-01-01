#include "copy.h"

#include <CommonCrypto/CommonDigest.h>
#include <sys/mount.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "file.h"
#include "pieces.h"
#include "watch.h"

namespace rowhide {
namespace {

constexpr size_t kBlock = 4096, kPart = 8 << 20;
constexpr uint64_t kMost = 1 << 24;   // runs
constexpr uint64_t kSamples = 64;     // blocks, about, that also a small copy has to have right
constexpr char kKind[8] = {'R', 'o', 'w', 'h', 'C', 'o', 'p', '1'};

// The copy begins with this and the runs. It gets there last, so what is not complete has none.
struct Head {
  char kind[8];
  uint64_t size;  // of the model
  uint64_t runs;
  uint64_t all;   // the size of the copy
  int64_t date;   // of the model, see date_of()
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> sum;  // of all this, the runs, and the head of the model
};
static_assert(sizeof(Head) == 72 && sizeof(Copy::Run) == 24);  // without gaps

uint64_t up_to_block(uint64_t bytes) { return (bytes + kBlock - 1) / kBlock * kBlock; }

// In hundredths of a second, because exFAT keeps no more
int64_t date_of(const struct stat &about) {
  return int64_t{about.st_mtimespec.tv_sec} * 100 + about.st_mtimespec.tv_nsec / 10'000'000;
}

// Where the first matrix begins, and the settings end
uint64_t start_of(const Gguf &file) {
  uint64_t start = UINT64_MAX;
  for (const Tensor &each : file.tensors()) start = std::min(start, each.offset);
  if (start > uint64_t{1} << 30) throw std::runtime_error("a strange model");  // or one without matrices
  return start;
}

void sign(Head &head, const std::vector<Copy::Run> &runs, const File &model, uint64_t start) {
  CC_SHA256_CTX sum;
  CC_SHA256_Init(&sum);
  CC_SHA256_Update(&sum, &head, offsetof(Head, sum));
  CC_SHA256_Update(&sum, runs.data(), static_cast<CC_LONG>(runs.size() * sizeof(Copy::Run)));
  const Bytes settings = make_bytes(up_to_block(start));
  model.read(settings.get(), start, 0);
  CC_SHA256_Update(&sum, settings.get(), static_cast<CC_LONG>(start));
  CC_SHA256_Final(head.sum.data(), &sum);
}

// The beginning of each matrix, as far as a block of the file ends
std::vector<Copy::Run> runs_for(const Gguf &file, double share) {
  std::vector<const Tensor *> sorted;
  for (const Tensor &each : file.tensors()) sorted.push_back(&each);
  std::sort(sorted.begin(), sorted.end(), [](const Tensor *a, const Tensor *b) { return a->offset < b->offset; });
  std::vector<Copy::Run> runs;
  for (const Tensor *tensor : sorted) {
    const bool experts = tensor->name.find("_exps.") != std::string::npos && tensor->shape[2] > 0;
    const uint64_t count = experts ? static_cast<uint64_t>(tensor->shape[2]) : 1, bytes = tensor->bytes / count;
    for (uint64_t i = 0; bytes > 0 && i < count; i++) {  // a broken file can have any count of nothing
      const uint64_t begin = tensor->offset + i * bytes;
      uint64_t end = begin + bytes;
      if (share < 1) end = (begin + static_cast<uint64_t>(share * static_cast<double>(bytes))) / kBlock * kBlock;
      if (end <= begin) continue;
      // between two matrices, there are a few zeros in the file
      if (!runs.empty() && begin - (runs.back().offset + runs.back().bytes) < kBlock) {
        runs.back().bytes = end - runs.back().offset;
      } else {
        runs.push_back({begin, end - begin, 0});
      }
    }
  }
  if (runs.empty()) throw std::runtime_error("so small a share of this model is nothing");
  uint64_t at = up_to_block(sizeof(Head) + runs.size() * sizeof(Copy::Run));
  for (Copy::Run &run : runs) {
    run.place = at + run.offset % kBlock;
    at = up_to_block(run.place + run.bytes);
  }
  return runs;
}

bool same(const File &model, const File &copy, const Copy::Run &run, uint64_t from, size_t bytes, char *room) {
  model.read(room, bytes, run.offset + from);
  copy.read(room + kPart, bytes, run.place + from);
  return std::memcmp(room, room + kPart, bytes) == 0;
}

// Never one that is there already
File new_file(const std::string &path) {
  try {
    return File(path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW);
  } catch (const std::runtime_error &) {
    struct stat about {};
    if (lstat(path.c_str(), &about) != 0) throw;
    throw std::runtime_error(path + " exists already. If it is left from a copy that was stopped, delete it first");
  }
}

// Calls what(run, from, bytes) for all parts of the runs, which end with a block of the model, until it
// returns false. Returns what the last one did.
template <typename What>
bool for_all_parts(const std::vector<Copy::Run> &runs, const What &what) {
  for (const Copy::Run &run : runs) {
    for (uint64_t at = 0; at < run.bytes;) {
      const uint64_t stop = std::min((run.offset + at + kPart) / kBlock * kBlock - run.offset, run.bytes);
      if (!what(run, at, static_cast<size_t>(stop - at))) return false;
      at = stop;
    }
  }
  return true;
}

}  // namespace

bool write_copy(const Gguf &file, const std::string &path, double share,
                const std::function<bool(double)> &progress, uint64_t spare) {
  if (!(share > 0 && share <= 1)) throw std::runtime_error("a copy needs a share above 0 and up to 1");
  const File model(file.path(), O_RDONLY);
  std::vector<Copy::Run> runs = runs_for(file, share);
  Head head{{}, model.size(), runs.size(), runs.back().place + runs.back().bytes, date_of(model.about), {}};
  std::memcpy(head.kind, kKind, sizeof(kKind));
  sign(head, runs, model, start_of(file));
  const File copy = new_file(path);
  bool complete = false;
  struct End {  // whatever happens
    const File &copy;
    const bool &complete;
    ~End() {
      struct stat ours {}, there {};  // somebody may have deleted ours and begun another one with this name
      if (complete || fstat(copy.id, &ours) != 0 || lstat(copy.path.c_str(), &there) != 0) return;
      if (ours.st_ino == there.st_ino && ours.st_dev == there.st_dev) unlink(copy.path.c_str());
    }
  } const end{copy, complete};

  struct statfs disk {};
  if (fstatfs(copy.id, &disk) != 0) throw cannot("look at the SSD of", path);
  const uint64_t free = static_cast<uint64_t>(disk.f_bavail) * disk.f_bsize;
  if (free < head.all + spare) {
    throw std::runtime_error("the copy needs " + std::to_string((head.all + spare) / 1'000'000'000 + 1) +
                             " GB of free space, and there are " + std::to_string(free / 1'000'000'000));
  }
  uint64_t bytes = 0, done = 0;
  for (const Copy::Run &run : runs) bytes += run.bytes;
  const Bytes room = make_bytes(2 * kPart);
  const auto go_on = [&](size_t part) {
    done += part;
    return !progress || progress(static_cast<double>(done) / static_cast<double>(2 * bytes));
  };
  if (!for_all_parts(runs, [&](const Copy::Run &run, uint64_t at, size_t part) {
        model.read(room.get(), part, run.offset + at);
        copy.write(room.get(), part, run.place + at);
        return go_on(part);
      })) {
    return false;
  }
  copy.settle();
  drop_from_cache(path);  // some of what was written is still there, and would be compared with itself
  if (!for_all_parts(runs, [&](const Copy::Run &run, uint64_t at, size_t part) {
        if (same(model, copy, run, at, part, room.get())) return go_on(part);
        throw std::runtime_error("the SSD does not give back what was written into " + path);
      })) {
    return false;
  }
  if (model.now().st_mtimespec.tv_sec != model.about.st_mtimespec.tv_sec ||
      model.now().st_mtimespec.tv_nsec != model.about.st_mtimespec.tv_nsec) {
    throw std::runtime_error("the model has changed meanwhile");
  }
  copy.write(reinterpret_cast<const char *>(runs.data()), runs.size() * sizeof(Copy::Run), sizeof(Head));
  copy.settle();
  copy.write(reinterpret_cast<const char *>(&head), sizeof(Head), 0);
  copy.settle();
  complete = true;
  return true;
}

std::vector<uint64_t> places_to_compare(const std::vector<Copy::Run> &runs) {
  const uint64_t end = runs.back().place + runs.back().bytes;
  // If the next place lies between two runs, it moves to the second one, less than two blocks further.
  const uint64_t step = std::min<uint64_t>((end - runs.front().place) / kSamples + 1, kPart - 4 * kBlock);
  std::vector<uint64_t> places;
  uint64_t next = 0;
  for (const Copy::Run &run : runs) {
    for (next = std::max(next, run.place); next < run.place + run.bytes; next += step) places.push_back(next);
  }
  places.push_back(end - 1);
  return places;
}

Copy find_copy(const Gguf &file, const std::string &path) {
  const auto first = std::make_shared<const File>(file.path(), O_RDONLY);
  const auto second = std::make_shared<const File>(path, O_RDONLY);
  const File &model = *first, &copy = *second;
  const auto wrong = [&](const std::string &what) { return std::runtime_error(path + " " + what); };
  // tidy moves the parts of any file, so one of them may be missing. But it does not begin while this is open.
  if (is_half_tidy(path)) throw wrong("is not whole: rowhide tidy is not done with it, or was stopped");
  Head head{};
  if (copy.size() >= sizeof(Head)) copy.read(reinterpret_cast<char *>(&head), sizeof(Head), 0);
  if (std::memcmp(head.kind, "GGUF", 4) == 0) throw wrong("is a model and no copy that rowhide copy has made");
  if (std::memcmp(head.kind, kKind, sizeof(kKind)) != 0) {
    throw wrong("is no complete copy. If rowhide copy was stopped, delete this file and start it again");
  }
  if (head.all != copy.size() || head.runs == 0 || head.runs > kMost ||
      head.runs * sizeof(Copy::Run) > copy.size() - sizeof(Head)) {
    throw wrong("is damaged");
  }
  if (head.size != model.size()) throw wrong("is the copy of another model");
  Copy found{path, std::vector<Copy::Run>(head.runs), second, first};
  copy.read(reinterpret_cast<char *>(found.runs.data()), head.runs * sizeof(Copy::Run), sizeof(Head));
  Head right = head;
  sign(right, found.runs, model, start_of(file));
  if (right.sum != head.sum) throw wrong("is the copy of another model, or damaged");
  const Bytes room = make_bytes(2 * kPart);
  const auto check = [&](const Copy::Run &run, uint64_t from, size_t part) {
    if (!same(model, copy, run, from, part, room.get())) throw wrong("has other weights than the model");
    return true;
  };
  // To compare all takes too long for each start. Some places show another model, and a part that is missing,
  // but not a change of a single expert. For that, there is the date.
  if (head.date != date_of(model.about)) {
    std::fprintf(stderr, "the model has another date than when it was copied, so first, all of it is compared. "
                 "A new copy would not need that\n");
    for_all_parts(found.runs, check);
    return found;
  }
  auto run = found.runs.begin();
  for (const uint64_t place : places_to_compare(found.runs)) {
    while (place >= run->place + run->bytes) run++;
    uint64_t from = place - run->place;
    from -= std::min((run->offset + from) % kBlock, from);  // whole blocks do not go through the page cache
    check(*run, from, static_cast<size_t>(std::min<uint64_t>(kBlock, run->bytes - from)));
  }
  return found;
}

}  // namespace rowhide
