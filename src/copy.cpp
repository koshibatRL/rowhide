#include "copy.h"

#include <CommonCrypto/CommonDigest.h>
#include <sys/mount.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "file.h"
#include "pieces.h"

namespace rowhide {
namespace {

constexpr size_t kBlock = 4096, kPart = 8 << 20;
constexpr uint64_t kLeast = 1 << 30;  // bytes that stay free on the SSD
constexpr uint64_t kMost = 1 << 24;   // runs
constexpr uint64_t kSamples = 64;     // blocks, at least, that show whether a copy belongs to the model
constexpr char kKind[8] = {'R', 'o', 'w', 'h', 'C', 'o', 'p', '1'};

// The copy begins with this and the runs. It gets there last, so what is not complete has none.
struct Head {
  char kind[8];
  uint64_t size;  // of the model
  uint64_t runs;
  uint64_t all;   // the size of the copy
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> sum;  // of all this, the runs, and the head of the model
};
static_assert(sizeof(Head) == 64 && sizeof(Copy::Run) == 24);  // without gaps

uint64_t up_to_block(uint64_t bytes) { return (bytes + kBlock - 1) / kBlock * kBlock; }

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
    for (uint64_t i = 0; i < count; i++) {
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

}  // namespace

bool write_copy(const Gguf &file, const std::string &path, double share,
                const std::function<bool(double)> &progress) {
  if (!(share > 0 && share <= 1)) throw std::runtime_error("a copy needs a share above 0 and up to 1");
  const File model(file.path(), O_RDONLY);
  std::vector<Copy::Run> runs = runs_for(file, share);
  Head head{{}, model.size(), runs.size(), runs.back().place + runs.back().bytes, {}};
  std::memcpy(head.kind, kKind, sizeof(kKind));
  sign(head, runs, model, start_of(file));
  const File copy(path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW);
  bool complete = false;
  struct End {  // whatever happens
    const std::string &path;
    const bool &complete;
    ~End() {
      if (!complete) unlink(path.c_str());
    }
  } const end{path, complete};

  struct statfs disk {};
  if (fstatfs(copy.id, &disk) != 0) throw cannot("look at the SSD of", path);
  const uint64_t free = static_cast<uint64_t>(disk.f_bavail) * disk.f_bsize;
  if (free < head.all + kLeast) {
    throw std::runtime_error("the copy needs " + std::to_string((head.all + kLeast) / 1'000'000'000 + 1) +
                             " GB of free space, and there are " + std::to_string(free / 1'000'000'000));
  }
  uint64_t bytes = 0, done = 0;
  for (const Copy::Run &run : runs) bytes += run.bytes;
  const Bytes room = make_bytes(2 * kPart);
  // First writes all, then compares all. Gets the parts of a run so that they end with a block.
  for (const bool again : {false, true}) {
    for (const Copy::Run &run : runs) {
      for (uint64_t at = 0; at < run.bytes;) {
        const uint64_t stop = std::min((run.offset + at + kPart) / kBlock * kBlock - run.offset, run.bytes);
        const auto part = static_cast<size_t>(stop - at);
        if (!again) {
          model.read(room.get(), part, run.offset + at);
          copy.write(room.get(), part, run.place + at);
        } else if (!same(model, copy, run, at, part, room.get())) {
          throw std::runtime_error("the SSD does not give back what was written into " + path);
        }
        at = stop, done += part;
        if (progress && !progress(static_cast<double>(done) / static_cast<double>(2 * bytes))) return false;
      }
    }
    if (!again) copy.settle();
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

Copy find_copy(const Gguf &file, const std::string &path) {
  const File model(file.path(), O_RDONLY), copy(path, O_RDONLY);
  const auto wrong = [&](const std::string &what) { return std::runtime_error(path + " " + what); };
  const auto check_pieces = [&] {  // tidy moves the parts of any file, and one of them may be missing
    if (is_half_tidy(path)) throw wrong("is not whole: rowhide tidy is not done with it, or was stopped");
  };
  check_pieces();
  Head head{};
  if (copy.size() >= sizeof(Head)) copy.read(reinterpret_cast<char *>(&head), sizeof(Head), 0);
  if (std::memcmp(head.kind, kKind, sizeof(kKind)) != 0) {
    throw wrong("is no complete copy. If rowhide copy was stopped, delete this file and start it again");
  }
  if (head.all != copy.size() || head.runs == 0 || head.runs > kMost ||
      head.runs * sizeof(Copy::Run) > copy.size() - sizeof(Head)) {
    throw wrong("is damaged");
  }
  if (head.size != model.size()) throw wrong("is the copy of another model");
  Copy found{path, std::vector<Copy::Run>(head.runs)};
  copy.read(reinterpret_cast<char *>(found.runs.data()), head.runs * sizeof(Copy::Run), sizeof(Head));
  Head right = head;
  sign(right, found.runs, model, start_of(file));
  if (right.sum != head.sum) throw wrong("is the copy of another model, or damaged");
  // To compare all would take as long as to read the model. So this sees another model, and any gap of 8 MB,
  // but not every change that is smaller, for example of a single expert.
  uint64_t bytes = 0;
  for (const Copy::Run &run : found.runs) bytes += run.bytes;
  const uint64_t step = std::min<uint64_t>(bytes / kSamples + 1, kPart);
  const Bytes room = make_bytes(2 * kPart);
  const auto check = [&](const Copy::Run &run, uint64_t from) {
    const uint64_t front = (run.offset + from) % kBlock;  // whole blocks do not go through the page cache
    from -= std::min(front, from);
    const size_t part = static_cast<size_t>(std::min<uint64_t>(kBlock, run.bytes - from));
    if (!same(model, copy, run, from, part, room.get())) throw wrong("has other weights than the model");
  };
  uint64_t before = 0, sample = 0;
  for (const Copy::Run &run : found.runs) {
    for (; sample < before + run.bytes; sample += step) check(run, sample - before);
    before += run.bytes;
  }
  check(found.runs.back(), found.runs.back().bytes - 1);
  check_pieces();  // it may have begun meanwhile
  return found;
}

}  // namespace rowhide
