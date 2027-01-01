#include "shelf.h"

#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>

#include "shared.h"

namespace rowhide {
namespace {

constexpr int kThreads = 4;
constexpr char kKind[8] = {'R', 'o', 'w', 'h', 'i', 'd', 'e', '1'};
constexpr const char *kUnfinished = ".new";

// The beginning of a file. It fills a page, so that the SSD can bring the rest to the right place in
// the memory without a copy.
struct Head {
  char kind[8];
  uint64_t bytes;  // after the head
  uint64_t sum;    // of them, see add_up()
  unsigned char before[32];  // the name of the block before this one
  int32_t tokens[BLOCK];
};
constexpr size_t kHead = 16384;
static_assert(sizeof(Head) <= kHead);

struct Free {
  void operator()(void *memory) const { std::free(memory); }
};
using Page = std::unique_ptr<Head, Free>;
Page make_page() {
  void *memory = nullptr;
  if (posix_memalign(&memory, kHead, kHead) != 0) throw std::bad_alloc();
  std::memset(memory, 0, kHead);
  return Page(static_cast<Head *>(memory));
}

// The system keeps no copy of what goes through it: the model has the memory, and a copy would need
// as much again.
struct Descriptor {
  int id;
  explicit Descriptor(int file) : id(file) {
    if (id >= 0) fcntl(id, F_NOCACHE, 1);
  }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  ~Descriptor() {
    if (id >= 0) close(id);
  }
};

// Finds damage, but is no protection against someone who wants to deceive us. Eight sums, as one
// alone would have to wait for each product.
uint64_t add_up(uint64_t sum, std::span<const char> bytes) {
  constexpr uint64_t kOdd = 0x9E3779B97F4A7C15;
  std::array<uint64_t, 8> sums, words;
  for (size_t i = 0; i < 8; i++) sums[i] = sum + i;
  for (; !bytes.empty(); bytes = bytes.subspan(std::min(bytes.size(), sizeof(words)))) {
    if (bytes.size() < sizeof(words)) words.fill(0);
    std::memcpy(words.data(), bytes.data(), std::min(bytes.size(), sizeof(words)));
    for (size_t i = 0; i < 8; i++) sums[i] = std::rotl((sums[i] ^ words[i]) * kOdd, 29);
  }
  for (const uint64_t each : sums) sum = std::rotl((sum ^ each) * kOdd, 29);
  return sum;
}

// All of the pieces, one after the other from the beginning of the file.
bool transfer(int file, std::vector<iovec> pieces, bool write) {
  off_t at = 0;
  for (size_t i = 0; i < pieces.size();) {
    const int count = static_cast<int>(std::min<size_t>(pieces.size() - i, IOV_MAX));
    ssize_t done = write ? pwritev(file, &pieces[i], count, at) : preadv(file, &pieces[i], count, at);
    if (done < 0 && errno == EINTR) continue;
    if (done <= 0) return false;
    at += done;
    for (; i < pieces.size() && static_cast<size_t>(done) >= pieces[i].iov_len; i++) {
      done -= static_cast<ssize_t>(pieces[i].iov_len);
    }
    if (done > 0) {
      pieces[i].iov_base = static_cast<char *>(pieces[i].iov_base) + done;
      pieces[i].iov_len -= static_cast<size_t>(done);
    }
  }
  return true;
}

std::vector<iovec> with_head(const Page &head, const std::vector<std::span<char>> &pieces) {
  std::vector<iovec> all{{head.get(), kHead}};
  for (const std::span<char> piece : pieces) all.push_back({piece.data(), piece.size()});
  return all;
}

int64_t now() { return static_cast<int64_t>(clock_gettime_nsec_np(CLOCK_REALTIME)); }

// Calls work(i) for all i from first to end - 1, with a few threads.
template <typename Work>
void share_out(int first, int end, const Work &work) {
  std::atomic<int> next{first};
  std::vector<std::thread> threads;
  for (int t = 0; t < std::min(kThreads, end - first); t++) {
    threads.emplace_back([&] {
      for (int i = next++; i < end; i = next++) work(i);
    });
  }
  for (std::thread &thread : threads) thread.join();
}

std::runtime_error cannot(const std::string &what, const std::string &path) {
  return std::runtime_error("cannot " + what + " " + path + ": " + std::strerror(errno));
}

}  // namespace

std::string mark_of(const struct stat &about) {
  // A file with another content has at least another time. A copy counts as another file, too.
  return std::to_string(about.st_ino) + " " + std::to_string(about.st_size) + " " +
         std::to_string(about.st_mtimespec.tv_sec) + " " + std::to_string(about.st_mtimespec.tv_nsec);
}

std::string mark_of_file(const std::string &path) {
  struct stat info;
  if (stat(path.c_str(), &info) != 0) throw cannot("read", path);
  return mark_of(info);
}

Shelf::Shelf(const std::string &folder, uint64_t most, const std::string &mark)
    : folder_(folder), most_(most) {
  // Texts are private: nobody else on this Mac can read them.
  for (size_t end = folder.find('/', 1);; end = folder.find('/', end + 1)) {
    if (mkdir(folder.substr(0, end).c_str(), 0700) != 0 && errno != EEXIST) {
      throw cannot("make the folder", folder.substr(0, end));
    }
    if (end == std::string::npos) break;
  }
  const std::string all = std::string(kKind, sizeof(kKind)) + mark;
  CC_SHA256(all.data(), static_cast<CC_LONG>(all.size()), first_.data());

  const std::unique_ptr<DIR, int (*)(DIR *)> list(opendir(folder.c_str()), closedir);
  if (!list) throw cannot("read the folder", folder);
  while (const dirent *entry = readdir(list.get())) {
    const std::string file = folder + "/" + entry->d_name;
    const std::string_view name(entry->d_name);
    const size_t digits = 2 * first_.size();
    if (name.size() < digits || name.find_first_not_of("0123456789abcdef") < digits) continue;
    if (name.substr(digits) == kUnfinished) unlink(file.c_str());  // the program ended too early
    struct stat info;
    if (name.size() != digits || stat(file.c_str(), &info) != 0) continue;
    const auto bytes = static_cast<uint64_t>(info.st_size);
    files_[file] = {bytes, info.st_mtimespec.tv_sec * 1'000'000'000 + info.st_mtimespec.tv_nsec};
    sum_ += bytes;
  }
}

std::vector<Shelf::Name> Shelf::names(std::span<const int> tokens) const {
  std::vector<Name> all;
  Name last = first_;
  for (; tokens.size() >= BLOCK; tokens = tokens.subspan(BLOCK)) {
    CC_SHA256_CTX sum;
    CC_SHA256_Init(&sum);
    CC_SHA256_Update(&sum, last.data(), static_cast<CC_LONG>(last.size()));
    CC_SHA256_Update(&sum, tokens.data(), BLOCK * sizeof(int));
    CC_SHA256_Final(last.data(), &sum);
    all.push_back(last);
  }
  return all;
}

std::string Shelf::path(const Name &name) const {
  std::string path = folder_ + "/";
  for (const unsigned char byte : name) {
    path += "0123456789abcdef"[byte >> 4];
    path += "0123456789abcdef"[byte & 15];
  }
  return path;
}

int Shelf::find(std::span<const int> tokens) const {
  int count = 0;
  for (const Name &name : names(tokens)) {
    if (!files_.contains(path(name))) break;
    count++;
  }
  return count;
}

// The first blocks of a text count as used after the later ones, which are worth nothing without them.
void Shelf::use(const std::vector<Name> &all, size_t count) {
  const int64_t time = now();
  for (size_t i = 0; i < count; i++) {
    const std::string file = path(all[i]);
    const auto found = files_.find(file);
    if (found == files_.end()) continue;
    const int64_t used = found->second.used = time - static_cast<int64_t>(i) * 1000;
    const timespec then{used / 1'000'000'000, used % 1'000'000'000};
    const timespec times[2] = {then, then};
    utimensat(AT_FDCWD, file.c_str(), times, 0);  // if it fails, the file only goes too early
  }
}

void Shelf::remove(const std::string &file) {
  const auto found = files_.find(file);
  if (found == files_.end()) return;
  unlink(file.c_str());
  sum_ -= found->second.bytes;
  files_.erase(found);
}

int Shelf::load(std::span<const int> tokens, int from, int to, const Memory &memory) {
  const std::vector<Name> all = names(tokens);
  std::vector<char> good(static_cast<size_t>(to), 1);
  share_out(from, to, [&](int block) {
    const auto b = static_cast<size_t>(block);
    const std::vector<std::span<char>> pieces = memory(block);
    size_t bytes = 0;
    for (const std::span<char> piece : pieces) bytes += piece.size();
    const Page head = make_page();
    const Descriptor file(open(path(all[b]).c_str(), O_RDONLY));
    struct stat info;
    bool right = file.id >= 0 && fstat(file.id, &info) == 0 &&
                 static_cast<size_t>(info.st_size) == kHead + bytes &&
                 transfer(file.id, with_head(head, pieces), false);
    if (right) {
      uint64_t sum = 0;
      for (const std::span<char> piece : pieces) sum = add_up(sum, piece);
      const Name &before = b == 0 ? first_ : all[b - 1];
      right = std::memcmp(head->kind, kKind, sizeof(kKind)) == 0 && head->bytes == bytes && head->sum == sum &&
              std::memcmp(head->before, before.data(), before.size()) == 0 &&
              std::memcmp(head->tokens, &tokens[b * BLOCK], sizeof(head->tokens)) == 0;
    }
    if (right) return;
    good[b] = 0;
    // What came instead may not be numbers, and attention looks at a few rows after the last token.
    for (const std::span<char> piece : pieces) std::memset(piece.data(), 0, piece.size());
  });
  int end = from;
  while (end < to && good[static_cast<size_t>(end)]) end++;
  for (int block = end; block < to; block++) {
    if (!good[static_cast<size_t>(block)]) remove(path(all[static_cast<size_t>(block)]));
  }
  use(all, static_cast<size_t>(end));
  return end;
}

void Shelf::save(std::span<const int> tokens, const Memory &memory) {
  const std::vector<Name> all = names(tokens);
  if (all.empty()) return;
  uint64_t each = kHead;
  for (const std::span<char> piece : memory(0)) each += piece.size();

  // room for as many blocks as possible, from the first on
  size_t count = 0;
  uint64_t more = 0;
  std::vector<int> missing;
  for (; count < all.size() && (count + 1) * each <= most_; count++) {
    if (files_.contains(path(all[count]))) continue;
    missing.push_back(static_cast<int>(count));
    more += each;
  }
  use(all, count);
  while (sum_ + more > most_) {
    const auto oldest = std::min_element(files_.begin(), files_.end(), [](const auto &a, const auto &b) {
      return a.second.used < b.second.used;
    });
    if (oldest == files_.end()) break;
    remove(std::string(oldest->first));
  }
  if (each > most_) {
    throw std::runtime_error("--keep is too small: " + std::to_string(BLOCK) + " tokens need " +
                             std::to_string(each / 1'000'000 + 1) + " MB");
  }

  std::vector<std::string> errors(missing.size());
  share_out(0, static_cast<int>(missing.size()), [&](int i) {
    const auto b = static_cast<size_t>(missing[static_cast<size_t>(i)]);
    const std::string to = path(all[b]), unfinished = to + kUnfinished;
    const std::vector<std::span<char>> pieces = memory(static_cast<int>(b));
    const Page head = make_page();
    std::memcpy(head->kind, kKind, sizeof(kKind));
    for (const std::span<char> piece : pieces) {
      head->bytes += piece.size(), head->sum = add_up(head->sum, piece);
    }
    const Name &before = b == 0 ? first_ : all[b - 1];
    std::memcpy(head->before, before.data(), before.size());
    std::memcpy(head->tokens, &tokens[b * BLOCK], sizeof(head->tokens));
    const Descriptor file(open(unfinished.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600));
    if (file.id < 0 || !transfer(file.id, with_head(head, pieces), true) ||
        rename(unfinished.c_str(), to.c_str()) != 0) {
      errors[static_cast<size_t>(i)] = cannot("write", to).what();
      unlink(unfinished.c_str());
    }
  });
  for (size_t i = 0; i < missing.size(); i++) {
    if (!errors[i].empty()) continue;
    files_[path(all[static_cast<size_t>(missing[i])])] = {each, 0};
    sum_ += each;
  }
  use(all, count);
  for (const std::string &error : errors) {
    if (!error.empty()) throw std::runtime_error(error);
  }
}

}  // namespace rowhide
