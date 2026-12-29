// Makes a file that lies in many pieces, and puts them together: also if that is killed at any time.
#include <fcntl.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "pieces.h"
#include "temporary.h"

namespace {

constexpr size_t kStep = 16384, kSteps = 1600, kSize = kSteps * kStep + 12345;  // a little over 3 parts
std::string path = temporary("test_pieces");
std::vector<char> truth;

bool refuses(const std::function<void()> &what) {
  try {
    what();
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

std::vector<char> now() {
  std::vector<char> all(kSize + 1);
  const int file = open(path.c_str(), O_RDONLY);
  assert(file >= 0);
  assert(pread(file, all.data(), all.size(), 0) == static_cast<ssize_t>(kSize));  // not longer, either
  close(file);
  all.pop_back();
  return all;
}

// What comes later in the file gets a place before. Then neighbors in the file are none on the SSD.
void scatter() {
  static std::mt19937_64 random(1);
  std::vector<size_t> order(kSteps + 1);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), random);
  const int file = open(path.c_str(), O_RDWR | O_TRUNC);
  assert(file >= 0 && fcntl(file, F_NOCACHE, 1) == 0 && ftruncate(file, kSize) == 0);
  for (const size_t i : order) {
    const size_t bytes = std::min(kStep, kSize - i * kStep);
    assert(pwrite(file, &truth[i * kStep], bytes, static_cast<off_t>(i * kStep)) == static_cast<ssize_t>(bytes));
  }
  assert(fsync(file) == 0);
  close(file);
}

void test_tidy() {
  scatter();
  assert(rowhide::scattered(path) == 1);
  struct stat old, young;
  assert(stat(path.c_str(), &old) == 0);
  usleep(20'000);
  double last = -1;
  const rowhide::Tidied done = rowhide::tidy(path, [&](double part) { assert(part > last && part < 1), last = part; });
  assert(now() == truth && !rowhide::is_half_tidy(path));
  assert(done.over && done.written == 3 && done.before > 1000);
  assert(done.after < done.before / 2);
  assert(stat(path.c_str(), &young) == 0 && young.st_ino == old.st_ino);
  assert(young.st_mtimespec.tv_sec == old.st_mtimespec.tv_sec);
  assert(young.st_mtimespec.tv_nsec == old.st_mtimespec.tv_nsec);
  // It only looks again at what is still in many pieces, because macOS found nothing better.
  const rowhide::Tidied again = rowhide::tidy(path);
  assert(again.before == done.after && again.written <= done.written && now() == truth);
}

// Starts tidy() and kills it after some time.
void kill_after(useconds_t time) {
  scatter();
  const pid_t child = fork();
  if (child == 0) {
    rowhide::tidy(path);
    _exit(0);
  }
  usleep(time);
  kill(child, SIGKILL);
  assert(waitpid(child, nullptr, 0) == child);
}

void test_kill() {
  std::mt19937_64 random(2);
  int half = 0;
  for (int i = 0; i < 20; i++) {
    kill_after(static_cast<useconds_t>(random() % 150'000));
    half += rowhide::is_half_tidy(path);
    assert(rowhide::is_half_tidy(path) || now() == truth);
    rowhide::tidy(path);
    assert(now() == truth && !rowhide::is_half_tidy(path));
  }
  assert(half > 3);
}

// The worst moment: a part is not in the file any more. Then only a copy that is whole and belongs to
// this file may get into it.
void test_missing_part() {
  const std::string name = path + ".tidy";
  constexpr size_t kPart = 8 << 20, kHead = 16384;
  std::vector<char> copy(kHead + kPart);
  uint64_t offset = 0;
  for (int tries = 0;; tries++) {
    assert(tries < 100);
    kill_after(static_cast<useconds_t>(20'000 + tries * 5'000));
    const int file = open(name.c_str(), O_RDONLY);
    if (file < 0) continue;
    const ssize_t bytes = read(file, copy.data(), copy.size());
    close(file);
    std::memcpy(&offset, &copy[24], sizeof(offset));
    if (bytes == static_cast<ssize_t>(copy.size()) && offset % kPart == 0 && offset + kPart <= kSize &&
        std::equal(copy.begin() + kHead, copy.end(), truth.begin() + static_cast<std::ptrdiff_t>(offset))) {
      break;
    }
  }
  int file = open(path.c_str(), O_RDWR);
  fpunchhole_t hole{0, 0, static_cast<off_t>(offset), kPart};
  assert(file >= 0 && fcntl(file, F_PUNCHHOLE, &hole) == 0);
  close(file);
  const std::vector<char> broken = now();
  assert(broken != truth);
  const auto put = [&](size_t bytes) {
    const int to = open(name.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(to >= 0 && write(to, copy.data(), bytes) == static_cast<ssize_t>(bytes));
    close(to);
  };
  // the kind, the file, its size, the place, the bytes, the sum, and two of the bytes themselves
  for (const size_t change : std::vector<size_t>{0, 8, 16, 24, 32, 40, kHead, copy.size() - 1}) {
    copy[change] ^= 1;
    put(copy.size());
    rowhide::tidy(path);
    assert(now() == broken && !rowhide::is_half_tidy(path));
    copy[change] ^= 1;
  }
  for (const size_t bytes : {size_t{0}, size_t{100}, kHead, copy.size() - 1}) {
    put(bytes);
    rowhide::tidy(path);
    assert(now() == broken);
  }
  put(copy.size());
  rowhide::tidy(path);
  assert(now() == truth && !rowhide::is_half_tidy(path));
  // a new file with the same name and size
  put(copy.size());
  const std::vector<char> other(truth.rbegin(), truth.rend());
  const std::string next = path + ".next";
  file = open(next.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  assert(write(file, other.data(), kSize) == static_cast<ssize_t>(kSize));
  close(file);
  assert(rename(next.c_str(), path.c_str()) == 0);
  rowhide::tidy(path);
  assert(now() == other);
}

void test_others() {
  int ready[2], over[2];
  assert(pipe(ready) == 0 && pipe(over) == 0);
  const pid_t child = fork();
  if (child == 0) {
    close(over[1]);  // so that it also ends if this test does
    char c = 0;
    const int file = open(path.c_str(), O_RDONLY);
    if (file < 0 || write(ready[1], &c, 1) != 1 || read(over[0], &c, 1) != 1) _exit(1);
    _exit(0);
  }
  char c = 0;
  assert(read(ready[0], &c, 1) == 1);
  assert(refuses([] { rowhide::tidy(path); }) && !rowhide::is_half_tidy(path));
  assert(write(over[1], &c, 1) == 1 && waitpid(child, nullptr, 0) == child);
  rowhide::tidy(path);
  assert(refuses([] { rowhide::tidy(path + ".none"); }) && refuses([] { rowhide::scattered(path + ".none"); }));
  assert(!rowhide::is_half_tidy(path + ".none"));
}

}  // namespace

int main() {
  struct statfs disk;
  if (statfs("/tmp", &disk) != 0 || disk.f_bavail * disk.f_bsize < size_t{3} << 30) {
    puts("pieces: WRONG, there is too little space on the SSD for this test (3 GB)");
    return 1;
  }
  std::mt19937_64 random(0);
  while (truth.size() < kSize) truth.push_back(static_cast<char>(random()));
  const int file = mkstemp(path.data());
  assert(file >= 0);
  close(file);
  std::signal(SIGABRT, [](int) { unlink(path.c_str()), unlink((path + ".tidy").c_str()); });
  test_tidy();
  test_kill();
  test_missing_part();
  test_others();
  unlink(path.c_str());
  puts("pieces: ok");
}
