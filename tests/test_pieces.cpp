// Makes a file that lies in many pieces, and puts them together: also if that ends before any of its
// steps, if the computer loses its power, or if somebody has changed the file since then.
#include <dlfcn.h>
#include <fcntl.h>
#include <libproc.h>
#include <sys/clonefile.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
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

constexpr size_t kStep = 16384, kPart = 16 * kStep, kSize = 3 * kPart + 12345;
constexpr const char *kMark = "rowhide.tidy";
std::string path = temporary("test_pieces");
std::vector<char> truth;

// What tidy() asks the system to do goes through the functions below, which take the place of those
// of macOS.
struct Op {
  enum Kind { kWrite, kHole, kMark, kUnmark, kSettle, kUnlink, kLook } kind;
  bool copy;  // or the file itself
  uint64_t offset = 0;
  std::vector<char> data;
};
std::vector<Op> ops;
off_t all_pieces = 0;  // if not 0, the pieces of all files seem to have this many bytes
size_t die_before = SIZE_MAX;  // this one of the ops
size_t write_before = SIZE_MAX;  // this one: another program writes there then
off_t write_to = 0;
timespec written;  // when it did
bool noting = false;
bool quick = false;  // leaves out what takes most of the time: settling, and the look at all processes
bool no_holes = false, no_places = false, no_locks = false, full = false, no_room = false, spoil = false;  // what goes wrong

template <typename F> F *real(const char *name) {
  static_assert(std::is_function_v<F>);
  return reinterpret_cast<F *>(dlsym(RTLD_NEXT, name));
}

void write_news() {
  const int file = open(path.c_str(), O_WRONLY);
  assert(file >= 0 && real<ssize_t(int, const void *, size_t, off_t)>("pwrite")(file, "news", 4, write_to) == 4);
  struct stat about;
  assert(fstat(file, &about) == 0 && close(file) == 0);
  written = about.st_mtimespec;
}

void note(Op::Kind kind, int file, uint64_t offset = 0, std::vector<char> data = {}) {
  if (!noting) return;
  if (ops.size() == die_before) kill(getpid(), SIGKILL);
  if (ops.size() == write_before) write_news();
  char name[PATH_MAX];
  const bool known = file >= 0 && real<int(int, int, ...)>("fcntl")(file, F_GETPATH, name) == 0;
  ops.push_back({kind, !known || std::string(name).ends_with(".tidy"), offset, std::move(data)});
}

}  // namespace

extern "C" {
ssize_t pwrite(int file, const void *from, size_t bytes, off_t offset) {
  const auto *const data = static_cast<const char *>(from);
  note(Op::kWrite, file, static_cast<uint64_t>(offset), {data, data + bytes});
  if (no_room && !ops.back().copy) return errno = ENOSPC, -1;
  std::vector<char> wrong(data, data + bytes);
  if (spoil && !ops.back().copy) wrong[bytes / 2] ^= 1, spoil = false, from = wrong.data();
  return real<ssize_t(int, const void *, size_t, off_t)>("pwrite")(file, from, bytes, offset);
}
int fcntl(int file, int what, ...) {
  va_list more;
  va_start(more, what);
  void *const with = va_arg(more, void *);
  va_end(more);
  if ((what == F_PUNCHHOLE && no_holes) || (what == F_LOG2PHYS_EXT && no_places)) return errno = ENOTSUP, -1;
  if (what == F_PUNCHHOLE) {
    const auto *const hole = static_cast<const fpunchhole_t *>(with);
    note(Op::kHole, file, static_cast<uint64_t>(hole->fp_offset),
         std::vector<char>(static_cast<size_t>(hole->fp_length)));
  }
  if (what == F_FULLFSYNC) {
    note(Op::kSettle, file);
    if (quick) return 0;
  }
  if (what == F_LOG2PHYS_EXT && all_pieces > 0) {
    auto *const place = static_cast<log2phys *>(with);
    place->l2p_devoffset = 3 * place->l2p_devoffset;  // so that no two are neighbors
    place->l2p_contigbytes = std::min(place->l2p_contigbytes, all_pieces - place->l2p_devoffset / 3 % all_pieces);
    return 0;
  }
  return real<int(int, int, ...)>("fcntl")(file, what, with);
}
int flock(int file, int how) {
  if (no_locks) return errno = ENOTSUP, -1;
  return real<int(int, int)>("flock")(file, how);
}
int usleep(useconds_t time) { return no_room ? 0 : real<int(useconds_t)>("usleep")(time); }
int fsetxattr(int file, const char *name, const void *value, size_t bytes, uint32_t at, int how) {
  const auto *const data = static_cast<const char *>(value);
  note(Op::kMark, file, 0, {data, data + bytes});
  return real<int(int, const char *, const void *, size_t, uint32_t, int)>("fsetxattr")(file, name, value, bytes, at, how);
}
int fremovexattr(int file, const char *name, int how) {
  note(Op::kUnmark, file);
  return real<int(int, const char *, int)>("fremovexattr")(file, name, how);
}
int unlink(const char *name) {
  note(Op::kUnlink, -1);
  return real<int(const char *)>("unlink")(name);
}
int fstatfs(int, struct statfs *disk) {
  *disk = {};
  disk->f_bsize = 4096, disk->f_bavail = full ? 1000 : 1000 << 20;
  return 0;
}
int proc_listpidspath(uint32_t type, uint32_t kind, const char *name, uint32_t how, void *to, int bytes) {
  // Whoever opens the file from now on can see that something is going on.
  assert(!noting || rowhide::is_half_tidy(name));
  note(Op::kLook, -1);
  if (quick) return 0;
  return real<int(uint32_t, uint32_t, const char *, uint32_t, void *, int)>("proc_listpidspath")(type, kind, name, how,
                                                                                                to, bytes);
}
}

namespace {

std::string why(const std::function<void()> &what) {
  try {
    what();
  } catch (const std::runtime_error &error) {
    return error.what();
  }
  return "";
}

rowhide::Tidied tidy(const std::string &name = path) {
  rowhide::Tidied done;
  const std::string said = why([&] { done = rowhide::tidy(name, {}, kPart); });
  if (!said.empty()) printf("says '%s'\n", said.c_str());
  assert(said.empty());
  return done;
}

bool refuses(const std::string &reason, const std::string &name = path) {
  const std::string said = why([&] { rowhide::tidy(name, {}, kPart); });
  if (said.find(reason) == std::string::npos) printf("says '%s' instead of '%s'\n", said.c_str(), reason.c_str());
  return (said.find(reason) != std::string::npos);
}

std::vector<char> now(const std::string &name = path) {
  const int file = open(name.c_str(), O_RDONLY);
  assert(file >= 0);
  std::vector<char> all(static_cast<size_t>(lseek(file, 0, SEEK_END)));
  assert(pread(file, all.data(), all.size(), 0) == static_cast<ssize_t>(all.size()));
  close(file);
  return all;
}

// The same file, if it is there
void put(const std::string &name, const std::vector<char> &data) {
  const int file = open(name.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  assert(file >= 0 && write(file, data.data(), data.size()) == static_cast<ssize_t>(data.size()));
  close(file);
}

void mark(const std::vector<char> &value) {
  if (value.empty()) {
    removexattr(path.c_str(), kMark, 0);
  } else {
    assert(setxattr(path.c_str(), kMark, value.data(), value.size(), 0, 0) == 0);
  }
}

const std::string copy_of(const std::string &name = path) { return name + ".tidy"; }
bool is_there(const std::string &name) { return access(name.c_str(), F_OK) == 0; }
bool is_clean() { return !rowhide::is_half_tidy(path) && !is_there(copy_of()); }

// The file goes to the SSD in order. Then every other step is written again. As a clone still needs the old
// place, each of them gets a new one elsewhere, and neighbors in the file are none on the SSD. (Writing in
// a random order isn't enough: whether macOS sorts it depends on the free space.)
void scatter(size_t size = kSize) {
  const std::string clone = path + ".clone";
  const int file = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
  assert(file >= 0 && fcntl(file, F_NOCACHE, 1) == 0);
  assert(pwrite(file, truth.data(), size, 0) == static_cast<ssize_t>(size) && fsync(file) == 0);
  assert(clonefile(path.c_str(), clone.c_str(), 0) == 0);
  for (size_t at = kStep; at < size; at += 2 * kStep) {
    const size_t bytes = std::min(kStep, size - at);
    assert(pwrite(file, &truth[at], bytes, static_cast<off_t>(at)) == static_cast<ssize_t>(bytes));
  }
  assert(fsync(file) == 0);
  close(file);
  assert(unlink(clone.c_str()) == 0);
}

// With the real size of the parts
void test_tidy() {
  constexpr size_t kWhole = 8 << 20;
  scatter(truth.size());
  assert(rowhide::scattered(path) == 1);
  struct stat old, young;
  assert(stat(path.c_str(), &old) == 0);
  usleep(20'000);
  double last = -1;
  const rowhide::Tidied done = rowhide::tidy(path, [&](double part) {
    assert(part > last && part < 1);
    last = part;
    return true;
  });
  assert(now() == truth && is_clean());
  assert(done.over && done.written == truth.size() / kWhole && done.before > truth.size() / kStep / 2);
  assert(done.after < done.before / 2);
  assert(stat(path.c_str(), &young) == 0 && young.st_ino == old.st_ino);
  assert(young.st_mtimespec.tv_sec == old.st_mtimespec.tv_sec);
  assert(young.st_mtimespec.tv_nsec == old.st_mtimespec.tv_nsec);
  // It only looks again at what is still in many pieces, because macOS found nothing better.
  const rowhide::Tidied again = rowhide::tidy(path);
  assert(again.before == done.after && again.written <= done.written && now() == truth);
}

// What is not scattered stays as it is, and so does the rest if there is no use, or no time.
void test_when_not_to() {
  scatter();
  no_places = true;
  assert(refuses("cannot see the pieces") && is_clean() && rowhide::scattered(path) == 0);
  no_places = false, no_holes = true;
  assert(refuses("cannot write anew") && is_clean() && now() == std::vector(truth.begin(), truth.begin() + kSize));
  no_holes = false, no_locks = true;
  assert(refuses("cannot lock") && is_clean());
  no_locks = false, noting = no_room = true;
  assert(refuses("Make some room") && rowhide::is_half_tidy(path));
  noting = no_room = false, tidy();
  assert(is_clean() && now() == std::vector(truth.begin(), truth.begin() + kSize));
  scatter(), full = true;
  rowhide::Tidied done = tidy();
  assert(done.written == 0 && !done.over && done.before == done.after && is_clean());
  full = false;
  int calls = 0;
  done = rowhide::tidy(path, [&](double) { return calls++ == 0; }, kPart);
  assert(done.written == 1 && !done.over && is_clean());
  done = tidy();
  assert(done.over && done.written >= 2);
  scatter(12 * kPart), all_pieces = 1 << 20;  // nothing to do
  done = tidy();
  assert(done.written == 0 && done.over && done.before == 12 && done.after == 12);
  all_pieces = 4096;  // it stays like that, whatever tidy() does
  done = tidy();
  assert(done.written == 8 && !done.over && done.before == done.after && done.before == 12 * kPart / 4096);
  all_pieces = 0;
  assert(!why([] { rowhide::tidy(path, {}, 4096); }).empty() && !why([] { rowhide::tidy(path, {}, 0); }).empty());
  assert(refuses("cannot open", path + ".none") && !is_there(copy_of(path + ".none")));
  assert(!why([] { rowhide::scattered(path + ".none"); }).empty());
  assert(!rowhide::is_half_tidy(path + ".none"));
}

void test_kill() {
  scatter(), ops.clear(), noting = true, tidy(), noting = false;
  const size_t count = ops.size();
  assert(count > 3 * 4);
  int missing = 0;
  for (size_t end = 0; end < count; end++) {
    scatter();
    const pid_t child = fork();
    if (child == 0) {
      ops.clear(), noting = true, die_before = end;
      tidy();
      _exit(0);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFSIGNALED(status));
    const std::vector<char> wanted(truth.begin(), truth.begin() + kSize);
    const bool whole = now() == wanted;
    missing += !whole;
    assert(whole || rowhide::is_half_tidy(path));
    tidy();
    assert(now() == wanted && is_clean());
  }
  assert(missing == 3);
}

// What is on the SSD
struct State {
  std::vector<char> file, copy, value;  // the value of the attribute
  bool copy_exists = false;
};

void set(const State &state) {
  put(path, state.file), mark(state.value);
  real<int(const char *)>("unlink")(copy_of().c_str());
  if (state.copy_exists) put(copy_of(), state.copy);
}

// The computer loses its power after the first of these steps. What comes before the last time that a
// file is settled is on the SSD. Of what comes after it, any blocks of the data can be there, and the
// other changes up to any of them.
State after(State state, const std::vector<Op> &all, size_t end, std::mt19937_64 &random) {
  size_t settled[2] = {0, 0}, until[2] = {end, end};
  for (size_t i = 0; i < end; i++) {
    if (all[i].kind == Op::kSettle) settled[all[i].copy] = i + 1;
  }
  for (const int copies : {0, 1}) {
    if (random() % 2 == 0) until[copies] = settled[copies] + random() % (end - settled[copies] + 1);
  }
  const uint64_t odds = random() % 5;
  for (size_t i = 0; i < end; i++) {
    const Op &op = all[i];
    const bool safe = i < settled[op.copy], ordered = i < until[op.copy];
    std::vector<char> &to = op.copy ? state.copy : state.file;
    if (op.copy && ordered) state.copy_exists = op.kind != Op::kUnlink;
    if (op.kind == Op::kUnlink && ordered) state.copy.clear();
    if (op.kind == Op::kMark && ordered) state.value = op.data;
    if (op.kind == Op::kUnmark && ordered) state.value.clear();
    if (op.kind == Op::kHole && ordered) std::fill_n(&to[op.offset], op.data.size(), 0);
    if (op.kind != Op::kWrite) continue;
    if (op.copy) to.resize(std::max<size_t>(to.size(), op.offset + op.data.size()));
    for (size_t at = 0; at < op.data.size(); at += 4096) {
      if (!safe && random() % 4 < odds) continue;
      std::memcpy(&to[op.offset + at], &op.data[at], std::min<size_t>(4096, op.data.size() - at));
    }
  }
  return state;
}

void test_power_loss() {
  const std::vector<char> wanted(truth.begin(), truth.begin() + kSize);
  std::mt19937_64 random(9);
  State start{wanted, {}, {}};
  int missing = 0, alarms = 0;
  for (int time = 0; time < 2; time++) {  // the second time while tidy() repairs the file
    set(start);
    all_pieces = 4096;  // so that it writes all parts
    ops.clear(), noting = true, tidy(), noting = false;
    const std::vector<Op> all = ops;
    assert(all.size() > 3 * 4);
    const auto settled = std::find_if(all.begin(), all.end(), [](const Op &op) { return op.kind == Op::kSettle; });
    const auto first = static_cast<size_t>(settled - all.begin());
    State next;
    for (size_t end = 0; end <= all.size(); end++) {
      for (int draw = 0; draw < 12; draw++) {
        State state = after(start, all, end, random);
        set(state);
        if (const std::string said = why([] { rowhide::tidy(path, {}, kPart); }); !said.empty()) {
          // The beginning of the first copy did not get there, and that looks like a damaged one.
          assert(said.find("may lack a part") != std::string::npos && time == 0 && state.value.empty());
          assert(state.file == wanted && now() == wanted && now(copy_of()) == state.copy);
          for (size_t at = 0; at < 4096 && at < state.copy.size(); at++) assert(state.copy[at] == 0);
          assert(end <= first + 1 && unlink(copy_of().c_str()) == 0);
          alarms++, tidy();
        }
        assert(now() == wanted && is_clean());
        if (state.file == wanted) continue;
        missing++, next = state;
        set(state), assert(rowhide::is_half_tidy(path));
        // The attribute may have got lost, if both files have been on another disk since then.
        if (state.copy_exists) mark({}), tidy(), assert(now() == wanted && is_clean());
      }
    }
    start = next;
    all_pieces = 0;
  }
  assert(missing > 50 && alarms > 0);
}

// A part is missing, and somebody has done something with the files.
void test_changes() {
  const std::vector<char> wanted(truth.begin(), truth.begin() + kSize);
  scatter(), ops.clear(), noting = true, tidy(), noting = false;
  const auto hole = std::find_if(ops.begin(), ops.end(), [](const Op &op) { return op.kind == Op::kHole; });
  assert(hole != ops.end() && hole[-1].kind == Op::kMark && hole[-3].kind == Op::kWrite && hole[-3].copy);
  const std::vector<char> value = hole[-1].data, copy = hole[-3].data;
  std::vector<char> broken = wanted;
  std::fill_n(&broken[hole->offset], hole->data.size(), 0);
  const auto start = [&] { put(path, broken), mark(value), put(copy_of(), copy); };

  start(), tidy();
  assert(now() == wanted && is_clean());
  // the copy is not there any more, or not as it was: any byte of its head, or of the part
  start(), assert(unlink(copy_of().c_str()) == 0);
  assert(refuses("Put it back there") && now() == broken && rowhide::is_half_tidy(path));
  put(copy_of(), copy), tidy();
  assert(now() == wanted && is_clean());
  std::vector<size_t> places(64);
  std::iota(places.begin(), places.end(), 0);
  places.push_back(kStep), places.push_back(copy.size() - 1);
  for (const size_t change : places) {
    std::vector<char> other = copy;
    other[change] ^= 1;
    start(), put(copy_of(), other);
    assert(refuses("Put it back there") && now() == broken && now(copy_of()) == other);
    assert(rowhide::is_half_tidy(path));
  }
  for (const size_t bytes : {size_t{0}, size_t{100}, kStep, copy.size() - 1}) {
    start(), put(copy_of(), {copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(bytes)});
    assert(refuses("Put it back there") && now() == broken && rowhide::is_half_tidy(path));
  }
  {  // that of another part
    const auto next = std::find_if(hole + 1, ops.end(), [](const Op &op) { return op.kind == Op::kHole; });
    assert(next != ops.end() && next[-3].kind == Op::kWrite && next[-3].copy);
    start(), put(copy_of(), next[-3].data);
    assert(refuses("Put it back there") && now() == broken && rowhide::is_half_tidy(path));
    // The hole is in that one, and only the attribute is still that of the first one.
    std::vector<char> other = wanted;
    std::fill_n(&other[next->offset], next->data.size(), 0);
    put(path, other), mark(value), tidy();
    assert(now() == wanted && is_clean());
  }
  // The attribute got lost, or is no such attribute, and the copy is not right. Nobody can tell then if
  // the part is there, unless the head of the copy is: tidy() may have stopped while it wrote the rest.
  std::vector<std::vector<char>> others;
  for (const size_t change : places) others.push_back(copy), others.back()[change] ^= 0x40;
  const size_t with_head = others.size() - 1;
  others.push_back(copy), std::fill_n(others.back().begin(), 4096, 0);
  others.push_back({copy.begin(), copy.begin() + 63});
  others.push_back({'m', 'y', ' ', 'n', 'o', 't', 'e', 's'});
  for (const size_t bytes : {size_t{64}, size_t{8192}, kStep, copy.size() - 1}) {
    others.push_back({copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(bytes)});
  }
  for (size_t i = 0; i < others.size(); i++) {
    for (const std::vector<char> &no_head : {std::vector<char>(), std::vector<char>(64, 1), std::vector<char>(8, 1)}) {
      start(), mark(no_head), put(copy_of(), others[i]);
      assert(refuses("may lack a part") && now() == broken && now(copy_of()) == others[i]);
      put(path, wanted);
      if (no_head.empty() && ((i + 2 > with_head && i <= with_head) || i + 4 >= others.size())) {
        tidy(), assert(now() == wanted && is_clean());
      } else {
        assert(refuses("may lack a part") && now() == wanted && now(copy_of()) == others[i]);
      }
    }
    // The attribute is right, and so is the file. But what is it that lies next to it?
    if (i < with_head - 1 || (i > with_head && i + 4 < others.size())) {
      start(), put(path, wanted), put(copy_of(), others[i]);
      assert(refuses("may lack a part") && now() == wanted && now(copy_of()) == others[i]);
    }
  }
  start(), mark({1, 2, 3}), assert(unlink(copy_of().c_str()) == 0);
  assert(refuses("may lack a part") && now() == broken && !is_there(copy_of()) && rowhide::is_half_tidy(path));
  start(), mark({1, 2, 3}), tidy();  // the copy is all it needs
  assert(now() == wanted && is_clean());
  // another file under the same name, also with the same size
  std::vector<char> next(truth.rbegin(), truth.rbegin() + kSize), longer = next, shorter = next;
  longer.push_back(1), shorter.resize(100'000);
  for (const std::vector<char> &other : {next, longer, shorter}) {
    for (const bool marked : {true, false}) {
      start(), put(path, other), mark(marked ? value : std::vector<char>());
      assert(refuses("does not fit") && now() == other && now(copy_of()) == copy);
      // It says what to do.
      assert(unlink(copy_of().c_str()) == 0);
      if (marked) {
        const std::string said = why([] { rowhide::tidy(path, {}, kPart); });
        assert(said.find(other.size() == kSize ? "Put it back there" : "had another size") != std::string::npos);
        assert(other.size() == kSize || said.find("run: xattr -d rowhide.tidy") != std::string::npos);
        assert(now() == other), mark({});
      }
      tidy();
      assert(now() == other && is_clean());
    }
  }
  // another name of the same file
  start();
  const std::string link = path + ".link";
  assert(::link(path.c_str(), link.c_str()) == 0 && rowhide::is_half_tidy(link));
  assert(refuses("Put it back there", link) && now() == broken);
  tidy();
  assert(now() == wanted && !rowhide::is_half_tidy(link) && unlink(link.c_str()) == 0);
  start(), assert(symlink(path.c_str(), link.c_str()) == 0 && rowhide::is_half_tidy(link));
  tidy(link);
  assert(now() == wanted && is_clean() && unlink(link.c_str()) == 0);
  // what comes back from the SSD is not what was written, also if tidy() puts a part back
  start(), noting = true, spoil = true;
  assert(refuses("does not give back") && now(copy_of()) == copy && rowhide::is_half_tidy(path));
  noting = false, assert(unlink(copy_of().c_str()) == 0);
  scatter(), ops.clear(), noting = true, spoil = true;
  assert(refuses("does not give back") && now() != wanted && rowhide::is_half_tidy(path));
  noting = false;
  assert(refuses("does not fit"));  // a wrong byte is neither a hole nor right
  assert(unlink(copy_of().c_str()) == 0);
  mark({});
}

// Another program writes into the file before any of the steps. What it writes must stay, and the file must
// have the time of that then. tidy() cannot notice it only while it writes a part itself: then the file
// gets its old time, and what goes into that very part is lost.
void test_writer() {
  all_pieces = 4096;  // so that it writes all parts
  scatter(), ops.clear(), noting = true, tidy(), noting = false;
  const std::vector<Op> all = ops;
  int refused = 0, lost = 0, stopped = 0, passed = 0;
  for (size_t part = 0; part < 4; part++) {
    write_to = static_cast<off_t>(part * kPart + 100);
    std::vector<char> wanted(truth.begin(), truth.begin() + kSize);
    std::copy_n("news", 4, &wanted[static_cast<size_t>(write_to)]);
    for (size_t before = 0; before < all.size(); before++) {
      scatter(), usleep(1000);
      ops.clear(), noting = true, write_before = before;
      const std::string said = why([] { rowhide::tidy(path, {}, kPart); });
      noting = false;
      struct stat about;
      assert(ops.size() > before && stat(path.c_str(), &about) == 0);
      const Op &op = all[before];
      const bool shows = about.st_mtimespec.tv_sec == written.tv_sec && about.st_mtimespec.tv_nsec == written.tv_nsec;
      const bool missing = op.kind == Op::kHole || (op.kind == Op::kWrite && !op.copy);
      if (missing && op.offset == part * kPart) {
        assert(said.empty() && now() != wanted && is_clean()), lost++;
      } else if (said.empty()) {
        assert(now() == wanted && is_clean() && (shows || missing)), passed++;
      } else if (said.find("does not give back") != std::string::npos) {
        assert(op.kind == Op::kSettle && now() == wanted && rowhide::is_half_tidy(path)), stopped++;
        real<int(const char *)>("unlink")(copy_of().c_str());
      } else {
        assert(said.find("has written into") != std::string::npos && now() == wanted && is_clean() && shows);
        refused++;
      }
    }
  }
  write_before = SIZE_MAX, all_pieces = 0;
  assert(lost == 6 && stopped == 3 && refused > 40 && passed > 30);
}

// Two at once, or another program that has the file open
void test_others() {
  scatter();
  int ready[2], over[2];
  for (const bool tidies : {true, false}) {
    assert(pipe(ready) == 0 && pipe(over) == 0);
    const pid_t child = fork();
    if (child == 0) {
      close(over[1]);  // so that it also ends if this test does
      char c = 0;
      const auto wait = [&] { return write(ready[1], &c, 1) == 1 && read(over[0], &c, 1) == 1; };
      if (tidies) {
        int calls = 0;
        rowhide::tidy(path, [&](double) { return calls++ != 1 || wait(); }, kPart);
      } else if (open(path.c_str(), O_RDONLY) < 0 || !wait()) {
        _exit(1);
      }
      _exit(0);
    }
    char c = 0;
    int status = 0;
    assert(read(ready[0], &c, 1) == 1);
    assert(refuses(tidies ? "already runs" : "another program") && is_there(copy_of()) == tidies);
    assert(write(over[1], &c, 1) == 1 && waitpid(child, &status, 0) == child && status == 0);
    assert(now() == std::vector(truth.begin(), truth.begin() + kSize) && is_clean());
    for (const int end : {ready[0], ready[1], over[0], over[1]}) close(end);
  }
}

}  // namespace

int main() {
  std::mt19937_64 random(0);
  while (truth.size() < (16 << 20) + 12345) truth.push_back(static_cast<char>(random()));
  const int file = mkstemp(path.data());
  assert(file >= 0);
  close(file);
  std::signal(SIGABRT, [](int) {
    noting = false;
    for (const char *const end : {"", ".tidy", ".link"}) unlink((path + end).c_str());
  });
  test_tidy();
  test_when_not_to();
  test_kill();
  quick = true;
  test_power_loss();
  test_changes();
  test_writer();
  quick = false;
  test_others();
  unlink(path.c_str());
  puts("pieces: ok");
}
