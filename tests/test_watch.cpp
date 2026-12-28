// Disturbs the computer and looks whether the notes tell: programs that work, read and use the GPU,
// and a file in and out of the page cache. Heat, battery, display and swapping come from made-up
// notes.
// Others may work at the same time, so the checks compare with what this program did itself, as
// getrusage(), wait4(), read() and Metal tell it, and take the rest of the note as it is.
#include "watch.h"

#include <CoreGraphics/CoreGraphics.h>
#include <fcntl.h>
#include <libproc.h>
#include <mach/mach.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" id MTLCreateSystemDefaultDevice();

namespace {

using engine::Limits;
using engine::Note;
using Texts = std::vector<std::string>;

constexpr size_t kBig = 300'000'000 / 16384 * 16384, kSmall = 64 << 20, kPart = 4 << 20;
constexpr uint64_t kUnknown = std::numeric_limits<uint64_t>::max();
constexpr double kNoTime = std::numeric_limits<double>::quiet_NaN();

Texts files;  // to remove at the end

// Unlike assert() it leaves no large files behind.
void check(bool good, const std::string &what) {
  if (good) return;
  std::printf("watch: FAILED: %s\n", what.c_str());
  for (const std::string &path : files) std::remove(path.c_str());
  std::exit(1);
}

double now() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e9; }

double cpu_time(const rusage &used) {
  return static_cast<double>(used.ru_utime.tv_sec + used.ru_stime.tv_sec) +
         static_cast<double>(used.ru_utime.tv_usec + used.ru_stime.tv_usec) / 1e6;
}

double own_time() {
  rusage used{};
  getrusage(RUSAGE_SELF, &used);
  return cpu_time(used);
}

// The time that all cores together had nothing to do.
double idle_time() {
  natural_t cores = 0;
  processor_info_array_t list = nullptr;
  mach_msg_type_number_t count = 0;
  check(host_processor_info(mach_host_self(), PROCESSOR_CPU_LOAD_INFO, &cores, &list, &count) ==
            KERN_SUCCESS, "no idle time");
  double ticks = 0;
  for (natural_t i = 0; i < cores; i++) {
    ticks += reinterpret_cast<processor_cpu_load_info *>(list)[i].cpu_ticks[CPU_STATE_IDLE];
  }
  vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(list), count * sizeof(integer_t));
  return ticks / 100;
}

struct Interval {
  Note before, after;
  double mine, idle;  // CPU time of this program and of nobody, from other sources than the notes
  double waited;      // how much longer the look at these took, if others had all the cores
  double seconds() const { return static_cast<double>(after.ns - before.ns) / 1e9; }
  double cores() const { return (after.cpu_s - before.cpu_s - mine) / seconds(); }
};

Interval during(const std::function<void()> &work) {
  Interval interval{};
  const double start = now(), was = own_time(), idle = idle_time();
  interval.before = engine::take_note();
  work();
  interval.after = engine::take_note();
  interval.mine = own_time() - was;
  interval.idle = idle_time() - idle;
  interval.waited = now() - start - interval.seconds();
  return interval;
}

bool says(const Texts &found, const std::string &part) {
  return std::any_of(found.begin(), found.end(), [&](const std::string &text) {
    return text.find(part) != std::string::npos;
  });
}

bool blames_cores(const Interval &interval, double limit) {
  Limits limits;
  limits.other_cores = limit;
  return says(problems(interval.before, interval.after, limits), "other programs kept");
}

bool blames_disk(const Interval &interval, double bytes) {
  Limits limits;
  limits.other_disk_per_s = static_cast<uint64_t>(std::max(bytes, 0.0) / interval.seconds());
  return says(problems(interval.before, interval.after, limits), "other programs read");
}

// Works mostly within the kernel, so that this kind of time must be counted too.
void burn(double seconds) {
  for (const double end = now() + seconds; now() < end;) {
    for (int i = 0; i < 100; i++) getppid();
  }
}

// Runs the work in other processes. Returns their CPU time.
double elsewhere(int processes, const std::function<bool()> &work) {
  std::vector<pid_t> children;
  for (int i = 0; i < processes; i++) {
    const pid_t child = fork();
    if (child == 0) _exit(work() ? 0 : 1);
    check(child > 0, "fork");
    children.push_back(child);
  }
  double seconds = 0;
  for (const pid_t child : children) {
    int status = 1;
    rusage used{};
    check(wait4(child, &status, 0, &used) == child && status == 0, "the other process");
    seconds += cpu_time(used);
  }
  return seconds;
}

void test_cores() {
  const auto pause = [] { usleep(1'000'000); };
  const auto cores = static_cast<double>(std::thread::hardware_concurrency());
  Interval quiet = during(pause);
  int wrong = 0;
  bool right = false;
  for (int round = 0; round < 5 && !right; round++) {
    double theirs = 0;
    const Interval other = during([&] {
      theirs = elsewhere(2, [] {
        burn(1);
        return true;
      });
    });
    const Interval own = during([] {
      std::thread second(burn, 1);
      burn(1);
      second.join();
    });
    const Interval later = during(pause);
    std::printf("cores of others: %.2f in a quiet second, %.2f while another program used %.2f, "
                "%.2f while this one used %.2f, %.2f in a quiet second\n", quiet.cores(),
                other.cores(), theirs / other.seconds(), own.cores(), own.mine / own.seconds(),
                later.cores());

    // these hold no matter what the others do
    const double share = theirs / other.seconds();
    check(blames_cores(other, 0.9 * share), "the work of another process is not found");
    check(share < 0.4 || blames_cores(other, Limits{}.other_cores), "it is within the limits");
    check(own.mine > 0.2, "this process got no CPU");
    for (const Interval &one : {quiet, other, own, later}) {
      check(std::abs(one.after.own_cpu_s - one.before.own_cpu_s - one.mine) < 0.02,
            "the CPU time of this process is wrong");
      // the kernel leaves out up to 0.4 cores when others work and wait in turn; the system time of
      // the work above is almost 2
      const double all = (one.after.cpu_s - one.before.cpu_s + one.idle) / one.seconds();
      check(all > cores - 1 && all < cores * (1 + one.waited / one.seconds()) + 0.25,
            "the CPU time of the computer is wrong: " + std::to_string(all));
      check(!blames_cores(one, one.cores() + 0.1),
            "others are blamed for the work of this process");
      check(blames_cores(one, one.cores() - 0.1), "less than the others did is found");
    }

    // and these when the others do about the same all the time, with cores to spare
    if (std::abs(quiet.cores() - later.cores()) < 0.5 && later.cores() < cores - 3) {
      const double limit = std::max(quiet.cores(), later.cores()) + 1;
      right = blames_cores(other, limit) && !blames_cores(own, limit) &&
              !blames_cores(quiet, limit) && !blames_cores(later, limit);
      wrong += !right;  // once or twice: others may have started and stopped in between
    }
    quiet = later;
  }
  check(right || wrong < 4, "another process and this one are not told apart");
  if (!right) std::puts("cores: the others did not keep still, so only the exact checks count");
}

bool read_part(const std::string &path, size_t offset, size_t bytes, bool from_disk) {
  const int file = open(path.c_str(), O_RDONLY);
  if (file < 0 || fcntl(file, F_RDAHEAD, 0) != 0) return false;  // only what is asked for
  if (from_disk && fcntl(file, F_NOCACHE, 1) != 0) return false;
  void *part = nullptr;
  if (posix_memalign(&part, 16384, kPart) != 0) return false;
  size_t done = 0;
  while (done < bytes) {
    const ssize_t got = pread(file, part, std::min(kPart, bytes - done),
                              static_cast<off_t>(offset + done));
    if (got <= 0) break;
    done += static_cast<size_t>(got);
  }
  std::free(part);
  close(file);
  return done == bytes;
}

std::string make_file(size_t bytes) {
  char path[] = "/tmp/test_watch.XXXXXX";
  const int file = mkstemp(path);
  check(file >= 0, "no temporary file");
  files.push_back(path);
  std::vector<uint32_t> part(kPart / sizeof(uint32_t));
  arc4random_buf(part.data(), kPart);
  fcntl(file, F_NOCACHE, 1);
  for (size_t done = 0; done < bytes; done += kPart) {
    const size_t now_bytes = std::min(kPart, bytes - done);
    part[0]++;
    check(write(file, part.data(), now_bytes) == static_cast<ssize_t>(now_bytes), "disk full");
  }
  fsync(file);
  close(file);
  return path;
}

void test_disk() {
  const std::string path = make_file(kBig);
  const auto grown = [](const Interval &interval, uint64_t Note::*counter) {
    return static_cast<double>(interval.after.*counter - interval.before.*counter);
  };
  const auto read_all = [&] { return read_part(path, 0, kBig, true); };
  constexpr double kSlack = 10e6, kBytes = kBig;
  int wrong = 0;
  bool right = false;
  for (int round = 0; round < 10 && !right; round++) {
    check(engine::drop_from_cache(path) < 0.01, "the large file stays in the page cache");
    const Interval other = during([&] { elsewhere(1, read_all); });
    const Interval own = during([&] { check(read_all(), "cannot read"); });
    const auto pause = static_cast<useconds_t>(1e6 * std::max(own.seconds(), other.seconds()));
    const Interval quiet = during([&] { usleep(pause); });
    const auto rest = [&](const Interval &interval, double mine) {
      return grown(interval, &Note::disk_read) - mine + grown(interval, &Note::disk_written);
    };
    std::printf("MB of others: %.0f while another program read %.0f, %.0f while this one did, "
                "%.0f in the same time without (%.2f s)\n", rest(other, 0) / 1e6, kBytes / 1e6,
                rest(own, kBytes) / 1e6, rest(quiet, 0) / 1e6, quiet.seconds());

    // these hold no matter what the others do
    check(blames_disk(other, 0.95 * kBytes), "the reading of another process is not found");
    check(says(problems(other.before, other.after, Limits{}), "other programs read"),
          "it is within the limits");
    check(grown(other, &Note::own_disk_read) < kSlack, "this process read nothing");
    check(grown(quiet, &Note::own_disk_read) < kSlack, "this process read nothing");
    check(std::abs(grown(own, &Note::own_disk_read) - kBytes) < kSlack,
          "the reading of this process is wrong");
    check(rest(own, kBytes) > -kSlack, "the reading of the computer is wrong");
    check(!blames_disk(own, std::max(rest(own, kBytes), 0.0) + 2 * kSlack),
          "others are blamed for the reading of this process");
    check(rest(own, kBytes) < 2 * kSlack || blames_disk(own, rest(own, kBytes) - 2 * kSlack),
          "less than the others read is found");

    // and these when the others leave the disk alone
    if (rest(quiet, 0) < kBytes / 4) {
      right = blames_disk(other, kBytes / 2) && !blames_disk(own, kBytes / 2) &&
              !blames_disk(quiet, kBytes / 2);
      wrong += !right;
    }
  }
  check(right || wrong < 4, "the reading of others and of this process are not told apart");
  if (!right) std::puts("disk: others read all the time, so only the exact checks count");
}

// Sends a message to an object of Objective-C, which this file is not written in.
template <typename Result = id, typename... Arguments>
Result send(id object, const char *name, Arguments... arguments) {
  return reinterpret_cast<Result (*)(id, SEL, Arguments...)>(objc_msgSend)(
      object, sel_registerName(name), arguments...);
}
id make(const char *name) {
  return send(send(reinterpret_cast<id>(objc_getClass(name)), "alloc"), "init");
}

// Keeps the GPU busy with numbers that nobody needs, from two queues in turn.
class GpuWork {
 public:
  GpuWork() {
    const id pool = make("NSAutoreleasePool");
    const id text = send(reinterpret_cast<id>(objc_getClass("NSString")), "stringWithUTF8String:",
                         "kernel void spin(device uint *out [[buffer(0)]],\n"
                         "                 uint i [[thread_position_in_grid]]) {\n"
                         "  uint x = i;\n"
                         "  for (uint k = 0; k < 20000; k++) x = x * 1664525u + (x >> 7) + 1u;\n"
                         "  out[i & 1023] = x;\n"
                         "}\n");
    const id name = send(reinterpret_cast<id>(objc_getClass("NSString")), "stringWithUTF8String:",
                         "spin");
    const id library = send(device_, "newLibraryWithSource:options:error:", text, id{}, id{});
    const id function = send(library, "newFunctionWithName:", name);
    kernel_ = send(device_, "newComputePipelineStateWithFunction:error:", function, id{});
    out_ = send(device_, "newBufferWithLength:options:", 4096UL, 0UL);
    check(kernel_ != nullptr && out_ != nullptr, "no kernel for the GPU");
    send<void>(function, "release");
    send<void>(library, "release");
    send<void>(pool, "drain");
    for (id &queue : queues_) queue = send(device_, "newCommandQueue");
    check(queues_[0] != nullptr && queues_[1] != nullptr, "no queue for the GPU");
  }

  // Replaces one of the queues. The system forgets what the old one did.
  void renew() {
    send<void>(queues_[0], "release");
    queues_[0] = send(device_, "newCommandQueue");
    check(queues_[0] != nullptr, "no queue for the GPU");
  }

  // Returns the time that the GPU took, which is this or a little more.
  double run(double seconds) {
    struct Size { unsigned long x, y, z; };
    double took = 0;
    for (int i = 0; took < seconds; i++) {
      const id pool = make("NSAutoreleasePool");
      const id commands = send(queues_[i % 2], "commandBuffer");
      const id encoder = send(commands, "computeCommandEncoder");
      send<void>(encoder, "setComputePipelineState:", kernel_);
      send<void>(encoder, "setBuffer:offset:atIndex:", out_, 0UL, 0UL);
      send<void>(encoder, "dispatchThreads:threadsPerThreadgroup:", Size{1 << 17, 1, 1},
                 Size{64, 1, 1});
      send<void>(encoder, "endEncoding");
      send<void>(commands, "commit");
      send<void>(commands, "waitUntilCompleted");
      const double one = send<double>(commands, "GPUEndTime") -
                         send<double>(commands, "GPUStartTime");
      check(one > 0, "the GPU did nothing");
      took += one;
      send<void>(pool, "drain");
    }
    return took;
  }

 private:
  id device_ = MTLCreateSystemDefaultDevice(), kernel_ = nullptr, out_ = nullptr;
  id queues_[2] = {};
};

// This program once more, as another process that uses the GPU when it is told to.
class Other {
 public:
  explicit Other(const std::string &program)
      : pipe_(popen(("'" + program + "' gpu").c_str(), "r+"), pclose) {
    check(pipe_ != nullptr, "cannot start the other process");
    run(0);  // until it is ready
  }
  double run(double seconds) { return ask(seconds); }
  void renew() { ask(-1); }

  // What the other process does.
  static int serve() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    GpuWork work;
    double seconds = 0;
    while (std::scanf("%lf", &seconds) == 1) {
      if (seconds < 0) work.renew();
      std::printf("%f\n", work.run(seconds));
    }
    return 0;
  }

 private:
  double ask(double seconds) {
    std::fprintf(pipe_.get(), "%f\n", seconds);
    std::fflush(pipe_.get());
    double took = -1;
    check(std::fscanf(pipe_.get(), "%lf", &took) == 1 && took >= seconds, "the other process");
    return took;
  }

  std::unique_ptr<FILE, int (*)(FILE *)> pipe_;
};

double gpu_of_all(const Interval &interval) {
  return interval.after.gpu_s - interval.before.gpu_s;
}
double gpu_of_this(const Interval &interval) {
  return interval.after.own_gpu_s - interval.before.own_gpu_s;
}
double gpu_of_others(const Interval &interval) {
  return gpu_of_all(interval) - gpu_of_this(interval);
}

bool blames_gpu(const Interval &interval, double seconds) {
  Limits limits;
  limits.other_gpu = seconds / interval.seconds();
  return says(problems(interval.before, interval.after, limits), "used the GPU");
}

void test_gpu(const std::string &program) {
  constexpr double kWork = 0.3, kLess = 0.1;
  const auto pause = [] { usleep(300'000); };
  GpuWork work;
  Other old(program);
  old.run(kWork);  // before the notes, so that it must not count
  Interval quiet = during(pause);
  int wrong = 0;
  bool right = false;
  for (int round = 0; round < 3 && !right; round++) {
    double theirs = 0, mine = 0, anew = 0, last = 0, first = 0;
    const Interval other = during([&] { theirs = old.run(kWork); });
    const Interval own = during([&] { mine = work.run(kWork); });
    // a queue that is gone must not hide what the others do, here and there
    const Interval renewed = during([&] {
      old.renew(), work.renew();
      anew = old.run(kLess);
      last = work.run(kLess);
    });
    std::unique_ptr<Other> fresh;
    const Interval started = during([&] {
      fresh = std::make_unique<Other>(program);
      first = fresh->run(kLess);
    });
    const Interval ended = during([&] {
      fresh.reset();
      usleep(100'000);  // the system cleans up a little later
    });
    const Interval later = during(pause);
    std::printf("GPU ms of others: %.0f in a quiet time, %.0f while another program used %.0f, "
                "%.0f while this one used %.0f, %.0f with new queues for %.0f, %.0f while one "
                "started and used %.0f, %.0f while it ended, %.0f in a quiet time\n",
                1e3 * gpu_of_others(quiet), 1e3 * gpu_of_others(other), 1e3 * theirs,
                1e3 * gpu_of_others(own), 1e3 * mine, 1e3 * gpu_of_others(renewed), 1e3 * anew,
                1e3 * gpu_of_others(started), 1e3 * first, 1e3 * gpu_of_others(ended),
                1e3 * gpu_of_others(later));

    // these hold no matter what the others do
    for (const Interval &one : {quiet, other, own, renewed, started, ended, later}) {
      const double rest = gpu_of_others(one);
      check(rest > -1e-6, "the GPU time shrinks");
      check(!blames_gpu(one, rest + 0.01),
            "others are blamed for the work of this process on the GPU");
      check(rest < 0.01 || blames_gpu(one, rest - 0.01), "less than the others used is found");
    }
    for (const Interval &one : {quiet, other, started, ended, later}) {
      check(gpu_of_this(one) == 0, "this process did not use the GPU");
    }
    check(gpu_of_this(own) > 0 && gpu_of_this(own) < 1.1 * mine && gpu_of_this(renewed) > 0 &&
              gpu_of_this(renewed) < 1.1 * last,
          "the GPU time of this process is wrong");
    check(ended.after.gpu_ended > ended.before.gpu_ended &&
              says(problems(ended.before, ended.after, Limits{}), "GPU"),
          "the end of a program is not found");

    // and these when the others leave the GPU alone: beside them, the times would be shared out
    const Interval *const all[] = {&quiet, &other, &own, &renewed, &started, &later};
    if (gpu_of_others(quiet) < 0.01 && gpu_of_others(later) < 0.01 &&
        std::all_of(std::begin(all), std::end(all), [](const Interval *one) {
          return one->after.gpu_ended == one->before.gpu_ended;
        })) {
      const auto is = [](double time, double wanted) {
        return time > 0.95 * wanted && time < 1.05 * wanted + 0.02;
      };
      right = is(gpu_of_others(other), theirs) && blames_gpu(other, 0.95 * theirs) &&
              says(problems(other.before, other.after, Limits{}), "used the GPU") &&
              is(gpu_of_this(own), mine) && is(gpu_of_all(own), mine) &&
              !says(problems(own.before, own.after, Limits{}), "GPU") &&
              is(gpu_of_others(renewed), anew) && is(gpu_of_this(renewed), last) &&
              is(gpu_of_others(started), first) && gpu_of_others(ended) < 0.01 &&
              ended.after.gpu_ended == ended.before.gpu_ended + 1;
      wrong += !right;
    }
    quiet = later;
  }
  check(right || wrong < 2, "the GPU time of others and of this process are not told apart");
  if (!right) std::puts("GPU: others used it all the time, so only the exact checks count");
}

bool throws(const std::function<void()> &what) {
  try {
    what();
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

void test_cache() {
  const std::string path = make_file(kSmall);
  const auto share = [&](size_t offset, size_t bytes) {
    return engine::cached_share(path, offset, bytes);
  };
  const auto own_read = [&](const std::function<void()> &work) {
    const Interval interval = during(work);
    return interval.after.own_disk_read - interval.before.own_disk_read;
  };
  constexpr size_t kHalf = kSmall / 2;
  bool right = false;
  for (int round = 0; round < 5 && !right; round++) {  // others may need the memory just now
    const double dropped = engine::drop_from_cache(path);
    double none = 0;
    const uint64_t looked = own_read([&] {
      for (int i = 0; i < 20; i++) none = share(0, kSmall);
    });
    check(read_part(path, 0, kHalf, false), "cannot read");
    const double half = share(0, kSmall), first = share(0, kHalf), second = share(kHalf, kHalf);
    const double start = share(1, 1), end = share(kSmall - 1, 1), again = share(0, kSmall);
    check(read_part(path, 0, kSmall, false), "cannot read");
    const double all = share(0, kSmall);
    const uint64_t cached = own_read([&] { read_part(path, 0, kSmall, false); });
    const double left = engine::drop_from_cache(path);
    const uint64_t loaded = own_read([&] { read_part(path, 0, kSmall, false); });
    std::printf("cached: %.3f after dropping, %.3f after 20 looks, %.3f after reading a half "
                "(%.3f and %.3f), %.3f after reading all, %.3f after dropping; to read it again "
                "took %.1f MB from the disk, and %.1f MB when dropped\n", dropped, none, half,
                first, second, all, left, static_cast<double>(cached) / 1e6,
                static_cast<double>(loaded) / 1e6);
    right = dropped < 0.01 && none < 0.01 && looked < 100'000 && half > 0.45 && half < 0.6 &&
            first > 0.95 && second < 0.2 && start == 1 && end == 0 && again == half &&
            all > 0.95 && left < 0.01 && cached < 5'000'000 &&
            loaded > uint64_t{kSmall} * 95 / 100;
  }
  check(right, "the share of a file in the page cache is wrong");

  // dropping must not lose what was written a moment ago
  const std::string fresh(kPart, 'x');
  const int file = open(path.c_str(), O_RDWR);
  check(pwrite(file, fresh.data(), kPart, 0) == ssize_t{kPart}, "cannot write");
  check(engine::drop_from_cache(path) < 0.01, "written pages stay in the page cache");
  std::string back(kPart, ' ');
  check(pread(file, back.data(), kPart, 0) == ssize_t{kPart} && back == fresh, "data is lost");
  close(file);

  check(throws([&] { share(0, kSmall + 1); }) && throws([&] { share(kSmall + 1, 1); }) &&
            throws([&] { share(1, kUnknown); }) && throws([&] { share(0, 0); }),
        "a part that is not in the file has a share");
  check(throws([] { engine::cached_share("/nowhere", 0, 1); }) &&
            throws([] { engine::drop_from_cache("/nowhere"); }),
        "a file that does not exist has a share");
}

// Ten seconds, of which only the changes can be a problem.
void expect(const std::function<void(Note &, Note &)> &change, const Texts &wanted,
            const Limits &limits = {}) {
  Note before{5'000'000'000, 100, 10, 1000, 8'000'000'000, 9'000'000'000, 7'000'000'000,
              4'000'000'000, 0, false, false, false, 200, 20, 3};
  Note after = before;
  after.ns += 10'000'000'000;
  change(before, after);
  const Texts found = problems(before, after, limits);
  std::string both = "wanted:";
  for (const std::string &text : wanted) both += " [" + text + "]";
  both += " found:";
  for (const std::string &text : found) both += " [" + text + "]";
  check(found == wanted, both);
}

void test_problems() {
  using N = Note &;
  expect([](N, N) {}, {});

  const std::string busy = "other programs kept 0.36 cores busy";
  expect([](N, N b) { b.cpu_s += 3.4; }, {});
  expect([](N, N b) { b.cpu_s += 3.6; }, {busy});
  expect([](N, N b) { b.cpu_s += 53.4, b.own_cpu_s += 50; }, {});
  expect([](N, N b) { b.cpu_s += 53.6, b.own_cpu_s += 50; }, {busy});
  expect([](N, N b) { b.own_cpu_s += 3.4; }, {});
  expect([](N, N b) { b.own_cpu_s += 3.6; },
         {"this program used 0.36 cores more than all together"});
  expect([](N, N b) { b.cpu_s += 19; }, {}, {2, 0, 0});
  expect([](N, N b) { b.cpu_s += 21; }, {"other programs kept 2.10 cores busy"}, {2, 0, 0});

  const std::string gpu = "other programs used the GPU ";
  expect([](N, N b) { b.gpu_s += 0.49; }, {});
  expect([](N, N b) { b.gpu_s += 0.61; }, {gpu + "6% of the time"});
  expect([](N, N b) { b.gpu_s += 9.49, b.own_gpu_s += 9; }, {});
  expect([](N, N b) { b.gpu_s += 9.61, b.own_gpu_s += 9; }, {gpu + "6% of the time"});
  expect([](N, N b) { b.gpu_s += 2.9; }, {}, {0.35, 50'000'000, 200, 0.3});
  expect([](N, N b) { b.gpu_s += 3.1; }, {gpu + "31% of the time"}, {0.35, 50'000'000, 200, 0.3});
  expect([](N, N b) { b.gpu_ended += 2; },
         {"the GPU time of other programs that ended (2) is unknown"});
  expect([](N, N b) { b.gpu_s += 0.61, b.gpu_ended += 2; }, {gpu + "6% of the time"});

  const auto disk = [](int read, int written) {
    return "other programs read " + std::to_string(read) + " MB/s, and all together wrote " +
           std::to_string(written) + " MB/s";
  };
  expect([](N, N b) { b.disk_read += 499'000'000; }, {});
  expect([](N, N b) { b.disk_read += 510'000'000; }, {disk(51, 0)});
  expect([](N, N b) { b.disk_written += 499'000'000; }, {});
  expect([](N, N b) { b.disk_written += 510'000'000; }, {disk(0, 51)});
  expect([](N, N b) { b.disk_read += 300'000'000, b.disk_written += 199'000'000; }, {});
  expect([](N, N b) { b.disk_read += 300'000'000, b.disk_written += 210'000'000; }, {disk(30, 21)});
  expect([](N, N b) { b.disk_read += 9'499'000'000, b.own_disk_read += 9'000'000'000; }, {});
  expect([](N, N b) { b.disk_read += 9'510'000'000, b.own_disk_read += 9'000'000'000; },
         {disk(51, 0)});
  expect([](N, N b) { b.own_disk_read += 499'000'000; }, {});
  expect([](N, N b) { b.own_disk_read += 510'000'000; },
         {"this program read 51 MB/s from another disk"});
  expect([](N, N b) { b.own_disk_read += 400'000'000, b.disk_written += 510'000'000; },
         {disk(0, 51)});  // the one must not hide the other

  expect([](N, N b) { b.swapped += 1990; }, {});
  expect([](N, N b) { b.swapped += 2010; }, {"201 pages/s were swapped or compressed"});

  const std::string slow = "the system slows down because of heat, level ";
  expect([](N, N b) { b.heat = 1; }, {slow + "1"});
  expect([](N a, N b) { a.heat = 3, b.heat = 2; }, {slow + "3"});
  expect([](N a, N) { a.on_battery = true; }, {"on battery"});
  expect([](N, N b) { b.on_battery = true; }, {"on battery"});
  expect([](N a, N) { a.display_asleep = true; }, {"the display is asleep"});
  expect([](N, N b) { b.display_asleep = true; }, {"the display is asleep"});
  expect([](N a, N) { a.low_power = true; }, {"the low power mode is on"});
  expect([](N, N b) { b.low_power = true; }, {"the low power mode is on"});

  // what is unknown, in one note or in both, or went backwards
  const Texts no_cpu{"the CPU time is unknown"}, no_disk{"the use of the disk is unknown"};
  const Texts no_swap{"the swapping is unknown"}, no_heat{"the heat is unknown"};
  for (double Note::*time : {&Note::cpu_s, &Note::own_cpu_s}) {
    expect([&](N a, N) { a.*time = kNoTime; }, no_cpu);
    expect([&](N, N b) { b.*time = kNoTime; }, no_cpu);
    expect([&](N a, N b) { a.*time = b.*time = kNoTime; }, no_cpu);
    expect([&](N, N b) { b.*time -= 1; }, no_cpu);
  }
  for (uint64_t Note::*bytes : {&Note::disk_read, &Note::disk_written, &Note::own_disk_read,
                                &Note::swapped}) {
    const Texts &unknown = bytes == &Note::swapped ? no_swap : no_disk;
    expect([&](N a, N) { a.*bytes = kUnknown; }, unknown);
    expect([&](N, N b) { b.*bytes = kUnknown; }, unknown);
    expect([&](N a, N b) { a.*bytes = b.*bytes = kUnknown; }, unknown);
    expect([&](N, N b) { b.*bytes -= 1; }, unknown);
  }
  const Texts no_gpu{"the GPU time is unknown"};
  for (double Note::*time : {&Note::gpu_s, &Note::own_gpu_s}) {
    expect([&](N a, N) { a.*time = kNoTime; }, no_gpu);
    expect([&](N, N b) { b.*time = kNoTime; }, no_gpu);
    expect([&](N a, N b) { a.*time = b.*time = kNoTime; }, no_gpu);
    expect([&](N, N b) { b.*time -= 1; }, no_gpu);
  }
  expect([](N a, N) { a.gpu_ended = kUnknown; }, no_gpu);
  expect([](N, N b) { b.gpu_ended = kUnknown; }, no_gpu);
  expect([](N, N b) { b.gpu_ended -= 1; }, no_gpu);
  expect([](N a, N) { a.heat = -1; }, no_heat);
  expect([](N a, N b) { a.heat = 2, b.heat = -1; }, no_heat);

  // no time, or notes in the wrong order; the state still counts
  const std::string no_time = "no time passed between the notes";
  expect([](N a, N b) { b.ns = a.ns; }, {no_time});
  expect([](N a, N b) { b.ns = a.ns - 1; }, {no_time});
  expect([](N a, N b) { b.ns = a.ns, b.cpu_s += 9, b.swapped += 9, b.disk_read += 9; }, {no_time});
  expect([](N a, N b) { b.ns = a.ns, b.on_battery = true; }, {no_time, "on battery"});

  expect([](N, N b) { b.cpu_s += 3.6, b.swapped += 2010, b.heat = 1, b.low_power = true; },
         {busy, "201 pages/s were swapped or compressed", slow + "1", "the low power mode is on"});
}

void test_json() {
  check(engine::as_json({1, 2.5, 0.25, 3, 4, 5, 6, 7, 0, true, false, true, 8.5, 0.5, 9}) ==
            "{\"ns\": 1, \"cpu_s\": 2.500000, \"own_cpu_s\": 0.250000, \"swapped\": 3, "
            "\"disk_read\": 4, \"disk_written\": 5, \"own_disk_read\": 6, \"free_bytes\": 7, "
            "\"heat\": 0, \"on_battery\": true, \"display_asleep\": false, \"low_power\": true, "
            "\"gpu_s\": 8.500000, \"own_gpu_s\": 0.500000, \"gpu_ended\": 9}",
        "a note as JSON");
  check(engine::as_json({1, kNoTime, 0, kUnknown, 4, 5, 6, 7, -1, false, true, false, kNoTime, 0,
                         kUnknown}) ==
            "{\"ns\": 1, \"cpu_s\": null, \"own_cpu_s\": 0.000000, \"swapped\": null, "
            "\"disk_read\": 4, \"disk_written\": 5, \"own_disk_read\": 6, \"free_bytes\": 7, "
            "\"heat\": null, \"on_battery\": false, \"display_asleep\": true, "
            "\"low_power\": false, \"gpu_s\": null, \"own_gpu_s\": 0.000000, "
            "\"gpu_ended\": null}",
        "an unknown value as JSON");
}

uint64_t memory_in_use() {
  rusage_info_v4 own{};
  proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&own));
  return own.ri_phys_footprint;
}

// A note must be quick from the first one on, and take neither memory nor the disk.
void test_cost() {
  std::vector<double> times(1000);
  const Interval all = during([&] {
    for (double &time : times) {
      const double start = now();
      engine::take_note();
      time = 1e6 * (now() - start);
    }
  });
  const double first = times[0], cpu = 1e6 * all.mine / static_cast<double>(times.size());
  const uint64_t memory = memory_in_use();
  for (int i = 0; i < 1000; i++) engine::take_note();
  const uint64_t more = std::max(memory_in_use(), memory) - memory;
  std::sort(times.begin(), times.end());
  const double middle = times[times.size() / 2], most = times[times.size() * 99 / 100];
  std::printf("take_note(): first %.0f us, median %.0f us, 99%% within %.0f us, maximum %.0f us of "
              "%zu; %.0f us of CPU; 1,000 more took %.0f kB\n", first, middle, most, times.back(),
              times.size(), cpu, static_cast<double>(more) / 1e3);
  // the slowest few may have waited for a core, which is not the fault of the note
  check(middle < 500 && most < 2000 && cpu < 500, "a note takes too long");
  check(all.after.own_disk_read == all.before.own_disk_read, "a note reads from the disk");
  check(more < 4'000'000, "notes take more and more memory");
}

// CoreGraphics is too slow for a note, but must agree with it.
void test_display() {
  bool same = false, asleep = false;
  for (int i = 0; i < 10 && !same; i++) {
    if (i > 0) usleep(300'000);  // it may fall asleep or wake up right now
    asleep = CGDisplayIsAsleep(CGMainDisplayID()) != 0;
    same = engine::take_note().display_asleep == asleep;
  }
  check(same, asleep ? "the display is asleep, but the note says that it is on"
                     : "the display is on, but the note says that it is asleep");
  if (asleep) std::puts("display: asleep, as the note says; skipped whether it says so when on");
}

}  // namespace

int main(int count, char **arguments) {
  if (count > 1) return Other::serve();
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // or the other processes would print it once more
  test_cost();
  test_problems();
  test_json();
  test_cores();
  test_disk();
  test_cache();
  test_gpu(arguments[0]);
  test_display();
  std::puts(as_json(engine::take_note()).c_str());
  for (const std::string &path : files) std::remove(path.c_str());
  std::puts("watch: ok");
}
