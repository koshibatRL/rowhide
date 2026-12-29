#include "cores.h"

#include <Accelerate/Accelerate.h>
#include <IOKit/IOKitLib.h>
#include <arm_neon.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace rowhide {
namespace {

constexpr int kRows = 256;     // of a matrix that a core calculates at once
constexpr size_t kMostTokens = 512;  // for which it does so, as they all need memory
constexpr int kWeights = 256;  // in a block of either format

struct BlockQ4K {
  float16_t d, dmin;
  uint8_t scales[12];
  uint8_t q[128];
};
struct BlockQ6K {
  uint8_t low[128], high[64];
  int8_t scales[16];
  float16_t d;
};
static_assert(sizeof(BlockQ4K) == 144 && sizeof(BlockQ6K) == 210);

// 16 numbers times scale, plus least
void put(float *to, uint8x16_t numbers, float32x4_t scale, float32x4_t least) {
  const uint16x8_t low = vmovl_u8(vget_low_u8(numbers)), high = vmovl_high_u8(numbers);
  vst1q_f32(to, vfmaq_f32(least, scale, vcvtq_f32_u32(vmovl_u16(vget_low_u16(low)))));
  vst1q_f32(to + 4, vfmaq_f32(least, scale, vcvtq_f32_u32(vmovl_high_u16(low))));
  vst1q_f32(to + 8, vfmaq_f32(least, scale, vcvtq_f32_u32(vmovl_u16(vget_low_u16(high)))));
  vst1q_f32(to + 12, vfmaq_f32(least, scale, vcvtq_f32_u32(vmovl_high_u16(high))));
}

void widen(const BlockQ4K &b, float *to) {
  const float d = b.d, dmin = b.dmin;
  for (int i = 0; i < 8; i++, to += 32) {
    const int j = i % 4;
    const int s = i < 4 ? b.scales[j] & 63 : (b.scales[j + 8] & 15) | (b.scales[j] >> 6) << 4;
    const int m = i < 4 ? b.scales[j + 4] & 63 : b.scales[j + 8] >> 4 | (b.scales[j + 4] >> 6) << 4;
    const float32x4_t scale = vdupq_n_f32(d * static_cast<float>(s));
    const float32x4_t least = vdupq_n_f32(-dmin * static_cast<float>(m));
    for (int k = 0; k < 32; k += 16) {
      const uint8x16_t two = vld1q_u8(b.q + i / 2 * 32 + k);
      put(to + k, i % 2 == 0 ? vandq_u8(two, vdupq_n_u8(15)) : vshrq_n_u8(two, 4), scale, least);
    }
  }
}

void widen(const BlockQ6K &b, float *to) {
  const uint8x16_t four = vdupq_n_u8(15), two = vdupq_n_u8(3);
  for (int i = 0; i < 16; i++, to += 16) {
    const int half = i / 8, part = i % 8 / 2, k = i % 2 * 16;
    const uint8x16_t l = vld1q_u8(b.low + 64 * half + part % 2 * 32 + k);
    const int8x16_t down = vdupq_n_s8(static_cast<int8_t>(-2 * part));
    const uint8x16_t h = vandq_u8(vshlq_u8(vld1q_u8(b.high + 32 * half + k), down), two);
    const uint8x16_t q = vorrq_u8(part < 2 ? vandq_u8(l, four) : vshrq_n_u8(l, 4), vshlq_n_u8(h, 4));
    const float scale = static_cast<float>(b.d) * static_cast<float>(b.scales[i]);
    put(to, q, vdupq_n_f32(scale), vdupq_n_f32(-32 * scale));
  }
}

template <typename Block>
void widen(const char *from, int width, int rows, float *to) {
  const auto *blocks = reinterpret_cast<const Block *>(from);
  for (int i = 0; i < rows * (width / kWeights); i++) widen(blocks[i], to + i * kWeights);
}

// x/(1 + exp(-x)) of each number, the same whatever its neighbors are
float32x4_t silu(float32x4_t x) {
  const float32x4_t y = vminq_f32(vmaxq_f32(vnegq_f32(x), vdupq_n_f32(-87)), vdupq_n_f32(87));
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(y, 1.44269504088896341f));  // e^y = 2^n * e^r
  float32x4_t r = vfmsq_n_f32(y, n, 0.693359375f);
  r = vfmsq_n_f32(r, n, -2.12194440e-4f);
  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  for (const float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f,
                        5.0000001201e-1f, 1.f, 1.f}) {
    p = vfmaq_f32(vdupq_n_f32(c), p, r);
  }
  const int32x4_t power = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vdivq_f32(x, vfmaq_f32(vdupq_n_f32(1), p, vreinterpretq_f32_s32(power)));
}

// Some rows of a matrix as 32-bit numbers
void widen(const char *from, Format format, int width, int rows, float *to) {
  if (format == Format::kQ4K) return widen<BlockQ4K>(from, width, rows, to);
  if (format == Format::kQ6K) return widen<BlockQ6K>(from, width, rows, to);
  if (format != Format::kF32) throw std::runtime_error("the CPU has no kernel for this format");
  std::memcpy(to, from, static_cast<size_t>(rows) * row_bytes(format, width));
}

// On an M2 Pro, Accelerate calculates small products in another way, with other bits: a single
// token always, and several if there are fewer than about 25,000 multiplications. So a product with
// this matrix gets at least so many tokens. Those that are not needed are zeros.
int least_tokens(int width, int rows) {
  const int last = rows % kRows == 0 ? kRows : rows % kRows;
  return std::max(2, (1 << 15) / (width * last) + 1);
}

size_t size(int a, int b) { return static_cast<size_t>(a) * static_cast<size_t>(b); }

struct Room {
  std::vector<float> x, half, result;
};

// An expert on its way, for some of its tokens: first the inputs come together, then gate and up, a
// few rows at a time, and when all of these are there, down.
struct Job {
  Cores::Expert expert;
  std::unique_ptr<Room> room;  // from the first stage until the result is in the sum
  int tokens = 0;              // rows of what is in the room
  int left = 0;                // pieces until the next stage
  bool done = false;
};
enum Stage { kGather, kIn, kOut };
struct Task {
  Job *job;
  Stage stage;
  int row = 0;
};
struct Scratch {
  std::vector<float> weights, gate, up;
};

}  // namespace

Chip chip() {
  static const Chip here = [] {
    Chip c;
    size_t bytes = sizeof(int);
    sysctlbyname("hw.perflevel0.physicalcpu", &c.fast_cores, &bytes, nullptr, 0);
    sysctlbyname("hw.perflevel0.cpusperl2", &c.for_each_unit, &bytes, nullptr, 0);
    const io_service_t gpu =
        IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
    if (gpu == IO_OBJECT_NULL) return c;
    const CFTypeRef count =
        IORegistryEntryCreateCFProperty(gpu, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (count && CFGetTypeID(count) == CFNumberGetTypeID()) {
      CFNumberGetValue(static_cast<CFNumberRef>(count), kCFNumberIntType, &c.gpu_cores);
    }
    if (count) CFRelease(count);
    IOObjectRelease(gpu);
    return c;
  }();
  return here;
}

double best_share(const Chip &chip, int tokens) {
  // About the best of some shares on an M2 Pro, with two models. The CPU is slow when few tokens use
  // an expert, probably because it has to turn the weights into 32-bit numbers first.
  const double share = tokens < 64 ? 0.1 : tokens < 512 ? 0.2 : tokens < 1024 ? 0.25 : 0.3;
  // It has 8 GPU cores for each unit. With more of them, the CPU gets less; I couldn't try that.
  const int units = std::max(1, chip.fast_cores / std::max(1, chip.for_each_unit));
  return share * std::min(1.0, 8.0 * units / std::max(1, chip.gpu_cores));
}

struct Cores::Inside {
  std::mutex mutex, adding;
  std::condition_variable news, end;
  std::deque<Task> tasks;                   // those of the experts that came first are in front
  std::deque<std::unique_ptr<Job>> jobs;    // that are not in the sum yet, in their order
  std::vector<std::unique_ptr<Room>> rooms;  // that are free
  std::map<int, size_t> parts;              // of each expert, those that still need its matrices
  std::vector<int> finished;
  bool stops = false;
  Sizes sizes{};
  const float *x = nullptr;
  float *sum = nullptr;
  std::vector<char> seen;  // tokens that have a sum
  std::vector<std::thread> threads;

  void product(const char *w, Format format, const float *from, int tokens, int width, int row, int rows,
               std::vector<float> &weights, float *to, int step) const;
  void run(const Task &task, Scratch &scratch) const;
  void add(const Job &job);
  void add_those_in_order();
  void work();
};

// to = from*w for some tokens, and only some rows of w. Between two rows of the result are step
// numbers.
void Cores::Inside::product(const char *w, Format format, const float *from, int tokens, int width, int row,
                            int rows, std::vector<float> &weights, float *to, int step) const {
  weights.resize(size(rows, width));
  widen(w + static_cast<size_t>(row) * row_bytes(format, width), format, width, rows, weights.data());
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, tokens, rows, width, 1, from, width, weights.data(),
              width, 0, to, step);
}

void Cores::Inside::run(const Task &task, Scratch &s) const {
  Job &job = *task.job;
  Room &room = *job.room;
  const Expert &e = job.expert;
  const int width = sizes.width, hidden = sizes.hidden, row = task.row;
  if (task.stage == kGather) {
    const int count = static_cast<int>(e.uses.size());
    job.tokens = std::max({count, least_tokens(width, hidden), least_tokens(hidden, width)});
    room.x.resize(size(job.tokens, width)), room.half.resize(size(job.tokens, hidden));
    room.result.resize(size(job.tokens, width));
    for (int i = 0; i < count; i++) {
      std::copy_n(x + size(e.uses[static_cast<size_t>(i)].token, width), width, room.x.data() + size(i, width));
    }
    std::fill_n(room.x.data() + size(count, width), size(job.tokens - count, width), 0.f);
  } else if (task.stage == kIn) {
    const int rows = std::min(kRows, hidden - row);
    s.gate.resize(size(job.tokens, rows)), s.up.resize(size(job.tokens, rows));
    product(e.gate, sizes.in, room.x.data(), job.tokens, width, row, rows, s.weights, s.gate.data(), rows);
    product(e.up, sizes.in, room.x.data(), job.tokens, width, row, rows, s.weights, s.up.data(), rows);
    for (int t = 0; t < job.tokens; t++) {
      const float *gate = s.gate.data() + size(t, rows), *up = s.up.data() + size(t, rows);
      float *to = room.half.data() + size(t, hidden) + row;
      for (int i = 0; i < rows; i += 4) vst1q_f32(to + i, vmulq_f32(silu(vld1q_f32(gate + i)), vld1q_f32(up + i)));
    }
  } else {
    product(e.down, sizes.out, room.half.data(), job.tokens, hidden, row, std::min(kRows, width - row), s.weights,
            room.result.data() + row, width);
  }
}

void Cores::Inside::add(const Job &job) {
  const int width = sizes.width;
  for (size_t i = 0; i < job.expert.uses.size(); i++) {
    const Use &use = job.expert.uses[i];
    const float *from = job.room->result.data() + size(static_cast<int>(i), width);
    float *to = sum + size(use.token, width);
    char &there = seen[static_cast<size_t>(use.token)];
    for (int j = 0; j < width; j += 4) {
      const float32x4_t before = there ? vld1q_f32(to + j) : vdupq_n_f32(0);
      vst1q_f32(to + j, vfmaq_n_f32(before, vld1q_f32(from + j), use.weight));
    }
    there = 1;
  }
}

// Sums depend on the order, so each result waits for those before it.
void Cores::Inside::add_those_in_order() {
  const std::lock_guard one(adding);
  for (;;) {
    std::unique_lock lock(mutex);
    if (jobs.empty() || !jobs.front()->done) return;
    Job &job = *jobs.front();
    lock.unlock();
    add(job);
    lock.lock();
    rooms.push_back(std::move(job.room));
    jobs.pop_front();
    if (jobs.empty()) end.notify_all();
  }
}

void Cores::Inside::work() {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);  // the threads are here
  Scratch scratch;
  std::unique_lock lock(mutex);
  for (;;) {
    news.wait(lock, [this] { return stops || !tasks.empty(); });
    if (stops) return;
    const Task task = tasks.front();
    tasks.pop_front();
    Job &job = *task.job;
    if (task.stage == kGather && !rooms.empty()) job.room = std::move(rooms.back()), rooms.pop_back();
    lock.unlock();
    if (!job.room) job.room = std::make_unique<Room>();
    run(task, scratch);
    lock.lock();
    if (task.stage != kGather && --job.left > 0) continue;
    if (task.stage == kOut) {
      job.done = true;
      if (const int name = job.expert.name; --parts[name] == 0) finished.push_back(name);
      lock.unlock();
      add_those_in_order();
      lock.lock();
      continue;
    }
    const int rows = task.stage == kGather ? sizes.hidden : sizes.width;
    for (int row = (rows - 1) / kRows * kRows; row >= 0; row -= kRows, job.left++) {
      tasks.push_front({&job, task.stage == kGather ? kIn : kOut, row});
    }
    news.notify_all();
  }
}

Cores::Cores(int threads) : inside_(std::make_unique<Inside>()) {
  for (int i = 0; i < threads; i++) inside_->threads.emplace_back([this] { inside_->work(); });
}

Cores::~Cores() {
  {
    const std::lock_guard lock(inside_->mutex);
    inside_->stops = true;
  }
  inside_->news.notify_all();
  for (std::thread &each : inside_->threads) each.join();
}

void Cores::begin(const Sizes &sizes, const float *x, float *sum, int n) {
  Inside &in = *inside_;
  in.sizes = sizes, in.x = x, in.sum = sum;
  in.seen.assign(static_cast<size_t>(n), 0);
  in.finished.clear(), in.parts.clear();
}

void Cores::give(Expert expert) {
  Inside &in = *inside_;
  {
    const std::lock_guard lock(in.mutex);
    const auto &uses = expert.uses;
    for (size_t from = 0; from < uses.size(); from += kMostTokens) {
      const auto begin = uses.begin() + static_cast<ptrdiff_t>(from);
      auto job = std::make_unique<Job>();
      job->expert = {expert.name, expert.gate, expert.up, expert.down,
                     {begin, begin + static_cast<ptrdiff_t>(std::min(kMostTokens, uses.size() - from))}};
      in.tasks.push_back({job.get(), kGather});
      in.jobs.push_back(std::move(job));
      in.parts[expert.name]++;
    }
  }
  in.news.notify_all();
}

bool Cores::wait(int most_us) {
  Inside &in = *inside_;
  std::unique_lock lock(in.mutex);
  const auto there = [&in] { return in.jobs.empty(); };
  if (most_us == 0) {
    in.end.wait(lock, there);
  } else if (!in.end.wait_for(lock, std::chrono::microseconds(most_us), there)) {
    return false;
  }
  for (size_t t = 0; t < in.seen.size(); t++) {
    if (!in.seen[t]) std::fill_n(in.sum + t * static_cast<size_t>(in.sizes.width), in.sizes.width, 0.f);
  }
  return true;
}

std::vector<int> Cores::finished() {
  const std::lock_guard lock(inside_->mutex);
  return std::exchange(inside_->finished, {});
}

}  // namespace rowhide
