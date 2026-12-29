#include "cores.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <pthread/qos.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace rowhide {
namespace {

constexpr int kRows = 256;     // of a matrix that a core calculates at once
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

size_t size(int a, int b) { return static_cast<size_t>(a) * static_cast<size_t>(b); }

// An expert on its way: first its inputs come together, then gate and up, a few rows at a time,
// and when all of these are there, down.
struct Job {
  Cores::Expert expert;
  int tokens = 0;  // rows of the following
  std::vector<float> x, half, result;
  int left = 0;    // pieces until the next stage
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

struct Cores::Inside {
  std::mutex mutex, adding;
  std::condition_variable news, end;
  std::deque<Task> tasks;                   // those of the experts that came first are in front
  std::deque<std::unique_ptr<Job>> jobs;    // that are not in the sum yet, in their order
  std::vector<std::unique_ptr<Job>> spare;  // for their memory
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
  const Expert &e = job.expert;
  const int width = sizes.width, hidden = sizes.hidden, row = task.row;
  if (task.stage == kGather) {
    // Accelerate calculates a single row in another way, with other bits, so there are always two.
    job.tokens = std::max(static_cast<int>(e.uses.size()), 2);
    job.x.resize(size(job.tokens, width)), job.half.resize(size(job.tokens, hidden));
    job.result.resize(size(job.tokens, width));
    for (size_t i = 0; i < e.uses.size(); i++) {
      std::copy_n(x + size(e.uses[i].token, width), width, job.x.data() + size(static_cast<int>(i), width));
    }
    if (e.uses.size() == 1) std::fill_n(job.x.data() + width, width, 0.f);
  } else if (task.stage == kIn) {
    const int rows = std::min(kRows, hidden - row);
    s.gate.resize(size(job.tokens, rows)), s.up.resize(size(job.tokens, rows));
    product(e.gate, sizes.in, job.x.data(), job.tokens, width, row, rows, s.weights, s.gate.data(), rows);
    product(e.up, sizes.in, job.x.data(), job.tokens, width, row, rows, s.weights, s.up.data(), rows);
    for (int t = 0; t < job.tokens; t++) {
      const float *gate = s.gate.data() + size(t, rows), *up = s.up.data() + size(t, rows);
      float *to = job.half.data() + size(t, hidden) + row;
      for (int i = 0; i < rows; i += 4) vst1q_f32(to + i, vmulq_f32(silu(vld1q_f32(gate + i)), vld1q_f32(up + i)));
    }
  } else {
    product(e.down, sizes.out, job.half.data(), job.tokens, hidden, row, std::min(kRows, width - row), s.weights,
            job.result.data() + row, width);
  }
}

void Cores::Inside::add(const Job &job) {
  const int width = sizes.width;
  for (size_t i = 0; i < job.expert.uses.size(); i++) {
    const Use &use = job.expert.uses[i];
    const float *from = job.result.data() + size(static_cast<int>(i), width);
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
    spare.push_back(std::move(jobs.front()));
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
    lock.unlock();
    run(task, scratch);
    lock.lock();
    Job &job = *task.job;
    if (task.stage != kGather && --job.left > 0) continue;
    if (task.stage == kOut) {
      job.done = true;
      finished.push_back(job.expert.name);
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
  in.finished.clear();
}

void Cores::give(Expert expert) {
  Inside &in = *inside_;
  {
    const std::lock_guard lock(in.mutex);
    std::unique_ptr<Job> job;
    if (in.spare.empty()) {
      job = std::make_unique<Job>();
    } else {
      job = std::move(in.spare.back()), in.spare.pop_back();
    }
    job->expert = std::move(expert), job->left = 0, job->done = false;
    in.tasks.push_back({job.get(), kGather});
    in.jobs.push_back(std::move(job));
  }
  in.news.notify_one();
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
