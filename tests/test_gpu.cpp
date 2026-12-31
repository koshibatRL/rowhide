// Does Gpu keep the order of the steps, and notice what Metal does not say by itself? And does it
// matter to attention what the cache holds after the text?
//
// What it does when the GPU fails is not tested: on an M2 Pro, the GPU ignores wrong addresses, and
// a kernel that never ends would stop the display as well.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu.h"
#include "shared.h"

using rowhide::Gpu;
using rowhide::Kernel;
using rowhide::Memory;
using rowhide::Step;

namespace {

constexpr const char *kSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void add_one(device uint *to [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  to[i] += 1;
}
kernel void count_groups(constant int &step [[buffer(0)]], device atomic_uint *to [[buffer(1)]],
                         uint i [[thread_index_in_threadgroup]]) {
  if (i == 0) atomic_fetch_add_explicit(&to[step], 1, memory_order_relaxed);
}
// Shows whether the step before it has run. Takes a while.
kernel void count_on(constant int &step [[buffer(0)]], device uint *to [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
  uint x = i + to[0];
  for (int k = 0; k < 20000; k++) x = x*1664525u + 1013904223u;
  if (i == 0) to[step] = to[step - 1] + (x == 1 ? 2 : 1);
}
)";

template <typename Work>
std::string refusal(const Work &work) {
  try {
    work();
  } catch (const std::runtime_error &error) {
    return error.what();
  }
  return "";
}

bool contains(const std::string &text, const char *part) {
  return text.find(part) != std::string::npos;
}

Step step_of(const Kernel &kernel, const Memory &memory, uint32_t threads) {
  Step step;
  step.kernel = kernel;
  step.places[step.n_places++] = {memory.id, 0};
  step.set_numbers(0);
  step.groups_x = 1;
  step.threads = threads;
  return step;
}

void test_order_and_limits() {
  Gpu gpu;
  const Kernel add = gpu.kernel("add_one", {}, gpu.add_library(kSource));
  const Memory memory = gpu.allocate(4096);
  std::memset(memory.data, 0, memory.bytes);
  constexpr uint32_t kThreads = 32, kTimes = 300;  // more than it remembers
  uint64_t last = 0;
  for (uint32_t i = 0; i < kTimes; i++) {
    const uint64_t number = gpu.submit(std::vector{step_of(add, memory, kThreads)});
    assert(number == last + 1);
    last = number;
  }
  gpu.wait(last);
  for (uint32_t i = 0; i < kThreads; i++) {
    uint32_t value;
    std::memcpy(&value, memory.data + i * sizeof(value), sizeof(value));
    assert(value == kTimes);
  }
  gpu.wait(1);  // long gone
  gpu.finish();
  assert(contains(refusal([&] { gpu.wait(last + 1); }), "never got"));
  assert(contains(refusal([&] { gpu.wait(0); }), "never got"));

  const auto most = static_cast<uint32_t>(add.most_threads);
  gpu.wait(gpu.submit(std::vector{step_of(add, memory, most)}));
  assert(contains(refusal([&] { gpu.submit(std::vector{step_of(add, memory, most + 1)}); }),
                  "too many threads"));
  assert(!refusal([&] { gpu.allocate(gpu.most_memory() + (1 << 20)); }).empty());
}

// Steps that the GPU gets on trial: either all of them run, or the first few, if they are taken back in
// time. What comes later runs in any case.
void test_trials() {
  Gpu gpu;
  const Kernel count = gpu.kernel("count_on", {}, gpu.add_library(kSource));
  constexpr int kParts = 10, kSteps = 4, kAll = kParts * kSteps, kLater = kAll + 10;
  const Memory memory = gpu.allocate((kLater + 101) * sizeof(uint32_t));
  auto *const now = reinterpret_cast<uint32_t *>(memory.data);
  const auto some = [&](int from, int steps) {
    std::vector<Step> all;
    for (int i = from; i < from + steps; i++) {
      all.push_back(step_of(count, memory, 32));
      all.back().set_numbers(i), all.back().waits = true;
      all.back().groups_x = 2;  // the second one changes nothing
    }
    return all;
  };
  assert(gpu.take_back() == 0);  // nothing
  int fewer = 0;
  for (int round = 0; round < 60; round++) {
    std::memset(memory.data, 0, memory.bytes);
    now[0] = 1;
    uint64_t last = 0;
    for (int part = 0; part < kParts; part++) last = gpu.try_out(some(1 + part * kSteps, kSteps));
    const bool back = round % 3 != 0;
    if (round % 3 == 1) gpu.wait(last - 5);  // some have run
    if (back) gpu.take_back();
    if (round % 2 == 0) gpu.take_back();
    const uint64_t later = gpu.submit(some(kLater, 1));
    if (back) gpu.take_back();  // not this one
    gpu.wait(later);
    assert(now[kLater] == 1);
    int ran = 0;
    while (ran < kAll && now[ran + 1] == static_cast<uint32_t>(ran) + 2) ran++;
    for (int i = ran + 1; i <= kAll; i++) assert(now[i] == 0);
    if (!back && round % 2 != 0) assert(ran == kAll);
    if (round % 3 == 1) assert(ran >= kAll - 5 * kSteps);
    fewer += ran < kAll;
  }
  assert(fewer >= 10);  // 50 rounds take something back, but on a busy Mac that is often too late
  // So many at once that they cannot be taken back
  now[0] = 1;
  const uint64_t last = gpu.try_out(some(1, 100));
  gpu.take_back(), gpu.wait(last);
  assert(now[100] == 101);
}

// Many command buffers on trial, all of them there before the GPU begins the first. Each step has another
// number of threadgroups, and keeps it.
void test_sizes_of_trials() {
  Gpu gpu;
  const int source = gpu.add_library(kSource);
  const Kernel slow = gpu.kernel("count_on", {}, source), count = gpu.kernel("count_groups", {}, source);
  constexpr int kParts = 60, kSteps = 3, kAll = kParts * kSteps;
  const Memory memory = gpu.allocate((kAll + 100) * sizeof(uint32_t));
  std::memset(memory.data, 0, memory.bytes);
  std::vector<Step> first;
  for (int i = 0; i < 90; i++) {
    first.push_back(step_of(slow, memory, 32));
    first.back().set_numbers(kAll + 1 + i), first.back().waits = true;
  }
  const uint64_t before = gpu.submit(first);
  uint64_t last = 0;
  for (int part = 0; part < kParts; part++) {
    std::vector<Step> some;
    for (int i = part * kSteps; i < (part + 1) * kSteps; i++) {
      some.push_back(step_of(count, memory, 32));
      some.back().set_numbers(i), some.back().groups_x = static_cast<uint32_t>(i) + 1;
    }
    last = gpu.try_out(some);
  }
  const bool in_time = !gpu.done(before);
  gpu.wait(last);
  auto *const counted = reinterpret_cast<uint32_t *>(memory.data);
  for (uint32_t i = 0; i < kAll; i++) assert(counted[i] == i + 1);
  assert(in_time);
  assert(gpu.take_back() == 0);  // all have finished
  // Only a step with a single threadgroup runs even if it is taken back.
  Step step = step_of(count, memory, 32);
  for (const uint32_t groups : {2u, 1u}) {
    gpu.submit(first);
    step.groups_x = groups;
    const uint64_t trial = gpu.try_out(std::vector(3, step));
    assert(gpu.take_back() == (groups == 1 ? 0 : 3) && gpu.take_back() == 0);
    gpu.wait(trial);
    assert(counted[0] == (groups == 1 ? 4 : 1));
  }
  // The same if they are mixed, in any direction and in two trials: none gets the number of another one.
  constexpr uint32_t kGroups[][2] = {{3, 1}, {1, 1}, {1, 5}, {1, 1}, {2, 4}};
  std::vector<Step> mixed;
  for (const auto &[x, y] : kGroups) {
    mixed.push_back(step_of(count, memory, 32));
    mixed.back().set_numbers(static_cast<int>(mixed.size())), mixed.back().groups_x = x, mixed.back().groups_y = y;
  }
  for (const bool back : {false, true}) {
    std::memset(memory.data, 0, 6 * sizeof(uint32_t));
    gpu.submit(first), gpu.try_out(mixed);
    const uint64_t trial = gpu.try_out(mixed);
    if (back) assert(gpu.take_back() == 6);
    gpu.wait(trial);
    for (size_t i = 0; i < mixed.size(); i++) {
      const uint32_t groups = kGroups[i][0] * kGroups[i][1];
      assert(counted[i + 1] == (back && groups > 1 ? 0 : 2 * groups));
    }
  }
}

// More memory than one buffer can have. What the GPU writes to must be in one of the two only, or a
// kernel may find the old numbers there.
void test_two_buffers() {
  setenv("ROWHIDE_BUFFER", "0.7", 1);
  constexpr size_t kPage = 16384, kAll = 100 * kPage, kLongest = 4 * kPage;
  Gpu gpu;
  assert(gpu.allocate(kAll).second == SIZE_MAX);  // the caller knows of no limit
  assert(gpu.allocate(kAll, kLongest).second == 66 * kPage);
  assert(gpu.allocate(kAll, kLongest, 80 * kPage).second == 66 * kPage);
  assert(gpu.allocate(kAll, kLongest, 20 * kPage).second == SIZE_MAX);  // would be too long
  const size_t written = 40 * kPage + 256;
  const Memory memory = gpu.allocate(kAll, kLongest, written);
  assert(memory.second == 40 * kPage && memory.bytes == kAll);
  unsetenv("ROWHIDE_BUFFER");
  std::memset(memory.data, 0, memory.bytes);
  const Kernel add = gpu.kernel("add_one", {}, gpu.add_library(kSource));
  std::vector<Step> steps;
  for (const size_t place : {size_t{0}, 39 * kPage, written, 69 * kPage, 99 * kPage}) {
    steps.push_back(step_of(add, memory, 32)), steps.back().places[0].offset = place;
  }
  gpu.wait(gpu.submit(steps));
  for (size_t i = 0; i < kAll / 4; i++) {
    uint32_t value;
    std::memcpy(&value, memory.data + 4 * i, sizeof(value));
    bool one = false;
    for (const Step &step : steps) one = one || (4 * i >= step.places[0].offset && 4 * i < step.places[0].offset + 128);
    assert(value == one);
  }
}

// While the GPU runs ahead without some experts, a token may leave anything in its row of the cache,
// and then the same token comes once more. The rows after it have no meaning, either.
void test_old_rows(int width) {
  constexpr int kHeads = 4, kSharedBy = 2, kRows = 100;
  const auto numbers = static_cast<size_t>(width);
  const size_t row = kHeads / kSharedBy * numbers;
  constexpr int16_t kNsg = 14;  // as in the model: 42 rows at a time
  Gpu gpu;
  // queries, keys, values, results and turns are floats, the cache are halves
  enum { Q, K, V, TO, TURNS, KEYS, VALUES, COUNT };
  Memory parts[COUNT];
  for (Memory &each : parts) each = gpu.allocate(kRows * row * sizeof(float));
  std::mt19937_64 random(3);
  std::normal_distribution<float> normal;
  for (const int part : {Q, K, V, TURNS}) {
    auto *to = reinterpret_cast<float *>(parts[part].data);
    for (size_t i = 0; i < kRows * row; i++) to[i] = normal(random);
  }
  Step step;
  step.kernel = gpu.kernel("attend_" + std::to_string(width),
                           {{AS_NSG, kNsg}, {AS_GATE, false}, {AS_QK, false}, {AS_NEIGHBORS, false}});
  for (const int part : {Q, K, V, KEYS, VALUES, Q, Q, TO, TURNS}) {
    step.places[step.n_places++] = {parts[part].id, 0};
  }
  step.groups_x = kHeads / 2;
  step.threads = kNsg * 32;
  step.group_memory = static_cast<uint32_t>((4 * width + kNsg * 2 * (2 + width))) * sizeof(float);
  for (const int at : {0, 1, 2, 3, 4, 5, 6, 7, 31, 40, 41, 42, 43, 64, 82, 83, 84, 85}) {
    std::vector<char> first;
    for (const float old : {0.0f, std::numeric_limits<float>::infinity(), std::nanf("")}) {
      std::mt19937_64 same(static_cast<uint64_t>(at));
      for (const int part : {KEYS, VALUES}) {
        auto *to = reinterpret_cast<_Float16 *>(parts[part].data);
        for (size_t i = 0; i < kRows * row; i++) {
          to[i] = static_cast<_Float16>(i < static_cast<size_t>(at) * row ? normal(same) : old);
        }
      }
      step.set_numbers(Attend{kHeads, kSharedBy, at, static_cast<int>(row),
                              1 / std::sqrt(static_cast<float>(width)), 1e-6f});
      gpu.wait(gpu.submit(std::vector{step}));
      const size_t bytes = kHeads * numbers * sizeof(float);
      const std::vector<char> now(parts[TO].data, parts[TO].data + bytes);
      if (first.empty()) first = now;
      assert(now == first);
      for (size_t i = 0; i < kHeads * numbers; i++) {
        assert(std::isfinite(reinterpret_cast<const float *>(parts[TO].data)[i]));
      }
    }
  }
}

}  // namespace

int main() {
  test_order_and_limits();
  test_trials();
  test_sizes_of_trials();
  test_two_buffers();
  test_old_rows(64), test_old_rows(128);
  std::printf("gpu: ok\n");
}
