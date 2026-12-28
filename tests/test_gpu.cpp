// Does Gpu keep the order of the steps, and notice what Metal does not say by itself?
//
// What it does when the GPU fails is not tested: on an M2 Pro, the GPU ignores wrong addresses, and
// a kernel that never ends would stop the display as well.
#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu.h"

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

}  // namespace

int main() {
  test_order_and_limits();
  std::printf("gpu: ok\n");
}
