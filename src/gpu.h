// The GPU: memory that it shares with the CPU, kernels, and lists of steps to run.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace rowhide {

class Gpu;

std::string source_of_kernels();

// Memory for both processors, filled with zeros. A kernel can reach only so much from the start of a
// place (on a Mac with 16 GB: 9.5 GB). If there is more, places from `second` on go on to the end.
struct Memory {
  char *data = nullptr;
  size_t bytes = 0;
  int id = -1;
  size_t second = SIZE_MAX;
};

struct Place {
  int memory = -1;
  size_t offset = 0;
};

// The driver of the GPU takes memory for itself. On an M2 Pro it took 0.2 GB more when attend_128 ran with
// more than about half of most_threads in a threadgroup. Why, we do not know, and add_many, which runs
// with all of them, made no difference. docs/log.md has the measurements.
struct Kernel {
  int id = -1;
  int most_threads = 0;  // in a threadgroup
};

struct Constant {
  int number;
  std::variant<bool, int16_t, int32_t> value;
};

// A kernel together with everything it needs. Buffer 0 holds the numbers, then follow the places.
struct Step {
  static constexpr size_t kMostNumbers = 48, kMostPlaces = 9;

  Kernel kernel;
  bool waits = true;  // for all steps before this one
  uint32_t groups_x = 1, groups_y = 1, threads = 32;
  uint32_t group_memory = 0;  // bytes for each threadgroup
  uint32_t numbers_bytes = 0, n_places = 0;
  char numbers[kMostNumbers] = {};
  Place places[kMostPlaces];

  template <typename T>
  void set_numbers(const T &value) {
    static_assert(sizeof(T) <= kMostNumbers);
    numbers_bytes = sizeof(T);
    std::memcpy(numbers, &value, sizeof(T));
  }
};

class Gpu {
 public:
  Gpu();  // compiles the kernels; throws std::runtime_error
  ~Gpu();
  Gpu(const Gpu &) = delete;
  Gpu &operator=(const Gpu &) = delete;

  // With `longest`, it may be more than a kernel can reach from one start. No kernel must need more
  // bytes than that from a place before `written`, and none may write to one. From there on, all
  // places are in the second buffer: what a kernel writes through one buffer may still look old to the
  // next one through the other, even behind a barrier.
  Memory allocate(size_t bytes, size_t longest = 0, size_t written = SIZE_MAX);
  size_t most_memory() const;  // bytes that the GPU can use in all

  // A set of kernels from other source code than that of the program, for comparisons. Returns a
  // number for kernel(); 0 are the kernels of the program.
  int add_library(const std::string &source);
  Kernel kernel(const std::string &name, const std::vector<Constant> &constants, int library = 0);

  // Lets the GPU run the steps after all that it got before. Returns a number for wait.
  uint64_t submit(std::span<const Step> steps) { return submit(steps, false); }

  // The same for steps that may turn out to be of no use. After take_back(), the GPU leaves out those
  // that it has not begun, always the last ones, and goes on with what it gets next. But a step with a
  // single threadgroup always runs: nothing is won without it, and for each kernel with steps to be left
  // out the driver keeps memory as for many threadgroups. So such a step may only write what later steps
  // write again. Returns how many of the others it had not finished.
  uint64_t try_out(std::span<const Step> steps) { return submit(steps, true); }
  size_t take_back();

  // Until the GPU has finished. The CPU core stays awake, because the GPU is faster meanwhile.
  // Throws std::runtime_error if the GPU has failed, but may notice it only at the next call.
  void wait(uint64_t number);

  bool done(uint64_t number) const;  // whether wait() would return at once

  // For a loop that waits for something else, such as the SSD, before it can submit more. A GPU
  // without work slows down within a fraction of a millisecond, and then needs twice as long for
  // the next steps. This gives it a little work that changes nothing, unless it still has some.
  // Also reported, with the same remedy, in arXiv 2612.03838.
  void keep_awake();

  // Until the GPU has finished everything. Throws std::runtime_error if any of it has failed.
  void finish();

  double seconds(uint64_t number) const;  // that the GPU took; only of the last few

 private:
  uint64_t submit(std::span<const Step> steps, bool loose);

  struct Inside;
  std::unique_ptr<Inside> inside_;
};

}  // namespace rowhide
