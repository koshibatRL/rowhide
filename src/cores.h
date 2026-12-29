// The cores of the CPU calculate some of the experts while the GPU is busy with the others. Their
// unit for matrices is about half as fast as the GPU, and neither slows the other down.
#pragma once

#include <memory>
#include <vector>

#include "gguf.h"

namespace rowhide {

struct Chip {
  int fast_cores = 4, for_each_unit = 4;  // that share a cache, and a unit for matrices
  int gpu_cores = 10;
};
Chip chip();  // this one

// Which share of the experts the CPU should calculate, so that both finish at about the same time
double best_share(const Chip &chip, int tokens);

class Cores {
 public:
  struct Use {
    int token;
    float weight;
  };
  struct Expert {
    int name;
    const char *gate, *up, *down;  // its matrices, until finished() names it
    std::vector<Use> uses;         // the tokens that need it, in rising order; at least one
  };
  struct Sizes {
    Format in, out;  // of gate and up, and of down
    int width, hidden;
  };

  explicit Cores(int threads);
  ~Cores();

  // For n tokens, calculates the sum of what some experts give them. x and sum have a row for each
  // token. A row of the sum has the same bits whatever other tokens there are, and whichever core
  // is faster: the experts are added in the order in which they come.
  void begin(const Sizes &sizes, const float *x, float *sum, int n);
  void give(Expert expert);  // returns at once
  // Until the sum is there, but not longer than so many microseconds, if that is not 0. Returns
  // whether it is there. No more experts may follow.
  bool wait(int most_us = 0);

  // The names of the experts whose matrices are no longer needed, each only once
  std::vector<int> finished();

 private:
  struct Inside;
  std::unique_ptr<Inside> inside_;
};

}  // namespace rowhide
