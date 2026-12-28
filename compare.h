// Which of several versions of the kernels writes faster? They take turns in one program, with the
// same weights in the same place of the memory, so that a difference of 1% shows within a minute.
#pragma once

#include <string>
#include <vector>

#include "model.h"

namespace engine {

struct Contender {
  std::string name;
  std::string source;  // of the kernels; empty: those of the program
};

// Every round lets all contenders go on with the same text, in random order, and the first of them
// twice: the difference between these two is the error of the measurement. Rounds that something
// spoiled do not count. Prints one JSON object: for each contender the time per token, the ratio
// to the first one with its 95% interval, and whether it wrote the same tokens. Returns false if
// too few rounds were good.
bool compare(const Weights &weights, const std::vector<Contender> &contenders,
             const std::vector<int> &text, int rounds);

}  // namespace engine
