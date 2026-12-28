// Lets a model answer: for the command line and for the server.
#pragma once

#include <functional>
#include <span>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

namespace rowhide {

constexpr int kAhead = 2;  // tokens that the GPU gets before it has finished the last one

struct Answer {
  int kept = 0;     // tokens that the model still had in its cache
  int read = 0;
  int written = 0;  // without the one that ends the answer
  bool ended = false;  // by itself, not at the limit
  double read_ms = 0, write_ms = 0;  // for all tokens
};

// Answers one conversation after the other. If one begins like the last, as it does when it goes on,
// the model reads only what is new.
class Talk {
 public:
  Talk(Model &model, const Tokenizer &tokenizer) : model_(model), tokenizer_(tokenizer) {}

  // Goes on after the tokens, and writes at most count. Each token that it writes goes to say() as
  // soon as it is there, perhaps with only a part of a character; if that returns false, it stops.
  Answer answer(std::span<const int> tokens, int count,
                const std::function<bool(const std::string &)> &say);

 private:
  int go_back(std::span<const int> tokens);

  Model &model_;
  const Tokenizer &tokenizer_;
  std::vector<Model::Mark> marks_;  // where answers began, for models that cannot go back far
};

}  // namespace rowhide
