// A model in the memory, and the steps of the GPU that let it read or write one token.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gguf.h"
#include "gpu.h"

namespace engine {

// All tensors of a file, in the memory as they are in the file.
struct Weights {
  Weights(Gpu &gpu, const Gguf &file);  // loads them; throws std::runtime_error

  Gpu &gpu;
  const Gguf &file;
  uint64_t start;  // where in the file the memory begins
  Memory memory;
};

class Model {
 public:
  // Throws std::runtime_error for a model that it does not know. Several can share their weights.
  Model(const Weights &weights, int context, int library = 0);
  ~Model();

  int words() const;    // tokens in the vocabulary
  int context() const;  // tokens that fit into the cache
  int length() const;   // tokens in the cache
  int layers() const;

  void forget();  // begins a new text

  // Lets the model read a token. The scores of all words for the next one are there after wait().
  void read(int token);
  // The same, with the most likely token after all that it has read or written so far.
  void write();

  // Until the GPU has finished all that was asked for, except for the last few tokens.
  void wait(int except = 0);
  const float *scores() const;  // after the last token
  int written(int at) const;   // the token at a position of the text; wait() first

  // The experts that the last token used in a layer, without the shared one; none if it is dense.
  std::span<const int> experts(int layer) const;

  double gpu_seconds() const;  // for the last token

 private:
  struct Inside;
  std::unique_ptr<Inside> inside_;
};

}  // namespace engine
