// A model in the memory, and the steps of the GPU that let it read or write one token.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gguf.h"
#include "gpu.h"
#include "reader.h"
#include "store.h"

namespace rowhide {

// The tensors of a file in memory. Of the experts, there may be room for only a part.
class Weights {
 public:
  // share: of the experts of each layer that fit into the memory. If it is 1, all are there from
  // the start, and the SSD is not needed later. Throws std::runtime_error.
  Weights(Gpu &gpu, const Gguf &file, double share = 1);
  ~Weights();

  Place at(const Tensor &tensor) const;

  Gpu &gpu;
  const Gguf &file;
  Memory memory;
  std::unique_ptr<Reader> reader;
  std::unique_ptr<Store> store;  // null if all experts are there; else at() does not know them
  size_t store_start = 0;        // in the memory

 private:
  std::map<std::string, size_t> places_;
};

class Model {
 public:
  // Throws std::runtime_error for a model that it does not know. Several can share their weights.
  // With another model of the same context, it uses the memory of that one, too. Then only one of
  // them can have a text, and forget() has to come before each change.
  Model(const Weights &weights, int context, int library = 0, const Model *other = nullptr);
  ~Model();

  int words() const;    // tokens in the vocabulary
  int context() const;  // tokens that fit into the cache
  int length() const;   // tokens in the cache

  void forget();  // begins a new text

  // If one of the following throws std::runtime_error, nothing but forget() makes sense after it.

  // Lets the model read a token. The scores of all words for the next one are there after wait().
  void read(int token);
  // The same for many, and much faster. For tests, it also keeps what trace() says of each token.
  void read(std::span<const int> tokens, std::vector<std::vector<char>> *traces = nullptr);
  // The same, with the most likely token after all that it has read or written so far.
  // Both return at once if all experts are in memory. If not, they need the CPU to bring them.
  void write();

  // Until the GPU has finished all that was asked for, except for the last few tokens.
  void wait(int except = 0);
  void finish();  // the same for all, and makes sure that nothing has failed
  const float *scores() const;  // after the last token
  int written(int at) const;   // the token at a position of the text; wait() first

  // What the last token did if it came alone, for tests. For every layer: the experts that it chose as ints, without
  // the shared one, and what it left behind. This is its key and value in the cache (halves), or
  // the numbers that a convolution needs for the next two (floats).
  std::vector<char> trace() const;

  double gpu_seconds() const;  // for the last token; only if all experts are in memory

  struct Inside;  // see inside.h

 private:
  std::unique_ptr<Inside> inside_;
};

}  // namespace rowhide
