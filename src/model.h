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
  // context: that of the first Model that will use the weights. If not all experts are in memory, that
  // model gets its own memory from here, and what it does not need yet holds experts meanwhile. A later
  // one gets memory of its own, even if the first is gone, or shares that of another model.
  // copy: on a second SSD, which then brings a part of everything.
  Weights(Gpu &gpu, const Gguf &file, double share = 1, int context = 0, const Copy *copy = nullptr);
  ~Weights();

  Place at(const Tensor &tensor) const;
  // Experts are named by numbers, in units. Those from second() on count from the second place.
  Place start() const { return {memory.id, 0}; }
  Place second_start() const { return {memory.id, memory.second == SIZE_MAX ? 0 : memory.second}; }
  uint32_t second() const { return second_; }

  Gpu &gpu;
  const Gguf &file;
  Memory memory;
  std::unique_ptr<Reader> reader;
  std::unique_ptr<Store> store;  // null if all experts are there; else at() does not know them
  size_t store_start = 0;        // in the memory
  size_t zeros = 0;              // in the memory: a matrix for experts that are not there
  size_t text_start = 0;         // in the memory: that of the first model
  int text_context = 0;          // of that model; 0 if it has to get its memory elsewhere
  Store::Part text_room;         // for reading many tokens; in the store
  mutable bool text_used = false;  // by a model, now or earlier
  double cpu = -1;  // share of the experts that the CPU calculates when a model reads many tokens
                    // at once; below 0, the number of tokens decides

 private:
  std::map<std::string, size_t> places_;
  uint32_t second_ = 0;
};

// How to choose the next token.
struct Sampling {
  double temperature = 0;  // 0: always the most likely one. 1: by the probabilities of the model
  double min_p = 0;        // only tokens that are at least this share as likely as the best one
  uint64_t seed = 0;       // the same seed and text give the same tokens
};
void check(const Sampling &sampling);  // throws std::runtime_error for numbers that make no sense

// Bytes that a model needs for its text, besides the weights
size_t memory_for_text(const Gguf &file, int context);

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
  // Drops all but the first tokens of the text. The next step has to read one. A model with
  // convolutions can go back to 30 tokens before the last one that it ever had in this text, and to
  // each multiple of BLOCK; false: it was another place, and nothing has changed.
  bool back_to(int length);

  // A place to go back to from anywhere, as long as the text before it stays the same.
  struct Mark {
    int length;
    std::vector<char> inputs;  // of the convolutions, for the last two tokens
  };
  Mark mark() const;  // after the last token; wait() first
  void back_to(const Mark &mark);

  // For those who keep a text somewhere else, see shelf.h: what the model remembers of a block, which
  // is there once the text goes further, and stays until the text goes back; wait() first.
  std::vector<std::span<char>> memory(int block) const;
  // Goes on with a text of whole blocks, whose memory is filled again already.
  void go_on_after(std::span<const int> tokens);

  // If one of the following throws std::runtime_error, nothing but forget() makes sense after it.

  // Lets the model read a token. The scores of all words for the next one are there after wait().
  void read(int token);
  // The same for many, and much faster. For tests, it also keeps what trace() says of each token.
  void read(std::span<const int> tokens, std::vector<std::vector<char>> *traces = nullptr);
  // The same, with a token that it chooses after all that it has read or written so far.
  // Both return at once if all experts are in memory. If not, they need the CPU to bring them.
  void write();
  void choose_by(const Sampling &sampling);  // see check()

  // Until the GPU has finished all that was asked for, except for the last few tokens.
  void wait(int except = 0);
  void finish();  // the same for all, and makes sure that nothing has failed
  const float *scores() const;  // after the last token
  int written(int at) const;   // the token at a position of the text, also one that it has read

  // What the last token did if it came alone, for tests. For every layer: the experts that it chose
  // as ints, without the shared one, and what it left behind. This is its key and value in the cache
  // (halves), or the numbers that a convolution needs for the next two (floats).
  std::vector<char> trace() const;

  double gpu_seconds() const;  // for the last token; only if all experts are in memory
  Store::Counts experts() const;  // since the start; zeros if all are in memory
  uint64_t bytes_of_copy() const;  // that a second SSD has brought since the start
  uint64_t ran_ahead() const;  // for so many layers, while it waited for the experts of an earlier one
  // So many of these steps, as the experts came before they had finished; see Gpu::take_back()
  uint64_t taken_back() const;

  struct Inside;  // see inside.h

 private:
  std::unique_ptr<Inside> inside_;
};

}  // namespace rowhide
