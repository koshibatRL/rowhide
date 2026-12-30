// Lets a model read many tokens at once. The GPU then calculates more than it reads, while with
// single tokens it is the other way round. All tokens go through a layer together, so that the
// weights of the layer are needed only once. If some experts are on the SSD, they come by in the
// order of their numbers, while the GPU is busy with those before.
#pragma once

#include <array>
#include <deque>
#include <span>
#include <vector>

#include "cores.h"
#include "inside.h"

namespace rowhide {

struct Batch {
  static constexpr int kMost = 4096;  // tokens at once
  static constexpr int kChunk = 512;  // of them, in the stages that need much memory for each

  static bool can(const Shape &shape);  // whether there are kernels for such a model
  explicit Batch(Model::Inside &model);
  static size_t bytes_needed(const Shape &shape, int context);
  static size_t longest_piece(const Shape &shape, int context);

  // The model reads the tokens, up to kMost of them. The scores are those after the last one.
  // For traces, see Model::read.
  void read(std::span<const int> tokens, std::vector<std::vector<char>> *traces);

 private:
  static std::vector<size_t> pieces(const Shape &shape, int context);
  // Of the experts of a layer, or of its only matrices
  struct Matrices {
    Format in, out;      // of gate and up, and of down
    int hidden;
    const uint32_t *places;  // three for each expert, in units
  };
  using Use = Cores::Use;  // an expert has a result for a token

  static int16_t together(int shared_by, int head_width);
  Step make(const std::string &name, std::vector<Constant> constants,
            std::initializer_list<Place> places);
  void push(Step step, bool waits);
  void product(const Tensor &w, Place x, Place to, bool waits);
  void norm(Place r, int tokens, Place g, Place to);
  void add(Place r, Place x);
  void attention(int layer, Place g);
  void convolution(int layer, Place g);
  void route(int layer);
  void count_uses();
  void feed(int layer);
  void feed_from_ssd(int layer, Matrices m);
  void experts(size_t from, size_t to, const Matrices &m);
  void all_layers();
  uint64_t submit();
  void wait(uint64_t number);
  size_t share_of_cpu() const;
  bool on_cpu(size_t e) const;
  void give(size_t e, const uint32_t *places);  // to the CPU
  void add_those_of_cpu();
  void let_go();  // of the experts that the GPU has finished with
  void note(int layer);
  void note_inputs();
  Place of_chunk(const Place &place) const {
    return {place.memory, place.offset + static_cast<size_t>(first * in.shape.width) * sizeof(float)};
  }

  Model::Inside &in;
  Memory room;
  std::vector<size_t> ends;  // of its pieces, in rising order
  std::vector<Step> steps;
  int first = 0, n = 0;  // the tokens that the stages work on now

  // Experts from the SSD that the GPU needs until it has finished some steps
  struct Flight {
    uint64_t number;
    int layer;
    std::vector<int> experts;
  };
  std::deque<Flight> flights;
  std::unique_ptr<Cores> cores;
  size_t for_cpu = 0;  // experts of a layer that they calculate
  int now_on_cpu = 0;  // the layer
  std::vector<uint32_t> locations;  // of the experts of a layer, three for each

  // For every token: the sum so far, the input of the next products, and results of products
  Place r, x, q, k, v, gates, out, delta;
  Place scores, chosen, ids;             // of the router
  Place half, results;                   // of the experts
  Place aside;                           // the sum of the experts that the CPU calculates
  Place all;                             // tiles for a matrix that all tokens need
  Place tiles, who, begins, items;       // for the experts, written by the CPU
  size_t next_tile = 0, next_who = 0, next_begin = 0, next_item = 0;
  size_t most_begins = 0;                // that there is memory for
  std::vector<std::vector<Use>> uses;    // of each expert of the layer
  std::vector<std::vector<int>> named;   // the same, only the tokens
  std::vector<std::vector<char>> *notes = nullptr;  // of the tokens now, for tests
  std::vector<float> inputs;             // of a convolution, only for the notes
  std::vector<std::vector<Item>> found;  // for each token, the results of a group of experts
};

}  // namespace rowhide
