// What the files that make up a Model share, and nobody else needs.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "shared.h"

namespace rowhide {

constexpr int kSimd = 32;  // threads in a simdgroup
constexpr size_t kPage = 16384;  // the SSD can write into the memory itself from such places

// What the settings of a file say about its model.
struct Shape {
  int layers, width, heads, head_width, words;
  double base;  // of the rotation
  int experts = 0, used = 0, dense_layers = 0;
  int hidden, expert_hidden = 0, longest;  // the last: tokens that the model was made for
  float eps, weight_scale = 1;
  std::vector<int> heads_kv;  // of each layer; 0: a short convolution
  bool shared_expert = false;
  // How its kind calculates: the results of an attention go through a gate; queries and keys get a
  // norm; the positions turn neighboring numbers and not those half a head apart; the scores of the
  // experts go through a softmax and not through a sigmoid.
  bool gated = false, qk_norm = false, neighbors = false, softmax = false;
};
Shape shape_of(const Gguf &file);  // throws std::runtime_error for a model that we do not know

const char *suffix(Format format);  // of the kernels for matrices in a format
uint32_t groups(int64_t rows, int per_group);

// Between two steps of the plan, the CPU has to bring the experts that the GPU has just chosen.
struct Meeting {
  size_t after;  // so many steps
  Place chosen, ids;
};

// What a layer remembers of each token: keys and values, or the inputs of a convolution.
struct Kept {
  Place places[2];
  int count;
  bool inputs;   // of a convolution: only the rows of kept_row(). Else one for every token
  size_t bytes;  // of a row

  size_t row(int at) const { return static_cast<size_t>(inputs ? kept_row(at) : at) * bytes; }
};

struct Batch;

// The cache has room for the longest text from the start, and most of it lies idle until a text is that
// long. The same holds for the memory that reading many tokens at once needs. Experts can use both.
// Taking turns is not new: servers do it with the memory of their GPUs, see arXiv 2604.02715.
struct Lending {
  explicit Lending(const Weights &w) : weights(w) { weights.text_used = true; }
  struct Rows {
    size_t begin = 0;  // in the memory of the weights
    size_t bytes = 0;  // of a row
    int count = 0;
    int kept = 0;  // so many rows from the first on hold no experts
  };
  // So many rows a text of so many tokens needs. The kernels go on to the next multiple of 32.
  static int with_margin(int tokens) { return tokens + 64; }
  Store::Part part(size_t begin, size_t end) const {
    return {begin - weights.store_start, end - weights.store_start};
  }
  void begin(const std::vector<Kept> &kept, int context);
  void lend(int tokens);  // all that a text of so many tokens does not need
  // Whether it is still lent; and gets it back. The GPU must have finished.
  bool lent(int tokens) const;
  void take_back(int tokens);
  void take_room();  // for reading many tokens

  const Weights &weights;
  std::vector<Rows> rows;  // of the keys and values of each layer
  std::mutex mutex;
  bool spoils = false;
};

struct Model::Inside {
  Gpu &gpu;
  const Gguf &file;
  const Weights &weights;
  Shape shape;
  int context, library;

  Memory work;           // vectors between the stages, cut into pieces by piece()
  size_t used = 0;       // where the next one begins
  size_t work_end = 0;
  std::shared_ptr<Lending> lending;  // if the memory is that of the weights
  Memory tokens;         // the text, and one more place
  std::vector<Step> plan;  // from a token to the scores of all words
  std::vector<Step> choice;  // from there to the best next token
  std::vector<Step> draw;    // and after that to a random one, if wanted
  Sampling sampling;
  std::vector<Meeting> meetings;  // one for each layer with experts, if not all are in memory
  std::vector<std::pair<size_t, size_t>> with_place;  // steps of the plan that need the position,
                                                      // and where in their numbers
  Place scores, turns;
  std::vector<Kept> kept;  // for each layer
  std::vector<Place> ids;  // of the chosen experts, for the layers after the dense ones
  std::vector<Place> tables;  // where all experts are, for the same layers
  std::unique_ptr<Batch> batch;  // once the model has to read many tokens
  int length = 0;
  int inputs_from = 0;  // all rows of kept_row() are there for the tokens from here on
  bool scored = false;  // whether the scores belong to the last token
  bool doubtful = false;  // since the last finish(), something may have become no number
  uint64_t last = 0;
  std::set<std::string> asked;

  Inside(const Weights &w, int c, int l);
  ~Inside();

  // A tensor that the plan uses, or null. Those that nobody asked for make make_plan() fail.
  const Tensor *find(const std::string &name) {
    const Tensor *found = file.find(name);
    if (found) asked.insert(name);
    return found;
  }
  // The sizes have to be those that the settings of the file promise, because the kernels rely on
  // them.
  const Tensor &tensor(const std::string &name, int width, int rows, int count = 1) {
    const Tensor *found = find(name);
    if (found == nullptr) throw std::runtime_error(file.path() + ": no tensor " + name);
    const auto &sizes = found->shape;
    if (sizes[0] != width || sizes[1] != rows || sizes[2] != count || sizes[3] != 1) {
      throw std::runtime_error(file.path() + ": " + name + " has an unusual size");
    }
    return *found;
  }
  Place at(const std::string &name, int width, int rows = 1) {
    const Tensor &found = tensor(name, width, rows);
    if (found.format != Format::kF32) throw std::runtime_error(name + ": not in 32 bits");
    return weights.at(found);
  }

  Place piece(size_t bytes, size_t starts_at = 256) {
    used = (used + starts_at - 1) / starts_at * starts_at;
    const Place place{work.id, used};
    used += (bytes + 255) / 256 * 256;
    if (used > work_end) throw std::runtime_error("the work memory is too small");
    return place;
  }
  Place vector(int64_t numbers) { return piece(static_cast<size_t>(numbers) * sizeof(float)); }
  // Room for a vector that is ready for a norm.
  Place ready_vector() { return vector(2 * shape.width + shape.width / 4); }
  Place scaled(const Place &ready) const {
    return {ready.memory, ready.offset + static_cast<size_t>(shape.width) * sizeof(float)};
  }

  Step make(const std::string &name, std::vector<Constant> constants,
            std::initializer_list<Place> places) {
    Step step;
    step.kernel = gpu.kernel(name, constants, library);
    for (const Place &place : places) step.places[step.n_places++] = place;
    return step;
  }

  void push(Step step, bool waits) {
    step.waits = waits;
    plan.push_back(step);
  }

  // Parts of the plan, see model.cpp
  Step product(const Tensor &w, Place x, bool norm, const Place *r, const Place *g, Place to);
  void attention(const std::string &layer, int heads_kv, Place x, Place r, Place g, Place to);
  void convolution(const std::string &layer, Place x, Place r, Place g, Place to);
  void put_places(const std::array<const Tensor *, 3> &matrices, int count, uint32_t *to);
  void feed_forward(const std::string &layer, bool dense, Place x, Place r, Place g, Place to);
  void make_turns();
  void make_plan();
  void update_table(size_t which);
  size_t scouted = 0;  // the GPU has guessed the experts of the layers before this one, for this token
  uint64_t ran_ahead = 0, taken_back = 0;
  bool bring(size_t which, std::vector<Step> &again);
  void send(bool choose);
  void need(int count);  // the text will have so many tokens
};

}  // namespace rowhide
