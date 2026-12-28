#include "model.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string_view>

#include "reader.h"
#include "shared.h"

namespace engine {
namespace {

constexpr int kSimd = 32;  // threads in a simdgroup
constexpr size_t kPage = 16384;

// What the settings of a file say about its model.
struct Shape {
  int layers, width, heads, head_width, words;
  int experts = 0, used = 0, dense_layers = 0;
  float eps, base, weight_scale = 1;
  std::vector<int> heads_kv;  // of each layer; 0: a short convolution
  bool shared_expert = false;
};

Shape shape_of(const Gguf &file) {
  const std::string name(file.text("general.architecture"));
  if (name != "lfm2moe" && name != "minicpm5_moe") {
    throw std::runtime_error("we do not know models of the kind " + name);
  }
  const auto key = [&](const char *what) { return name + "." + what; };
  const auto number = [&](const char *what) { return static_cast<int>(file.integer(key(what))); };
  Shape s;
  s.layers = number("block_count");
  s.width = number("embedding_length");
  s.heads = number("attention.head_count");
  s.head_width = file.has(key("attention.key_length")) ? number("attention.key_length")
                                                       : s.width / s.heads;
  s.words = static_cast<int>(file.tensor("token_embd.weight").shape[1]);
  s.eps = static_cast<float>(file.real(key("attention.layer_norm_rms_epsilon")));
  s.base = static_cast<float>(file.real(key("rope.freq_base")));
  s.experts = number("expert_count");
  s.used = number("expert_used_count");
  s.dense_layers = number("leading_dense_block_count");
  if (number("expert_gating_func") != 2) throw std::runtime_error("the router is no sigmoid");
  if (file.has(key("expert_weights_scale"))) {
    s.weight_scale = static_cast<float>(file.real(key("expert_weights_scale")));
  }
  s.shared_expert = file.has(key("expert_shared_count")) && number("expert_shared_count") > 0;
  for (const int64_t each : file.integers(key("attention.head_count_kv"))) {
    s.heads_kv.push_back(static_cast<int>(each));
  }
  if (s.heads_kv.size() == 1) s.heads_kv.resize(static_cast<size_t>(s.layers), s.heads_kv[0]);
  if (static_cast<int>(s.heads_kv.size()) != s.layers || s.experts > MOST_EXPERTS ||
      s.used + s.shared_expert > MOST_CHOSEN) {
    throw std::runtime_error("the model has an unusual shape");
  }
  return s;
}

const char *suffix(Format format) {
  switch (format) {
    case Format::kQ4K: return "_q4k";
    case Format::kQ6K: return "_q6k";
    case Format::kF32: return "_f32";
    default: throw std::runtime_error("there is no kernel for the format of a matrix");
  }
}

uint32_t groups(int64_t rows, int per_group) {
  return static_cast<uint32_t>((rows + per_group - 1) / per_group);
}

}  // namespace

struct Model::Inside {
  Gpu &gpu;
  const Gguf &file;
  const Weights &weights;
  Shape shape;
  int context, library;

  Memory work;           // vectors between the stages, cut into pieces by piece()
  size_t used = 0;       // bytes of work
  Memory tokens;         // the text, and one more place
  std::vector<Step> plan;  // from a token to the scores of all words
  std::vector<Step> choice;  // from there to the next token
  std::vector<size_t> with_place;  // steps of the plan that need the position
  Place scores;
  std::vector<std::pair<Place, size_t>> states;  // what forget() has to clear
  std::vector<Place> ids;  // of the chosen experts, for the layers after the dense ones
  int length = 0;
  uint64_t last = 0;
  std::set<std::string> asked;

  Inside(const Weights &w, int c, int l)
      : gpu(w.gpu), file(w.file), weights(w), shape(shape_of(w.file)), context(c), library(l) {}

  // A tensor that the plan uses, or null. Those that nobody asked for make make_plan() fail.
  const Tensor *find(const std::string &name) {
    const Tensor *found = file.find(name);
    if (found) asked.insert(name);
    return found;
  }
  const Tensor &tensor(const std::string &name) {
    if (const Tensor *found = find(name)) return *found;
    throw std::runtime_error(file.path() + ": no tensor " + name);
  }
  Place at(const Tensor &w) const { return {weights.memory.id, w.offset - weights.start}; }
  Place at(const std::string &name) { return at(tensor(name)); }

  Place piece(size_t bytes) {
    const Place place{work.id, used};
    used += (bytes + 255) / 256 * 256;
    if (used > work.bytes) throw std::runtime_error("the work memory is too small");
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

  // The product of a matrix and a vector. With a residual r, the result is ready for a norm.
  Step product(const Tensor &w, Place x, bool norm, const Place *r, const Place *g, Place to) {
    const bool f32 = w.format == Format::kF32;
    const int16_t nsg = f32 ? 1 : 2;
    const int width = static_cast<int>(w.shape[0]), rows = static_cast<int>(w.shape[1]);
    if (!f32 && rows % 8 != 0) throw std::runtime_error(w.name + ": the rows are no multiple of 8");
    Step step = make(std::string("product") + suffix(w.format),
                     {{AS_NSG, nsg}, {AS_NORM, norm}, {AS_ADD, r != nullptr},
                      {AS_READY, r != nullptr}, {AS_WIDTH, width}},
                     {at(w), x, r ? *r : x, g ? *g : x, to});
    step.set_numbers(Product{width, rows, static_cast<int>(row_bytes(w.format, width)), shape.eps});
    step.groups_x = groups(rows, nsg * (f32 ? 1 : 8));
    step.threads = static_cast<uint32_t>(nsg * kSimd);
    return step;
  }

  void push(Step step, bool waits) {
    step.waits = waits;
    plan.push_back(step);
  }

  void attention(const std::string &layer, int heads_kv, Place x, Place r, Place g, Place to) {
    const int width = shape.head_width;
    if (width != 64 && width != 128) throw std::runtime_error("heads of an unusual width");
    if (shape.heads % (2 * heads_kv) != 0) throw std::runtime_error("an odd number of queries");
    const Tensor *gate = find(layer + "attn_gate.weight");
    const Tensor *q_norm = find(layer + "attn_q_norm.weight");
    if (gate && q_norm) throw std::runtime_error("a gate and a norm in one attention");
    const Place q = vector(shape.heads * width), k = vector(heads_kv * width);
    const Place v = vector(heads_kv * width), out = vector(shape.heads * width);
    const Place gates = gate ? vector(shape.heads * width) : q;
    push(product(tensor(layer + "attn_q.weight"), x, true, nullptr, nullptr, q), true);
    push(product(tensor(layer + "attn_k.weight"), x, true, nullptr, nullptr, k), false);
    push(product(tensor(layer + "attn_v.weight"), x, true, nullptr, nullptr, v), false);
    if (gate) push(product(*gate, x, true, nullptr, nullptr, gates), false);

    const int row = heads_kv * width;
    const size_t cache = static_cast<size_t>(row) * static_cast<size_t>(context) * 2;
    const Place keys = piece(cache), values = piece(cache);
    constexpr int16_t kNsg = 16;
    Step step = make("attend_" + std::to_string(width),
                     {{AS_NSG, kNsg}, {AS_GATE, gate != nullptr}, {AS_QK, q_norm != nullptr}},
                     {q, k, v, keys, values, gate ? gates : q_norm ? at(*q_norm) : q,
                      q_norm ? at(layer + "attn_k_norm.weight") : q, out});
    step.set_numbers(Attend{shape.heads, shape.heads / heads_kv, 0, row, shape.base,
                            1 / std::sqrt(static_cast<float>(width)), shape.eps});
    step.groups_x = static_cast<uint32_t>(shape.heads / 2);
    step.threads = kNsg * kSimd;
    step.group_memory =
        static_cast<uint32_t>((4 * width + kNsg * 2 * (2 + width))) * sizeof(float);
    with_place.push_back(plan.size());
    push(step, true);
    push(product(tensor(layer + "attn_output.weight"), out, false, &r, &g, to), true);
  }

  void convolution(const std::string &layer, Place x, Place r, Place g, Place to) {
    const Tensor &w = tensor(layer + "shortconv.in_proj.weight");
    if (w.shape[1] != 3 * shape.width || tensor(layer + "shortconv.conv.weight").shape[0] != 3) {
      throw std::runtime_error("a convolution of an unusual size");
    }
    const size_t bytes = 2 * static_cast<size_t>(shape.width) * sizeof(float);
    const Place state = piece(bytes), out = vector(shape.width);
    states.emplace_back(state, bytes);
    constexpr int16_t kNsg = 2;
    Step step = make(std::string("convolve") + suffix(w.format),
                     {{AS_NSG, kNsg}, {AS_NORM, true}, {AS_WIDTH, shape.width}},
                     {at(w), x, state, at(layer + "shortconv.conv.weight"), out});
    step.set_numbers(Product{shape.width, static_cast<int>(w.shape[1]),
                             static_cast<int>(row_bytes(w.format, shape.width)), shape.eps});
    step.groups_x = groups(shape.width, kNsg * 4);
    step.threads = kNsg * kSimd;
    push(step, true);
    push(product(tensor(layer + "shortconv.out_proj.weight"), out, false, &r, &g, to), true);
  }

  // Where the three matrices of an expert are, in units from the start of the weights.
  void put_places(const std::string &layer, const std::string &end, int count, uint32_t *to) {
    const char *const names[] = {"ffn_gate", "ffn_up", "ffn_down"};
    for (size_t m = 0; m < 3; m++) {
      const Tensor &w = tensor(layer + names[m] + end);
      const size_t offset = w.offset - weights.start;
      const size_t each = w.bytes / static_cast<size_t>(count);
      if (offset % UNIT != 0 || each % UNIT != 0) throw std::runtime_error("an odd place");
      for (size_t e = 0; e < static_cast<size_t>(count); e++) {
        to[3 * e + m] = static_cast<uint32_t>((offset + e * each) / UNIT);
      }
    }
  }

  void feed_forward(const std::string &layer, bool dense, Place x, Place r, Place g, Place to) {
    const std::string end = dense ? ".weight" : "_exps.weight";
    const Tensor &gate = tensor(layer + "ffn_gate" + end);
    const Tensor &up = tensor(layer + "ffn_up" + end);
    const Tensor &down = tensor(layer + "ffn_down" + end);
    const int hidden = static_cast<int>(gate.shape[1]);
    const bool shared = !dense && shape.shared_expert;
    const int parts = dense ? 1 : shape.used + shared;
    const Place chosen = piece(MOST_CHOSEN * sizeof(Chosen));
    if (gate.format != up.format) throw std::runtime_error("two formats in one expert");
    if (dense) {
      uint32_t places[3];
      put_places(layer, end, 1, places);
      const Chosen only{places[0], places[1], places[2], 1};
      std::memcpy(work.data + chosen.offset, &only, sizeof(only));
    } else {
      const auto count = static_cast<size_t>(shape.experts);
      const Place places = piece((count + 1) * 3 * sizeof(uint32_t));
      auto *table = reinterpret_cast<uint32_t *>(work.data + places.offset);
      put_places(layer, end, shape.experts, table);
      if (shared) {
        for (const char *name : {"ffn_gate", "ffn_up", "ffn_down"}) {
          if (tensor(layer + name + "_shexp.weight").format !=
              tensor(layer + name + "_exps.weight").format) {
            throw std::runtime_error("the shared expert has another format");
          }
        }
        put_places(layer, "_shexp.weight", 1, table + 3 * count);
      }
      const Place router = vector(shape.experts);
      ids.push_back(piece(MOST_CHOSEN * sizeof(int32_t)));
      push(product(tensor(layer + "ffn_gate_inp.weight"), x, true, nullptr, nullptr, router),
           true);
      Step pick = make("pick", {}, {router, at(layer + "exp_probs_b.bias"), places, chosen, ids.back()});
      pick.set_numbers(Pick{shape.experts, shape.used, shared, shape.weight_scale});
      push(pick, true);
    }
    constexpr int16_t kNsg = 2;
    const Place half = vector(static_cast<int64_t>(hidden) * parts);
    Step glu = make(std::string("glu") + suffix(gate.format),
                    {{AS_NSG, kNsg}, {AS_NORM, true}, {AS_WIDTH, shape.width}},
                    {Place{weights.memory.id, 0}, x, chosen, half});
    glu.set_numbers(Product{shape.width, hidden,
                            static_cast<int>(row_bytes(gate.format, shape.width)), shape.eps});
    glu.groups_x = groups(hidden, kNsg * 4);
    glu.groups_y = static_cast<uint32_t>(parts);
    glu.threads = kNsg * kSimd;
    push(glu, true);
    Step mix = make(std::string("mix") + suffix(down.format),
                    {{AS_NSG, kNsg}, {AS_ADD, true}, {AS_READY, true}, {AS_WIDTH, hidden},
                     {AS_CHOSEN, parts}},
                    {Place{weights.memory.id, 0}, half, r, g, to, chosen});
    mix.set_numbers(Product{hidden, shape.width, static_cast<int>(row_bytes(down.format, hidden)),
                            shape.eps});
    mix.groups_x = groups(shape.width, kNsg * 8);
    mix.threads = kNsg * kSimd;
    push(mix, true);
  }

  void make_plan() {
    const Tensor &embeddings = tensor("token_embd.weight");
    const Tensor *own = find("output.weight");
    const Place last_norm =
        at(find("output_norm.weight") ? "output_norm.weight" : "token_embd_norm.weight");
    Place now = ready_vector();
    Step embed = make(std::string("embed") + suffix(embeddings.format), {},
                      {at(embeddings), Place{tokens.id, 0}, at("blk.0.attn_norm.weight"), now});
    embed.set_numbers(Product{shape.width, shape.words,
                              static_cast<int>(row_bytes(embeddings.format, shape.width)), shape.eps});
    embed.groups_x = groups(shape.width / 4, kSimd);
    push(embed, true);
    for (int l = 0; l < shape.layers; l++) {
      const std::string layer = "blk." + std::to_string(l) + ".";
      const Place between = ready_vector(), after = ready_vector();
      const Place g = at(layer + "ffn_norm.weight");
      const int heads_kv = shape.heads_kv[static_cast<size_t>(l)];
      if (heads_kv > 0) {
        attention(layer, heads_kv, scaled(now), now, g, between);
      } else {
        convolution(layer, scaled(now), now, g, between);
      }
      const Place next = l + 1 < shape.layers
                             ? at("blk." + std::to_string(l + 1) + ".attn_norm.weight") : last_norm;
      feed_forward(layer, l < shape.dense_layers, scaled(between), between, next, after);
      now = after;
    }
    scores = vector(shape.words);
    push(product(own ? *own : embeddings, scaled(now), true, nullptr, nullptr, scores), true);

    constexpr int kPart = 4096;  // PART in the kernels
    const int parts = (shape.words + kPart - 1) / kPart;
    const Place best = piece(static_cast<size_t>(parts) * sizeof(Best));
    Step first = make("best_of_part", {}, {scores, best});
    first.set_numbers(shape.words);
    first.groups_x = static_cast<uint32_t>(parts);
    Step second = make("best_of_all", {}, {best, Place{tokens.id, 0}});
    second.set_numbers(parts);
    choice = {first, second};

    for (const Tensor &each : file.tensors()) {
      if (asked.count(each.name) == 0) {
        throw std::runtime_error("the model has a part that we do not know: " + each.name);
      }
    }
  }

  void send(bool choose) {
    if (length >= context) throw std::runtime_error("the text is too long for the cache");
    const auto here = static_cast<size_t>(length) * sizeof(int32_t);
    plan[0].places[1].offset = here;
    for (const size_t i : with_place) {
      Attend numbers;
      std::memcpy(&numbers, plan[i].numbers, sizeof(numbers));
      numbers.at = length;
      plan[i].set_numbers(numbers);
    }
    if (choose) {
      choice[1].places[1].offset = here;
      std::vector<Step> all = choice;
      all.insert(all.end(), plan.begin(), plan.end());
      last = gpu.submit(all);
    } else {
      last = gpu.submit(plan);
    }
    length++;
  }
};

Weights::Weights(Gpu &g, const Gguf &f) : gpu(g), file(f), start(UINT64_MAX) {
  uint64_t end = 0;
  for (const Tensor &tensor : file.tensors()) {
    start = std::min(start, tensor.offset);
    end = std::max(end, tensor.offset + tensor.bytes);
  }
  start = start / kPage * kPage;  // so that whole pages of the file fill whole pages of memory
  memory = gpu.allocate(end - start);
  Reader reader(file.path(), Reader::Setup{});
  Pending pending;
  constexpr size_t kStep = 8 << 20;
  for (size_t done = 0; done < memory.bytes; done += kStep) {
    reader.read({start + done, std::min(kStep, memory.bytes - done), memory.data + done}, pending,
                false);
  }
  if (!Reader::wait(pending, 0)) throw std::runtime_error("cannot read " + file.path());
}

Model::Model(const Weights &weights, int context, int library)
    : inside_(std::make_unique<Inside>(weights, context, library)) {
  Inside &in = *inside_;
  const Shape &s = in.shape;
  size_t caches = 0;
  for (const int heads : s.heads_kv) caches += static_cast<size_t>(heads * s.head_width) * 4;
  constexpr size_t kLayer = 1 << 20;  // more than the vectors of a layer need
  in.work = in.gpu.allocate(caches * static_cast<size_t>(context) +
                         static_cast<size_t>(s.layers + 4) * kLayer);
  in.tokens = in.gpu.allocate(static_cast<size_t>(context + 1) * sizeof(int32_t));
  in.make_plan();
}

Model::~Model() = default;

int Model::words() const { return inside_->shape.words; }
int Model::context() const { return inside_->context; }
int Model::length() const { return inside_->length; }

void Model::forget() {
  wait();
  for (const auto &[place, bytes] : inside_->states) {
    std::memset(inside_->work.data + place.offset, 0, bytes);
  }
  inside_->length = 0;
}

void Model::read(int token) {
  Inside &in = *inside_;
  if (token < 0 || token >= in.shape.words) throw std::runtime_error("no such token");
  if (in.length < in.context) {
    reinterpret_cast<int32_t *>(in.tokens.data)[in.length] = token;
  }
  in.send(false);
}

void Model::write() {
  if (inside_->length == 0) throw std::runtime_error("there is no text to go on from");
  inside_->send(true);
}

void Model::wait(int except) {
  const uint64_t last = inside_->last, open = static_cast<uint64_t>(except);
  if (last > open) inside_->gpu.wait(last - open);
}

const float *Model::scores() const {
  return reinterpret_cast<const float *>(inside_->work.data + inside_->scores.offset);
}

int Model::written(int at) const {
  return reinterpret_cast<const int32_t *>(inside_->tokens.data)[at];
}

int Model::layers() const { return inside_->shape.layers; }

std::span<const int> Model::experts(int layer) const {
  const Inside &in = *inside_;
  if (layer < in.shape.dense_layers) return {};
  const Place &place = in.ids.at(static_cast<size_t>(layer - in.shape.dense_layers));
  return {reinterpret_cast<const int *>(in.work.data + place.offset),
          static_cast<size_t>(in.shape.used)};
}

double Model::gpu_seconds() const { return inside_->gpu.seconds(inside_->last); }

}  // namespace engine
