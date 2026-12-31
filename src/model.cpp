#include "batch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string_view>

#include "reader.h"
#include "watch.h"

namespace rowhide {

Shape shape_of(const Gguf &file) {
  const std::string name(file.text("general.architecture"));
  Shape s;
  bool experts = true;
  if (name == "lfm2moe") {
    s.qk_norm = true;
  } else if (name == "minicpm5_moe") {
    s.gated = true;
  } else if (name == "qwen3moe") {
    s.qk_norm = s.softmax = true;
  } else if (name == "qwen3") {
    s.qk_norm = true, experts = false;
  } else if (name == "llama") {
    s.neighbors = true, experts = false;
  } else {
    throw std::runtime_error("we do not know models of the kind " + name);
  }
  std::set<std::string> known;  // settings
  const auto key = [&](const char *what) { return *known.insert(name + "." + what).first; };
  const auto fail = [&](const std::string &what) {
    throw std::runtime_error(file.path() + ": the setting " + what + " has an unusual value");
  };
  const auto number = [&](const char *what, int least = 1) {
    const int64_t value = file.integer(key(what));
    if (value < least || value > 1 << 30) fail(what);
    return static_cast<int>(value);
  };
  const auto positive = [&](const char *what) {
    const double value = file.real(key(what));
    if (!std::isfinite(value) || value <= 0) fail(what);
    return value;
  };
  const auto must_be = [&](const char *what, int64_t value) {  // if the file says anything
    if (file.has(key(what)) && file.integer(key(what)) != value) fail(what);
  };
  s.layers = number("block_count");
  s.width = number("embedding_length");
  s.heads = number("attention.head_count");
  s.head_width = file.has(key("attention.key_length")) ? number("attention.key_length")
                                                       : s.width / s.heads;
  s.words = static_cast<int>(file.tensor("token_embd.weight").shape[1]);
  s.eps = static_cast<float>(positive("attention.layer_norm_rms_epsilon"));
  s.base = positive("rope.freq_base");
  s.longest = number("context_length");
  s.hidden = number("feed_forward_length");
  s.dense_layers = s.layers;
  if (experts) {
    s.expert_hidden = number("expert_feed_forward_length");
    s.experts = number("expert_count");
    s.used = number("expert_used_count");
    if (s.softmax) {  // these files do not have to say it
      must_be("expert_gating_func", 1), must_be("leading_dense_block_count", 0);
      s.dense_layers = 0;
    } else {
      if (number("expert_gating_func") != 2) throw std::runtime_error("the router is no sigmoid");
      s.dense_layers = number("leading_dense_block_count", 0);
    }
    if (file.has(key("expert_weights_scale"))) {
      s.weight_scale = static_cast<float>(positive("expert_weights_scale"));
    }
    s.shared_expert = file.has(key("expert_shared_count")) && number("expert_shared_count", 0) > 0;
  }
  for (const int64_t each : file.integers(key("attention.head_count_kv"))) {
    if (each < 0 || each > s.heads) fail("attention.head_count_kv");
    s.heads_kv.push_back(static_cast<int>(each));
  }
  if (s.heads_kv.size() == 1) s.heads_kv.resize(static_cast<size_t>(s.layers), s.heads_kv[0]);
  // The kernels take a vector of up to 8192 numbers for a norm. The other limits only keep the
  // products of these numbers small enough for an int.
  constexpr int kWidest = 8192, kMost = 1 << 20;
  if (s.width > kWidest || int64_t{s.heads} * s.head_width > kMost || s.hidden > kMost ||
      s.expert_hidden > kMost) {
    throw std::runtime_error(file.path() + ": the model is too wide");
  }
  if (static_cast<int>(s.heads_kv.size()) != s.layers || s.experts > MOST_EXPERTS ||
      (experts && s.used < 1) || s.used > s.experts || s.used + s.shared_expert > MOST_CHOSEN ||
      s.dense_layers < 0 || s.dense_layers > s.layers || s.width < 1 || s.words < 1) {
    throw std::runtime_error(file.path() + ": the model has an unusual shape");
  }
  // what the kernels do anyway
  must_be("attention.value_length", s.head_width);
  must_be("rope.dimension_count", s.head_width);
  must_be("expert_shared_feed_forward_length", s.shared_expert ? s.expert_hidden : 0);
  must_be("vocab_size", s.words);
  const std::string table = "tokenizer.ggml.tokens";
  if (file.has(table) && file.texts(table).size() != static_cast<size_t>(s.words)) {
    throw std::runtime_error(file.path() + ": the table has another number of words than the matrix");
  }
  must_be("shortconv.l_cache", 3);
  must_be("expert_weights_norm", 1);
  // Another setting may change the calculation, for example one that stretches the positions.
  for (const std::string &each : file.settings()) {
    if (each.rfind(name + ".", 0) == 0 && known.count(each) == 0) {
      throw std::runtime_error(file.path() + ": we do not know the setting " + each);
    }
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

std::string gigabytes(size_t bytes) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.1f GB", static_cast<double>(bytes) / 1e9);
  return text;
}

uint32_t groups(int64_t rows, int per_group) {
  return static_cast<uint32_t>((rows + per_group - 1) / per_group);
}

// The product of a matrix and a vector. With a residual r, the result is ready for a norm.
Step Model::Inside::product(const Tensor &w, Place x, bool norm, const Place *r, const Place *g, Place to) {
  const bool f32 = w.format == Format::kF32;
  const int16_t nsg = f32 ? 1 : 2;
  const int width = static_cast<int>(w.shape[0]), rows = static_cast<int>(w.shape[1]);
  if (!f32 && rows % 8 != 0) throw std::runtime_error(w.name + ": the rows are no multiple of 8");
  Step step = make(std::string("product") + suffix(w.format),
                   {{AS_NSG, nsg}, {AS_NORM, norm}, {AS_ADD, r != nullptr},
                    {AS_READY, r != nullptr}, {AS_WIDTH, width}},
                   {weights.at(w), x, r ? *r : x, g ? *g : x, to});
  step.set_numbers(Product{width, rows, static_cast<int>(row_bytes(w.format, width)), shape.eps, 0});
  step.groups_x = groups(rows, nsg * (f32 ? 1 : 8));
  step.threads = static_cast<uint32_t>(nsg * kSimd);
  return step;
}

void Model::Inside::attention(const std::string &layer, int heads_kv, Place x, Place r, Place g, Place to) {
  const int width = shape.head_width;
  if (width != 64 && width != 128) throw std::runtime_error("heads of an unusual width");
  if (shape.heads % (2 * heads_kv) != 0) throw std::runtime_error("an odd number of queries");
  const int all = shape.heads * width, all_kv = heads_kv * width;
  const bool gate = shape.gated;
  const Place q = vector(all), k = vector(all_kv), v = vector(all_kv), out = vector(all);
  const Place gates = gate ? vector(all) : q;
  const auto norm_or_q = [&](const char *name) {
    return shape.qk_norm ? at(layer + name, width) : q;
  };
  push(product(tensor(layer + "attn_q.weight", shape.width, all), x, true, nullptr, nullptr, q), true);
  push(product(tensor(layer + "attn_k.weight", shape.width, all_kv), x, true, nullptr, nullptr, k), false);
  push(product(tensor(layer + "attn_v.weight", shape.width, all_kv), x, true, nullptr, nullptr, v), false);
  if (gate) {
    push(product(tensor(layer + "attn_gate.weight", shape.width, all), x, true, nullptr, nullptr,
                 gates), false);
  }

  // Reading many tokens looks at 32 rows at a time, also after the last one.
  const size_t cache = static_cast<size_t>(all_kv) * static_cast<size_t>((context + 31) / 32 * 32) * 2;
  const Place keys = piece(cache, kPage), values = piece(cache, kPage);
  kept.push_back({{keys, values}, 2, false, static_cast<size_t>(all_kv) * 2});
  // With 16 simdgroups and 4 rows at a time, the driver of the GPU took 0.2 GB more for itself in two of
  // three models, see most_threads in gpu.h. 8 were 10% slower after 6,000 tokens.
  constexpr int16_t kNsg = 14;
  Step step = make("attend_" + std::to_string(width),
                   {{AS_NSG, kNsg}, {AS_GATE, gate}, {AS_QK, shape.qk_norm},
                    {AS_NEIGHBORS, shape.neighbors}},
                   {q, k, v, keys, values, gate ? gates : norm_or_q("attn_q_norm.weight"),
                    norm_or_q("attn_k_norm.weight"), out, turns});
  step.set_numbers(Attend{shape.heads, shape.heads / heads_kv, 0, all_kv,
                          1 / std::sqrt(static_cast<float>(width)), shape.eps});
  step.groups_x = static_cast<uint32_t>(shape.heads / 2);
  step.threads = kNsg * kSimd;
  step.group_memory =
      static_cast<uint32_t>((4 * width + kNsg * 2 * (2 + width))) * sizeof(float);
  with_place.emplace_back(plan.size(), offsetof(Attend, at));
  push(step, true);
  push(product(tensor(layer + "attn_output.weight", all, shape.width), out, false, &r, &g, to), true);
}

void Model::Inside::convolution(const std::string &layer, Place x, Place r, Place g, Place to) {
  const Tensor &w = tensor(layer + "shortconv.in_proj.weight", shape.width, 3 * shape.width);
  const size_t bytes = static_cast<size_t>(shape.width) * sizeof(float);
  const auto rows = static_cast<size_t>(kept_row((context / BLOCK + 1) * BLOCK - 1) + 1);
  const Place inputs = piece(rows * bytes, kPage), out = vector(shape.width);
  kept.push_back({{inputs, {}}, 1, true, bytes});
  constexpr int16_t kNsg = 2;
  Step step = make(std::string("convolve") + suffix(w.format),
                   {{AS_NSG, kNsg}, {AS_NORM, true}, {AS_WIDTH, shape.width}},
                   {weights.at(w), x, inputs, at(layer + "shortconv.conv.weight", 3, shape.width), out});
  step.set_numbers(Convolve{shape.width, static_cast<int>(w.shape[1]),
                            static_cast<int>(row_bytes(w.format, shape.width)), shape.eps, 0});
  step.groups_x = groups(shape.width, kNsg * 4);
  step.threads = kNsg * kSimd;
  with_place.emplace_back(plan.size(), offsetof(Convolve, at));
  push(step, true);
  push(product(tensor(layer + "shortconv.out_proj.weight", shape.width, shape.width), out, false,
               &r, &g, to), true);
}

// Where the three matrices of an expert are, in units from the start of the weights.
void Model::Inside::put_places(const std::array<const Tensor *, 3> &matrices, int count, uint32_t *to) {
  for (size_t m = 0; m < 3; m++) {
    const Tensor &w = *matrices[m];
    const size_t offset = weights.at(w).offset;
    const size_t each = w.bytes / static_cast<size_t>(count);
    if (offset % UNIT != 0 || each % UNIT != 0) throw std::runtime_error("an odd place");
    for (size_t e = 0; e < static_cast<size_t>(count); e++) {
      to[3 * e + m] = static_cast<uint32_t>((offset + e * each) / UNIT);
    }
  }
}

void Model::Inside::feed_forward(const std::string &layer, bool dense, Place x, Place r, Place g, Place to) {
  const int hidden = dense ? shape.hidden : shape.expert_hidden;
  const auto matrices = [&](const std::string &end, int count) {
    return std::array{&tensor(layer + "ffn_gate" + end, shape.width, hidden, count),
                      &tensor(layer + "ffn_up" + end, shape.width, hidden, count),
                      &tensor(layer + "ffn_down" + end, hidden, shape.width, count)};
  };
  const std::array all = matrices(dense ? ".weight" : "_exps.weight", dense ? 1 : shape.experts);
  const Tensor &gate = *all[0], &up = *all[1], &down = *all[2];
  const bool shared = !dense && shape.shared_expert;
  const int parts = dense ? 1 : shape.used + shared;
  const Place chosen = piece(MOST_CHOSEN * sizeof(Chosen));
  if (gate.format != up.format) throw std::runtime_error("two formats in one expert");
  if (dense) {
    uint32_t places[3];
    put_places(all, 1, places);
    const Chosen only{places[0], places[1], places[2], 1};
    std::memcpy(work.data + chosen.offset, &only, sizeof(only));
  } else {
    const auto count = static_cast<size_t>(shape.experts);
    const Place places = piece((count + 1) * 3 * sizeof(uint32_t));
    auto *table = reinterpret_cast<uint32_t *>(work.data + places.offset);
    tables.push_back(places);
    if (!weights.store) put_places(all, shape.experts, table);
    if (shared) {
      const std::array its = matrices("_shexp.weight", 1);
      for (size_t m = 0; m < 3; m++) {
        if (its[m]->format != all[m]->format) {
          throw std::runtime_error("the shared expert has another format");
        }
      }
      put_places(its, 1, table + 3 * count);
    }
    const Place router = vector(shape.experts);
    ids.push_back(piece(MOST_CHOSEN * sizeof(int32_t)));
    push(product(tensor(layer + "ffn_gate_inp.weight", shape.width, shape.experts), x, true,
                 nullptr, nullptr, router), true);
    const Place bias = shape.softmax ? router : at(layer + "exp_probs_b.bias", shape.experts);
    Step pick = make("pick", {}, {router, bias, places, chosen, ids.back()});
    pick.set_numbers(Pick{shape.experts, shape.used, shared, shape.softmax, shape.weight_scale});
    push(pick, true);
    if (weights.store) meetings.push_back({plan.size(), chosen, ids.back()});
  }
  constexpr int16_t kNsg = 2;
  const Place half = vector(static_cast<int64_t>(hidden) * parts);
  Step glu = make(std::string("glu") + suffix(gate.format),
                  {{AS_NSG, kNsg}, {AS_NORM, true}, {AS_WIDTH, shape.width}},
                  {weights.start(), x, chosen, half, weights.second_start()});
  glu.set_numbers(Product{shape.width, hidden,
                          static_cast<int>(row_bytes(gate.format, shape.width)), shape.eps,
                          weights.second()});
  glu.groups_x = groups(hidden, kNsg * 4);
  glu.groups_y = static_cast<uint32_t>(parts);
  glu.threads = kNsg * kSimd;
  push(glu, true);
  Step mix = make(std::string("mix") + suffix(down.format),
                  {{AS_NSG, kNsg}, {AS_ADD, true}, {AS_READY, true}, {AS_WIDTH, hidden},
                   {AS_CHOSEN, parts}},
                  {weights.start(), half, r, g, to, chosen, weights.second_start()});
  mix.set_numbers(Product{hidden, shape.width, static_cast<int>(row_bytes(down.format, hidden)),
                          shape.eps, weights.second()});
  mix.groups_x = groups(shape.width, kNsg * 8);
  mix.threads = kNsg * kSimd;
  push(mix, true);
}

// The angles grow with the position, and with them the error of 32 bits. So the CPU calculates
// the cosines and sines with 64 bits, once for all positions.
void Model::Inside::make_turns() {
  const auto pairs = static_cast<size_t>(shape.head_width / 2);
  const auto positions = static_cast<size_t>(context);
  turns = vector(static_cast<int64_t>(2 * pairs * positions));
  auto *to = reinterpret_cast<float *>(work.data + turns.offset);
  // Some models turn slower than the formula says, by a factor for each pair.
  const float *slower = nullptr;
  if (find("rope_freqs.weight")) {
    slower = reinterpret_cast<const float *>(
        weights.memory.data + at("rope_freqs.weight", static_cast<int>(pairs)).offset);
  }
  for (size_t i = 0; i < pairs; i++) {
    const double step = std::pow(shape.base, -static_cast<double>(i) / static_cast<double>(pairs)) /
                        (slower ? static_cast<double>(slower[i]) : 1);
    if (!std::isfinite(step)) throw std::runtime_error("the positions make no sense");
    for (size_t at = 0; at < positions; at++) {
      const double angle = static_cast<double>(at) * step;
      to[2 * (at * pairs + i)] = static_cast<float>(std::cos(angle));
      to[2 * (at * pairs + i) + 1] = static_cast<float>(std::sin(angle));
    }
  }
}

void Model::Inside::make_plan() {
  make_turns();
  const Tensor &embeddings = tensor("token_embd.weight", shape.width, shape.words);
  const bool own = find("output.weight");
  const Place last_norm = at(
      find("output_norm.weight") ? "output_norm.weight" : "token_embd_norm.weight", shape.width);
  Place now = ready_vector();
  Step embed = make(std::string("embed") + suffix(embeddings.format), {},
                    {weights.at(embeddings), Place{tokens.id, 0}, at("blk.0.attn_norm.weight", shape.width), now});
  embed.set_numbers(Product{shape.width, shape.words,
                            static_cast<int>(row_bytes(embeddings.format, shape.width)), shape.eps, 0});
  embed.groups_x = groups(shape.width / 4, kSimd);
  push(embed, true);
  for (int l = 0; l < shape.layers; l++) {
    const std::string layer = "blk." + std::to_string(l) + ".";
    const Place between = ready_vector(), after = ready_vector();
    const Place g = at(layer + "ffn_norm.weight", shape.width);
    const int heads_kv = shape.heads_kv[static_cast<size_t>(l)];
    if (heads_kv > 0) {
      attention(layer, heads_kv, scaled(now), now, g, between);
    } else {
      convolution(layer, scaled(now), now, g, between);
    }
    const std::string next_norm = "blk." + std::to_string(l + 1) + ".attn_norm.weight";
    const Place next = l + 1 < shape.layers ? at(next_norm, shape.width) : last_norm;
    feed_forward(layer, l < shape.dense_layers, scaled(between), between, next, after);
    now = after;
  }
  scores = vector(shape.words);
  push(product(own ? tensor("output.weight", shape.width, shape.words) : embeddings, scaled(now), true, nullptr, nullptr, scores), true);

  constexpr int kPart = 4096;  // PART in the kernels
  const int parts = (shape.words + kPart - 1) / kPart;
  const Place best = piece(static_cast<size_t>(parts) * sizeof(Best));
  Step first = make("best_of_part", {}, {scores, best});
  first.set_numbers(shape.words);
  first.groups_x = static_cast<uint32_t>(parts);
  Step second = make("best_of_all", {}, {best, Place{tokens.id, 0}});
  second.set_numbers(parts);
  choice = {first, second};
  Step third = make("draw_of_part", {}, {scores, Place{tokens.id, 0}, best});
  third.groups_x = static_cast<uint32_t>(parts);
  draw = {third, second};

  for (const Tensor &each : file.tensors()) {
    if (asked.count(each.name) == 0) {
      throw std::runtime_error("the model has a part that we do not know: " + each.name);
    }
  }
}

// Where the experts of a layer are, for the next tokens. In place of those that are not in memory
// the GPU finds zeros, so that they add nothing.
void Model::Inside::update_table(size_t which) {
  auto *table = reinterpret_cast<uint32_t *>(work.data + tables[which].offset);
  for (int e = 0; e < shape.experts; e++) {
    Store::Place place;
    const bool there = weights.store->has(static_cast<int>(which), e, place);
    for (size_t m = 0; m < 3; m++) {
      *table++ = static_cast<uint32_t>((there ? weights.store_start + place[m] : weights.zeros) / UNIT);
    }
  }
}

// The GPU has gone on as if all experts of the layer were where the table says. Returns whether
// they were. If not, it brings the others, and makes a list of steps that do the first half of their
// work: no expert needs another one for that, so it stays right for those that were there.
//
// Meanwhile the GPU runs ahead. What it calculates without the missing experts is wrong and will be
// repeated, but almost right: enough to guess which experts the next layers will need, so that the
// SSD can read them already. Processors do the same while they wait for memory (runahead execution).
// It gets the next layer before it has finished the last one, so that there is no gap. And at the next
// layer that lacks experts it goes on from where it was, though that is a little older then. It stops
// while the SSD has much to read that nobody needs yet: a guess that begins late does not help, and a
// wrong one costs the time of the SSD.
bool Model::Inside::bring(size_t which, std::vector<Step> &again) {
  constexpr size_t kLayersAhead = 12, kAtOnce = 2, kMostWaiting = 12'000'000;
  Store &store = *weights.store;
  const Meeting &meeting = meetings[which];
  const auto chosen_ones = [&](size_t layer) {
    return std::span(reinterpret_cast<const int *>(work.data + meetings[layer].ids.offset),
                     static_cast<size_t>(shape.used));
  };
  const auto needed = chosen_ones(which);
  std::array<Store::Place, MOST_CHOSEN> places;
  store.take(static_cast<int>(which), needed, std::span(places).first(needed.size()));
  auto *chosen = reinterpret_cast<Chosen *>(work.data + meeting.chosen.offset);
  std::array<bool, MOST_CHOSEN> right;
  const auto unit = [&](size_t i, size_t m) {
    return static_cast<uint32_t>((weights.store_start + places[i][m]) / UNIT);
  };
  bool all = true;
  for (size_t i = 0; i < needed.size(); i++) {
    right[i] = chosen[i].gate == unit(i, 0) && chosen[i].up == unit(i, 1) && chosen[i].down == unit(i, 2);
    all = all && right[i];
  }
  if (all) return true;

  const uint64_t ahead = last;  // the only steps that look at what we change below
  struct Run {
    uint64_t number;  // of the steps
    size_t layer;     // whose experts they choose
  };
  std::deque<Run> runs;
  if (which + 1 < meetings.size()) runs.push_back({ahead, which + 1});
  const size_t end = std::min(which + kLayersAhead + 1, meetings.size());
  size_t next = std::max(which + 2, scouted);
  while (!store.ready(static_cast<int>(which))) {
    if (!runs.empty() && gpu.done(runs.front().number)) {
      const size_t layer = runs.front().layer;
      runs.pop_front();
      store.prepare(static_cast<int>(layer), chosen_ones(layer));
      scouted = std::max(scouted, layer + 1);
    } else if (runs.size() < kAtOnce && next < end && store.waiting() < kMostWaiting) {
      const size_t from = meetings[next - 1].after, to = meetings[next].after;
      update_table(next);
      last = gpu.try_out(std::span(plan).subspan(from, to - from));
      runs.push_back({last, next++}), ran_ahead++;
    } else if (!runs.empty()) {
      __asm__ volatile("wfe");
    } else {
      gpu.keep_awake();
    }
  }
  taken_back += gpu.take_back();
  if (!store.wait(static_cast<int>(which), 0)) throw std::runtime_error("cannot read an expert");
  gpu.wait(ahead);

  const Step &half = plan[meeting.after];
  for (size_t i = 0, last_one = 0; i < needed.size(); i++) {
    if (right[i]) continue;
    chosen[i].gate = unit(i, 0), chosen[i].up = unit(i, 1), chosen[i].down = unit(i, 2);
    if (again.empty() || last_one != i) {
      Step &run = again.emplace_back(half);
      run.waits = again.size() == 1, run.groups_y = 0;
      run.places[2].offset += i * sizeof(Chosen);
      run.places[3].offset += i * static_cast<size_t>(shape.expert_hidden) * sizeof(float);
    }
    again.back().groups_y++, last_one = i + 1;  // together with a neighbor
  }
  return false;
}

Model::Mark Model::mark() const {
  const Inside &in = *inside_;
  Mark mark{in.length, {}};
  for (const Kept &each : in.kept) {
    for (const int back : {1, 2}) {
      if (!each.inputs) continue;
      const char *from = in.work.data + each.places[0].offset + each.row(in.length - back);
      mark.inputs.insert(mark.inputs.end(), from, from + each.bytes);
    }
  }
  return mark;
}

void Model::back_to(const Mark &mark) {
  wait();
  Inside &in = *inside_;
  if (mark.length > in.length) throw std::runtime_error("the mark is from another text");
  const char *from = mark.inputs.data();
  for (const Kept &each : in.kept) {
    for (const int back : {1, 2}) {
      if (!each.inputs) continue;
      std::memcpy(in.work.data + each.places[0].offset + each.row(mark.length - back), from, each.bytes);
      from += each.bytes;
    }
  }
  in.length = mark.length, in.inputs_from = mark.length - 2, in.scored = false;
}

void Model::Inside::send(bool choose) {
  if (length >= context) throw std::runtime_error("the text is too long for the cache");
  doubtful = true;  // from here on, as wrong parts may leave anything if this fails
  const auto here = static_cast<size_t>(length) * sizeof(int32_t);
  plan[0].places[1].offset = here;
  for (const auto &[step, offset] : with_place) {
    std::memcpy(plan[step].numbers + offset, &length, sizeof(length));
  }
  need(length + 1);
  std::vector<Step> part;
  if (choose) {
    choice[1].places[1].offset = here;
    part = choice;
    if (sampling.temperature > 0) {
      constexpr double kAll = 1e30;
      draw[0].places[1].offset = draw[1].places[1].offset = here;
      draw[0].set_numbers(Draw{
          shape.words, static_cast<float>(sampling.temperature),
          static_cast<float>(sampling.min_p > 0 ? -std::log(sampling.min_p) : kAll), length,
          {static_cast<uint32_t>(sampling.seed), static_cast<uint32_t>(sampling.seed >> 32)}});
      part.insert(part.end(), draw.begin(), draw.end());
    }
  }
  const auto submit = [&](size_t from, size_t to) {
    part.insert(part.end(), plan.begin() + static_cast<std::ptrdiff_t>(from),
                plan.begin() + static_cast<std::ptrdiff_t>(to));
    last = gpu.submit(part);
    part.clear();
  };
  // Only the end of a part tells which experts the next one needs. But the GPU gets that one before,
  // as if all of them were in memory: then it need not wait for the CPU if they are.
  const auto end = [&](size_t m) { return m < meetings.size() ? meetings[m].after : plan.size(); };
  const auto prepare = [&](size_t m) { if (m < meetings.size()) update_table(m); };
  scouted = 0;
  prepare(0), submit(0, end(0));
  for (size_t m = 0; m < meetings.size(); m++) {
    const uint64_t before = last;
    prepare(m + 1), submit(end(m), end(m + 1));
    gpu.wait(before);
    if (!bring(m, part)) prepare(m + 1), submit(end(m) + 1, end(m + 1));
  }
  length++, scored = true;
  inputs_from = std::max(inputs_from, length - KEPT_INPUTS);
}
namespace {
size_t work_for(const Shape &s, int context);
size_t rows_in_cache(int context) { return static_cast<size_t>((context + 31) / 32 * 32); }
}  // namespace

namespace {
// The router of some models adds numbers of about 200 to its scores, which are at most 1. Then 32 bits leave
// little for the score, and experts that are almost equally good can change their places. As only the
// differences count, this takes away the largest number. It leaves all as they are if one of them would become
// larger, so that it would leave less for the scores, or would have to be rounded.
void without_common_part(float *numbers, size_t count) {
  const float most = *std::max_element(numbers, numbers + count);
  if (std::all_of(numbers, numbers + count, [&](float each) {
        const float rest = each - most;
        return std::abs(rest) <= std::abs(each) &&
               static_cast<double>(rest) == static_cast<double>(each) - static_cast<double>(most);
      })) {
    for (size_t i = 0; i < count; i++) numbers[i] -= most;
  }
}
}  // namespace

Weights::Weights(Gpu &g, const Gguf &f, double share, int context, const Copy *copy) : gpu(g), file(f) {
  // As in the file, the place of a tensor may be anywhere in a block, so that the SSD can write
  // into it directly. Neighbors in the file stay neighbors, and are read in one piece.
  constexpr size_t kBlock = 4096, kPiece = 8 << 20;
  const auto blocks = [](size_t bytes) { return (bytes + kBlock - 1) / kBlock * kBlock; };
  const auto experts = [&](const std::string &name) {
    return share < 1 && name.find("_exps.") != std::string::npos;
  };
  struct Run {
    uint64_t offset;
    size_t bytes, to;
  };
  std::vector<const Tensor *> tensors;
  for (const Tensor &tensor : file.tensors()) {
    if (!experts(tensor.name)) tensors.push_back(&tensor);
  }
  std::sort(tensors.begin(), tensors.end(),
            [](const Tensor *a, const Tensor *b) { return a->offset < b->offset; });
  std::vector<Run> runs;
  size_t used_bytes = 0;
  for (const Tensor *tensor : tensors) {
    if (runs.empty() || tensor->offset - runs.back().offset - runs.back().bytes >= kBlock) {
      runs.push_back({tensor->offset, 0, blocks(used_bytes) + tensor->offset % kBlock});
    }
    Run &run = runs.back();
    places_[tensor->name] = run.to + (tensor->offset - run.offset);
    run.bytes = tensor->offset - run.offset + tensor->bytes;
    used_bytes = run.to + run.bytes;
  }

  const Shape shape = shape_of(file);
  std::vector<Experts> layers;
  for (int l = shape.dense_layers; share < 1 && l < shape.layers; l++) {
    Experts &each = layers.emplace_back();
    const char *const names[] = {"ffn_gate", "ffn_up", "ffn_down"};
    for (size_t m = 0; m < 3; m++) {
      const Tensor &w = file.tensor("blk." + std::to_string(l) + "." + names[m] + "_exps.weight");
      each.offset[m] = w.offset;
      each.bytes[m] = w.bytes / static_cast<size_t>(shape.experts);
    }
  }
  constexpr int kSpares = 48;  // enough to keep the SSD busy while a prompt goes through a layer
  const Store::Setup setup{
      .experts = shape.experts,
      .slots = std::max(shape.used, static_cast<int>(std::lround(share * shape.experts))),
      .spares = kSpares};
  // We hold the weights ourselves. If the system kept its own copy, because another program has
  // read the file, both would not fit. It would rather compress our memory than let the copy go,
  // and in 2 of 3 trials a token took almost twice as long.
  drop_from_cache(file.path());
  if (copy != nullptr) drop_from_cache(copy->path);  // else it would seem faster than it is
  zeros = store_start = blocks(used_bytes);
  size_t largest = 0;
  for (const Experts &each : layers) largest = std::max({largest, each.bytes[0], each.bytes[1], each.bytes[2]});
  store_start += blocks(largest);
  size_t bytes = store_start + (layers.empty() ? 0 : Store::bytes_needed(layers, setup));
  size_t work = 0, room = 0;
  if (context > 0 && !layers.empty()) {
    const auto pages = [](size_t count) { return (count + kPage - 1) / kPage * kPage; };
    text_start = pages(bytes), text_context = context;
    work = pages(work_for(shape, context));
    room = Batch::can(shape) ? Batch::bytes_needed(shape, context) : 0;
    bytes = text_start + work + room;
  }
  if (bytes > gpu.most_memory()) {
    throw std::runtime_error("this needs " + gigabytes(bytes) + " of memory, and the GPU may use " +
                             gigabytes(gpu.most_memory()) + "; try a smaller --share");
  }
  if (bytes / UNIT > UINT32_MAX) {  // the kernels get the places of the weights as such numbers
    throw std::runtime_error("this needs " + gigabytes(bytes) + " of memory, and Rowhide can only use " +
                             gigabytes(size_t{UINT32_MAX} * UNIT) + "; try a smaller --share");
  }
  for (const Tensor *tensor : tensors) {  // the kernels get the experts one by one
    const bool parts = tensor->name.find("_exps.") != std::string::npos;
    const auto count = static_cast<size_t>(parts ? shape.experts : 1);
    largest = std::max(largest, static_cast<size_t>(tensor->bytes) / count);
  }
  memory = gpu.allocate(bytes, largest, text_start > 0 ? text_start : SIZE_MAX);
  second_ = memory.second == SIZE_MAX ? UINT32_MAX : static_cast<uint32_t>(memory.second / UNIT);

  Reader::Setup reading;
  const char *const divided = std::getenv("ROWHIDE_DIVIDED");  // for tests, as small models have small experts
  if (divided) reading.divided = std::strtoul(divided, nullptr, 10);
  reader = std::make_unique<Reader>(file.path(), reading, copy);
  Pending pending;  // stays until nothing is on its way any more
  try {
    for (const Run &run : runs) {
      for (size_t done = 0; done < run.bytes; done += kPiece) {
        reader->read({run.offset + done, std::min(kPiece, run.bytes - done),
                      memory.data + run.to + done}, pending, true);
      }
    }
  } catch (...) {
    Reader::wait(pending, 0);
    throw;
  }
  if (!Reader::wait(pending, 0)) throw std::runtime_error("cannot read " + file.path());
  if (copy != nullptr && reader->balance() == 0) {
    std::fprintf(stderr, "the copy is on a much slower drive than the model, so it brings almost nothing\n");
  }
  for (int l = shape.dense_layers; !shape.softmax && l < shape.layers; l++) {
    const Tensor &bias = file.tensor("blk." + std::to_string(l) + ".exp_probs_b.bias");
    if (bias.format != Format::kF32 || bias.bytes == 0) continue;  // the model will complain about it
    without_common_part(reinterpret_cast<float *>(memory.data + places_.at(bias.name)),
                        static_cast<size_t>(bias.bytes) / sizeof(float));
  }
  if (!layers.empty()) {
    store = std::make_unique<Store>(*reader, layers, setup, memory.data + store_start);
    store->fill();
    if (context > 0) {
      const size_t from = text_start + work - store_start;
      text_room = {from, from + room};
    }
  }
}

Weights::~Weights() = default;

Place Weights::at(const Tensor &tensor) const {
  const auto found = places_.find(tensor.name);
  if (found == places_.end()) throw std::runtime_error(tensor.name + " is not in the memory");
  return {memory.id, found->second};
}

namespace {
size_t work_for(const Shape &s, int context) {
  auto caches = static_cast<size_t>(s.head_width) * sizeof(float);  // and the table of the turns
  for (const int heads : s.heads_kv) {
    const size_t inputs = static_cast<size_t>(s.width) * sizeof(float) * 2 / BLOCK;
    caches += heads > 0 ? static_cast<size_t>(heads * s.head_width) * 4 : inputs;
  }
  constexpr size_t kLayer = 1 << 20;  // more than the vectors of a layer need
  return caches * static_cast<size_t>(context) + static_cast<size_t>(s.layers + 4) * kLayer;
}
size_t tokens_for(int context) { return static_cast<size_t>(context + 1) * sizeof(int32_t); }
}  // namespace

size_t memory_for_text(const Gguf &file, int context) {
  return work_for(shape_of(file), context) + tokens_for(context);
}

Model::Model(const Weights &weights, int context, int library, const Model *other)
    : inside_(std::make_unique<Inside>(weights, context, library)) {
  Inside &in = *inside_;
  const Shape &s = in.shape;
  if (context > s.longest) {
    throw std::runtime_error("the model was made for " + std::to_string(s.longest) + " tokens");
  }
  if (other) {
    if (other->context() != context) throw std::runtime_error("models of different sizes");
    in.work = other->inside_->work, in.tokens = other->inside_->tokens;
  } else {
    if (weights.text_context == context && !weights.text_used) {
      in.lending = std::make_shared<Lending>(weights);
      in.work = weights.memory;
    } else {
      in.work = in.gpu.allocate(work_for(s, context));
    }
    in.tokens = in.gpu.allocate(tokens_for(context));
  }
  if (other) in.lending = other->inside_->lending;
  in.used = in.lending ? weights.text_start : 0;
  in.work_end = in.used + work_for(s, context);
  in.make_plan();
  if (in.lending && !other) in.lending->begin(in.kept, context);
}

void Lending::begin(const std::vector<Kept> &kept, int context) {
  Store &store = *weights.store;
  // For tests: so many slots in each part. A small model would need no SSD any more if it had all of the
  // memory. And whoever reads what nobody has written finds no numbers there.
  const char *const given = std::getenv("ROWHIDE_LEND");
  const size_t most = given ? std::strtoul(given, nullptr, 10) : SIZE_MAX;
  spoils = given != nullptr;
  store.add(weights.text_room, most), store.add(store.spare_part(), most);
  for (const Kept &each : kept) {
    if (each.inputs) continue;
    for (int i = 0; i < each.count; i++) {
      const auto count = static_cast<int>(rows_in_cache(context));
      const Rows &added = rows.emplace_back(Rows{each.places[i].offset, each.bytes, count, count});
      store.add(part(added.begin, added.begin + static_cast<size_t>(count) * added.bytes), most);
    }
  }
  lend(0);
  store.lend(weights.text_room), store.lend(store.spare_part());
  store.fill();
}

// The caches of all layers grow alike. So that not all of them need their memory at the same token, one
// gets it a little earlier than the next.
void Lending::lend(int tokens) {
  const int from = with_margin(tokens) + 2 * static_cast<int>(rows.size());
  for (Rows &each : rows) {
    if (from >= each.kept) continue;
    const size_t end = each.begin + static_cast<size_t>(each.count) * each.bytes;
    weights.store->lend(part(each.begin + static_cast<size_t>(from) * each.bytes, end));
    const size_t first = weights.store->first_lent(part(each.begin, end)) + weights.store_start;
    each.kept = std::min(each.count, static_cast<int>((first - each.begin) / each.bytes));
  }
}

bool Lending::lent(int tokens) const {
  int from = with_margin(tokens);
  for (const Rows &each : rows) {
    if (std::min(from, each.count) > each.kept) return true;
    from += 2;
  }
  return false;
}

void Lending::take_back(int tokens) {
  int to = with_margin(tokens);
  for (Rows &each : rows) {
    const int wanted = std::min(to, each.count);
    to += 2;
    if (wanted <= each.kept) continue;
    const size_t begin = each.begin + static_cast<size_t>(each.kept) * each.bytes;
    const size_t end = each.begin + static_cast<size_t>(each.count) * each.bytes;
    Store &store = *weights.store;
    store.take_back(part(begin, each.begin + static_cast<size_t>(wanted) * each.bytes));
    const size_t next = store.first_lent(part(begin, end)) + weights.store_start;
    // Attention gives rows after the last token the weight zero, but zero times NaN is NaN.
    std::memset(weights.memory.data + begin, 0, next - begin);
    each.kept = static_cast<int>((next - each.begin) / each.bytes);
  }
}

void Lending::take_room() {
  weights.store->take_back(weights.text_room);
  const size_t bytes = weights.text_room.end - weights.text_room.begin;
  if (spoils) std::memset(weights.memory.data + weights.store_start + weights.text_room.begin, 0xff, bytes);
}

void Model::Inside::need(int count) {
  if (!lending || !lending->lent(count)) return;
  gpu.finish();  // it may still use the experts there, also for another model
  lending->take_back(count);
}

Model::~Model() = default;

Model::Inside::Inside(const Weights &w, int c, int l)
    : gpu(w.gpu), file(w.file), weights(w), shape(shape_of(w.file)), context(c), library(l) {}
Model::Inside::~Inside() = default;

int Model::words() const { return inside_->shape.words; }
int Model::context() const { return inside_->context; }
int Model::length() const { return inside_->length; }

void Model::forget() {
  wait();
  const auto clear = [&](size_t begin, int rows, size_t bytes) {
    // Attention gives rows after the last token the weight zero, but zero times NaN is NaN.
    if (inside_->doubtful) std::memset(inside_->work.data + begin, 0, static_cast<size_t>(rows) * bytes);
  };
  if (inside_->lending) {
    for (const Lending::Rows &each : inside_->lending->rows) clear(each.begin, each.kept, each.bytes);
    inside_->lending->lend(0);
  } else {
    for (const Kept &each : inside_->kept) {
      for (int i = 0; i < (each.inputs ? 0 : each.count); i++) {
        clear(each.places[i].offset, inside_->context, each.bytes);
      }
    }
  }
  inside_->length = inside_->inputs_from = 0, inside_->scored = inside_->doubtful = false;
}

bool Model::back_to(int length) {
  Inside &in = *inside_;
  if (length < 0 || length > in.length) throw std::runtime_error("the text is not that long");
  if (length == in.length) return true;
  for (const Kept &each : in.kept) {
    for (const int needed : {length - 2, length - 1}) {
      if (each.inputs && needed < in.inputs_from && !stays(needed)) return false;
    }
  }
  wait();
  in.length = length, in.inputs_from = std::min(in.inputs_from, length), in.scored = false;
  if (in.lending) in.lending->lend(length);
  return true;
}
std::vector<std::span<char>> Model::memory(int block) const {
  const Inside &in = *inside_;
  const int start = block * BLOCK, end = start + BLOCK;
  if (block < 0 || end > in.context) throw std::runtime_error("the cache has no such block");
  if (in.lending) {
    const std::lock_guard lock(in.lending->mutex);  // more than one thread may fill blocks
    inside_->need(end);
  }
  std::vector<std::span<char>> all;
  for (const Kept &each : in.kept) {
    const int rows = each.inputs ? 2 : BLOCK;
    for (int i = 0; i < each.count; i++) {
      char *const from = in.work.data + each.places[i].offset + each.row(end - rows);
      all.emplace_back(from, static_cast<size_t>(rows) * each.bytes);
    }
  }
  return all;
}
void Model::go_on_after(std::span<const int> tokens) {
  Inside &in = *inside_;
  const int length = static_cast<int>(tokens.size());
  if (length % BLOCK != 0 || length > in.context) throw std::runtime_error("no whole blocks");
  wait();
  std::copy(tokens.begin(), tokens.end(), reinterpret_cast<int32_t *>(in.tokens.data));
  in.length = in.inputs_from = length, in.scored = false;
}

void Model::read(int token) {
  Inside &in = *inside_;
  if (token < 0 || token >= in.shape.words) throw std::runtime_error("no such token");
  if (in.length < in.context) {
    reinterpret_cast<int32_t *>(in.tokens.data)[in.length] = token;
  }
  in.send(false);
}

void Model::read(std::span<const int> tokens, std::vector<std::vector<char>> *traces) {
  Inside &in = *inside_;
  if (tokens.size() < 2 || !Batch::can(in.shape)) {
    for (const int token : tokens) {
      read(token), wait();
      if (traces) traces->push_back(trace());
    }
    return;
  }
  if (!in.batch) in.batch = std::make_unique<Batch>(in);
  // in parts of the same size, as a short last one would need almost as many experts as the others
  for (size_t parts = (tokens.size() + Batch::kMost - 1) / Batch::kMost; parts > 0; parts--) {
    const size_t some = (tokens.size() + parts - 1) / parts;
    in.batch->read(tokens.first(some), traces);
    tokens = tokens.subspan(some);
  }
}

void Model::write() {
  if (!inside_->scored) throw std::runtime_error("there is no token to go on from");
  inside_->send(true);
}

void Model::wait(int except) {
  const uint64_t last = inside_->last, open = static_cast<uint64_t>(except);
  if (last > open) inside_->gpu.wait(last - open);
}

const float *Model::scores() const {
  return reinterpret_cast<const float *>(inside_->work.data + inside_->scores.offset);
}

void check(const Sampling &sampling) {
  if (!(sampling.temperature >= 0 && sampling.temperature <= 100)) {
    throw std::runtime_error("the temperature has to be from 0 to 100");
  }
  if (!(sampling.min_p >= 0 && sampling.min_p <= 1)) {
    throw std::runtime_error("min-p has to be from 0 to 1");
  }
}
void Model::choose_by(const Sampling &sampling) {
  check(sampling);
  inside_->sampling = sampling;
  // With so little the GPU would divide by zero, and only the best token has a chance anyway.
  if (sampling.temperature < 1e-30) inside_->sampling.temperature = 0;
}

int Model::written(int at) const {
  return reinterpret_cast<const int32_t *>(inside_->tokens.data)[at];
}

std::vector<char> Model::trace() const {
  const Inside &in = *inside_;
  std::vector<char> out;
  const auto add = [&](const Place &place, size_t offset, size_t bytes) {
    const char *from = in.work.data + place.offset + offset;
    out.insert(out.end(), from, from + bytes);
  };
  for (size_t l = 0; l < in.kept.size(); l++) {
    const auto dense = static_cast<size_t>(in.shape.dense_layers);
    if (l >= dense) add(in.ids[l - dense], 0, static_cast<size_t>(in.shape.used) * sizeof(int));
    const Kept &each = in.kept[l];
    for (int i = 0; i < each.count; i++) {
      add(each.places[i], each.row(in.length - 1), each.bytes);
    }
  }
  return out;
}

void Model::finish() {
  inside_->gpu.finish();
  // Once something is no number, it stays in the text: all later tokens look at it.
  if (length() > 0 && !std::all_of(scores(), scores() + words(), [](float x) { return std::isfinite(x); })) {
    throw std::runtime_error("the scores are no numbers; is the model broken?");
  }
  inside_->doubtful = false;
}

double Model::gpu_seconds() const { return inside_->gpu.seconds(inside_->last); }
uint64_t Model::bytes_of_copy() const { return inside_->weights.reader->bytes_of_copy(); }

Store::Counts Model::experts() const {
  return inside_->weights.store ? inside_->weights.store->counts() : Store::Counts{};
}

uint64_t Model::ran_ahead() const { return inside_->ran_ahead; }

uint64_t Model::taken_back() const { return inside_->taken_back; }

}  // namespace rowhide
