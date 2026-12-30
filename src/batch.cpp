#include "batch.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rowhide {
namespace {

constexpr int kEntries = 4096;  // results of experts that fit into the memory at once
constexpr int kStep = 16;       // a tile has 16, 32, 48 or 64 tokens
constexpr int kManyTokens = 256;  // that need nearly all experts of a layer

int whole(int count) { return (count + kStep - 1) / kStep * kStep; }
// The experts of a layer come in groups of one or more, a dense layer in one for each chunk.
size_t groups_for(const Shape &shape, size_t tokens) {
  return std::max(static_cast<size_t>(shape.experts) + 2, tokens / Batch::kChunk + 1);
}

}  // namespace

// In the order of the places in the constructor
std::vector<size_t> Batch::pieces(const Shape &s, int context) {
  // The kernels write whole blocks of tokens, also after the last one.
  const auto all_tokens = static_cast<size_t>(whole(std::min(kMost, context)));
  const auto most = std::min(all_tokens, static_cast<size_t>(kChunk));
  const auto width = static_cast<size_t>(s.width);
  const auto heads = static_cast<size_t>(s.heads * s.head_width);
  const auto parts = static_cast<size_t>(std::max(1, s.used + s.shared_expert));  // 1: a dense layer
  const auto hidden = static_cast<size_t>(s.hidden), small = static_cast<size_t>(s.expert_hidden);
  const size_t groups = groups_for(s, all_tokens);
  return {all_tokens * width * 4, all_tokens * width * 4, most * width * 4,  // r, x, delta
          most * std::max(heads, 3 * width) * 4,  // q, or the products of a convolution
          most * heads * 4, most * heads * 4, most * std::max(heads, width) * 4,  // k, v, out
          s.gated ? most * heads * 4 : 4,  // gates
          all_tokens * static_cast<size_t>(s.experts) * 4,  // scores
          all_tokens * MOST_CHOSEN * sizeof(Chosen), all_tokens * MOST_CHOSEN * 4,  // chosen, ids
          std::max(most * hidden, kEntries * small) * 4, kEntries * width * 4,  // half, results
          all_tokens * width * 4, (all_tokens / TILE + 1) * sizeof(Tile),  // aside, all
          (all_tokens * parts / TILE + groups) * sizeof(Tile),  // tiles
          (all_tokens * parts + groups * kStep) * 4,  // who
          groups * (all_tokens + 1) * 4, all_tokens * parts * sizeof(Item)};  // begins, items
}

size_t Batch::bytes_needed(const Shape &shape, int context) {
  size_t sum = 0;
  for (const size_t bytes : pieces(shape, context)) sum += (bytes + 255) / 256 * 256;
  return sum;
}

size_t Batch::longest_piece(const Shape &shape, int context) {
  const std::vector<size_t> all = pieces(shape, context);
  return *std::max_element(all.begin(), all.end());
}

Batch::Batch(Model::Inside &model) : in(model) {
  const Shape &s = in.shape;
  const auto all_tokens = static_cast<size_t>(whole(std::min(kMost, in.context)));
  size_t at = 0;
  if (in.lending) {
    room = in.weights.memory;
    at = in.weights.store_start + in.weights.text_room.begin;
  } else {
    room = in.gpu.allocate(bytes_needed(s, in.context));
  }
  const std::vector<size_t> bytes = pieces(s, in.context);
  Place *const places[] = {&r, &x, &delta, &q, &k, &v, &out, &gates, &scores, &chosen, &ids, &half, &results,
                           &aside, &all, &tiles, &who, &begins, &items};
  for (size_t i = 0; i < bytes.size(); i++) {
    *places[i] = {room.id, at};
    ends.push_back(at + bytes[i]), at += (bytes[i] + 255) / 256 * 256;
  }
  most_begins = groups_for(s, all_tokens) * (all_tokens + 1);
  uses.resize(static_cast<size_t>(s.experts) + 1), named.resize(static_cast<size_t>(s.experts));
  found.resize(all_tokens);
  locations.resize(3 * (static_cast<size_t>(s.experts) + 1));
}

Step Batch::make(const std::string &name, std::vector<Constant> constants,
                 std::initializer_list<Place> places) {
  return in.make(name, std::move(constants), places);
}

void Batch::push(Step step, bool waits) {
  step.waits = waits;
  steps.push_back(step);
}

uint64_t Batch::submit() {
  in.last = in.gpu.submit(steps);
  steps.clear();
  return in.last;
}

void Batch::let_go() {
  if (!in.weights.store) return;
  if (for_cpu > 0) {
    for (const int e : cores->finished()) in.weights.store->leave(now_on_cpu, e);
  }
  while (!flights.empty() && in.gpu.done(flights.front().number)) {
    for (const int e : flights.front().experts) in.weights.store->leave(flights.front().layer, e);
    flights.pop_front();
  }
}

void Batch::wait(uint64_t number) {
  while (in.weights.store && !in.gpu.done(number)) let_go();
  in.gpu.wait(number);
  let_go();
}

// x*w for all tokens
void Batch::product(const Tensor &w, Place from, Place to, bool waits) {
  const int width = static_cast<int>(w.shape[0]), rows = static_cast<int>(w.shape[1]);
  if (width % 32 != 0 || rows % 32 != 0) throw std::runtime_error(w.name + ": an unusual size");
  // The GPU writes behind the end of a piece without a word.
  const size_t end = to.offset + static_cast<size_t>(whole(n)) * static_cast<size_t>(rows) * sizeof(float);
  if (end > *std::upper_bound(ends.begin(), ends.end(), to.offset)) {
    throw std::runtime_error(w.name + ": no room for its products");
  }
  const auto nsg = static_cast<int16_t>(rows % 128 == 0 ? 8 : rows % 64 == 0 ? 4 : 2);
  const int full = n / TILE, rest = n % TILE;
  for (const bool last : {false, true}) {
    const int count = last ? rest > 0 : full;
    if (count == 0) continue;
    const auto blocks = static_cast<int16_t>(last ? whole(rest) / kStep : 4);
    const Place its{all.memory, all.offset + (last ? static_cast<size_t>(full) * sizeof(Tile) : 0)};
    Step step = make(std::string("many") + suffix(w.format),
                     {{AS_NSG, nsg}, {AS_BLOCKS, blocks}, {AS_GLU, false}, {AS_LISTED, false}},
                     {in.weights.at(w), from, to, its, who, in.weights.start()});
    step.set_numbers(Many{width, rows, static_cast<int>(row_bytes(w.format, width)), UINT32_MAX});
    step.groups_x = groups(rows, nsg * 16), step.groups_y = static_cast<uint32_t>(count);
    step.threads = static_cast<uint32_t>(nsg * kSimd);
    step.group_memory = static_cast<uint32_t>((nsg / 2 * 32 + TILE) * 32) * sizeof(float);
    push(step, waits);
    waits = false;
  }
}

void Batch::norm(Place from, int tokens, Place g, Place to) {
  Step step = make("norm_many", {}, {from, g, to});
  step.set_numbers(Norms{in.shape.width, in.shape.eps});
  step.groups_x = static_cast<uint32_t>(tokens);
  push(step, true);
}

void Batch::add(Place to, Place what) {
  Step step = make("add_many", {}, {to, what});
  const int numbers = n * in.shape.width;
  step.set_numbers(numbers);
  step.groups_x = groups(numbers / 4, 1024), step.threads = 1024;
  push(step, true);
}

// How many heads a threadgroup calculates. All of them use the same key, and each simdgroup, which
// has 32 numbers of each head, needs as many of them as the others for the softmax. 0: impossible.
int16_t Batch::together(int shared_by, int head_width) {
  for (const int16_t heads : {int16_t{4}, int16_t{2}}) {
    if (shared_by % heads == 0 && heads % (head_width / 32) == 0) return heads;
  }
  return 0;
}

bool Batch::can(const Shape &s) {
  return s.experts % 32 == 0 && std::all_of(s.heads_kv.begin(), s.heads_kv.end(), [&](int kv) {
    return kv == 0 || together(s.heads / kv, s.head_width) > 0;
  });
}

void Batch::attention(int layer, Place g) {
  const Shape &s = in.shape;
  const std::string name = "blk." + std::to_string(layer) + ".";
  const int heads_kv = s.heads_kv[static_cast<size_t>(layer)], width = s.head_width;
  const Kept &kept = in.kept[static_cast<size_t>(layer)];
  const Place sum = of_chunk(r), input = of_chunk(x);
  norm(sum, n, g, input);
  product(in.file.tensor(name + "attn_q.weight"), input, q, true);
  product(in.file.tensor(name + "attn_k.weight"), input, k, false);
  product(in.file.tensor(name + "attn_v.weight"), input, v, false);
  if (s.gated) product(in.file.tensor(name + "attn_gate.weight"), input, gates, false);
  const AttendMany numbers{s.heads, s.heads / heads_kv, in.length + first, n, heads_kv * width,
                           1 / std::sqrt(static_cast<float>(width)), s.eps};
  const auto weights = [&](const char *which) {
    return s.qk_norm ? in.weights.at(in.file.tensor(name + which)) : x;
  };
  const auto turn = [&](int what, Place from, Place cache, Place gx) {
    Step step = make("turn_many_" + std::to_string(width),
                     {{AS_QK, s.qk_norm}, {AS_NEIGHBORS, s.neighbors}, {AS_WHAT, what}},
                     {from, cache, gx, in.turns});
    step.set_numbers(numbers);
    step.groups_x = static_cast<uint32_t>(what == 0 ? s.heads : heads_kv);
    step.groups_y = static_cast<uint32_t>(n);
    push(step, what == 0);
  };
  turn(0, q, kept.places[0], weights("attn_q_norm.weight"));
  turn(1, k, kept.places[0], weights("attn_k_norm.weight"));
  turn(2, v, kept.places[1], x);
  const int16_t blocks = together(s.heads / heads_kv, width);
  Step step = make("attend_many_" + std::to_string(width), {{AS_GATE, s.gated}, {AS_BLOCKS, blocks}},
                   {q, kept.places[0], kept.places[1], gates, out});
  step.set_numbers(numbers);
  step.groups_x = static_cast<uint32_t>(s.heads / blocks), step.groups_y = groups(n, 8);
  step.threads = static_cast<uint32_t>(width);  // a simdgroup for 32 numbers
  step.group_memory = static_cast<uint32_t>(blocks * (width / 32 * 8 * 32 + 64 + 8)) * sizeof(float);
  push(step, true);
  product(in.file.tensor(name + "attn_output.weight"), out, delta, true);
  add(sum, delta);
}

void Batch::convolution(int layer, Place g) {
  const std::string name = "blk." + std::to_string(layer) + ".shortconv.";
  const int width = in.shape.width;
  const Place state = in.kept[static_cast<size_t>(layer)].places[0];
  const Place sum = of_chunk(r), input = of_chunk(x);
  norm(sum, n, g, input);
  product(in.file.tensor(name + "in_proj.weight"), input, q, true);
  Step step = make("convolve_many", {}, {q, state, in.weights.at(in.file.tensor(name + "conv.weight")), out});
  step.set_numbers(std::array{width, in.length + first});
  step.groups_x = groups(width, kSimd), step.groups_y = static_cast<uint32_t>(n);
  push(step, true);
  const int start = in.length + first, last = std::min(n, KEPT_INPUTS);
  const auto keep = [&](int from, int to, bool waits) {
    if (from >= to) return;
    Step some = make("keep_inputs", {}, {q, state});
    some.set_numbers(std::array{width, start + from, from, 0});  // as int3 in Metal
    some.groups_x = groups(width, kSimd), some.groups_y = static_cast<uint32_t>(to - from);
    push(some, waits);
  };
  keep(n - last, n, true);
  for (int end = BLOCK - start % BLOCK; end - 2 < n - last; end += BLOCK) {
    keep(std::max(0, end - 2), std::min(end, n - last), false);
  }
  product(in.file.tensor(name + "out_proj.weight"), out, delta, false);
  add(sum, delta);
}

// Which experts does each token need?
void Batch::route(int layer) {
  const Shape &s = in.shape;
  const std::string name = "blk." + std::to_string(layer) + ".";
  product(in.file.tensor(name + "ffn_gate_inp.weight"), x, scores, true);
  const Place table = in.tables[static_cast<size_t>(layer - s.dense_layers)];
  const Place bias = s.softmax ? scores : in.weights.at(in.file.tensor(name + "exp_probs_b.bias"));
  Step pick = make("pick", {}, {scores, bias, table, chosen, ids});
  pick.set_numbers(Pick{s.experts, s.used, s.shared_expert, s.softmax, s.weight_scale});
  pick.groups_x = static_cast<uint32_t>(n);
  push(pick, true);
}

void Batch::count_uses() {
  const Shape &s = in.shape;
  const auto *names = reinterpret_cast<const int *>(room.data + ids.offset);
  const auto *weights = reinterpret_cast<const Chosen *>(room.data + chosen.offset);
  for (std::vector<Use> &each : uses) each.clear();
  for (std::vector<int> &each : named) each.clear();
  for (int t = 0; t < n; t++) {
    for (int c = 0; c < s.used; c++) {
      const int at = t * MOST_CHOSEN + c;
      const auto expert = static_cast<size_t>(names[at]);
      std::vector<int> &by = named.at(expert);
      if (!by.empty() && by.back() == t) {  // the lists would become too long for their memory
        throw std::runtime_error("the scores of the experts are no numbers; is the model broken?");
      }
      by.push_back(t);
      uses[expert].push_back({t, weights[at].weight});
    }
    if (s.shared_expert) uses.back().push_back({t, 1});
  }
}

// For tests: what the layer did for each token, in the same form as Model::trace.
void Batch::note(int layer) {
  const Shape &s = in.shape;
  const Kept &kept = in.kept[static_cast<size_t>(layer)];
  for (int t = 0; t < n; t++) {
    std::vector<char> &to = (*notes)[notes->size() - static_cast<size_t>(n - t)];
    const auto put = [&](const char *from, size_t bytes) { to.insert(to.end(), from, from + bytes); };
    if (layer >= s.dense_layers) {
      put(room.data + ids.offset + static_cast<size_t>(t) * MOST_CHOSEN * sizeof(int),
          static_cast<size_t>(s.used) * sizeof(int));
    }
    for (int i = 0; !kept.inputs && i < kept.count; i++) {
      put(in.work.data + kept.places[i].offset + static_cast<size_t>(in.length + t) * kept.bytes, kept.bytes);
    }
    if (kept.inputs) {
      const size_t width = static_cast<size_t>(s.width);
      put(reinterpret_cast<const char *>(&inputs[static_cast<size_t>(t) * width]), width * sizeof(float));
    }
  }
  inputs.clear();
}

// The products that a convolution keeps, before the next chunk overwrites them
void Batch::note_inputs() {
  wait(submit());
  const auto *from = reinterpret_cast<const float *>(room.data + q.offset);
  for (int t = 0; t < n; t++, from += 3 * in.shape.width) {
    for (int j = 0; j < in.shape.width; j++) inputs.push_back(from[j] * from[2 * in.shape.width + j]);
  }
}

// Lets the GPU calculate the experts from .. to - 1 for all tokens that need them.
void Batch::experts(size_t from, size_t to, const Matrices &m) {
  const Shape &s = in.shape;
  std::array<std::vector<Tile>, 4> sorted;  // by their size
  auto *list = reinterpret_cast<int *>(room.data + who.offset) + next_who;
  int entries = 0;
  for (size_t e = from; e < to; e++) {
    const int count = static_cast<int>(uses[e].size());
    for (int i = 0; i < count; i++) {
      const Use &use = uses[e][static_cast<size_t>(i)];
      list[entries + i] = use.token;
      found[static_cast<size_t>(use.token)].push_back({entries + i, use.weight});
    }
    for (int i = 0; i < count; i += TILE) {
      const int now = std::min(count - i, TILE);
      sorted[static_cast<size_t>(whole(now) / kStep - 1)].push_back(
          {m.places[3 * e], m.places[3 * e + 1], m.places[3 * e + 2], entries + i, now});
    }
    entries += whole(count);
  }
  const Place its{who.memory, who.offset + next_who * sizeof(int)};
  next_who += static_cast<size_t>(entries);

  const size_t first_tile = next_tile;
  for (const std::vector<Tile> &each : sorted) {
    std::copy(each.begin(), each.end(), reinterpret_cast<Tile *>(room.data + tiles.offset) + next_tile);
    next_tile += each.size();
  }
  const Place base = in.weights.start();
  for (const bool down : {false, true}) {
    size_t at = first_tile;
    bool waits = true;
    for (size_t i = 0; i < sorted.size(); i++) {
      if (sorted[i].empty()) continue;
      const Format format = down ? m.out : m.in;
      const int width = down ? m.hidden : s.width, rows = down ? s.width : m.hidden;
      const int nsg = down && rows % 128 == 0 ? 8 : 4;
      Step step = make(std::string("many") + suffix(format),
                       {{AS_NSG, static_cast<int16_t>(nsg)}, {AS_BLOCKS, static_cast<int16_t>(i + 1)},
                        {AS_GLU, !down}, {AS_LISTED, !down}},
                       {base, down ? half : x, down ? results : half,
                        {tiles.memory, tiles.offset + at * sizeof(Tile)}, its, in.weights.second_start()});
      step.set_numbers(Many{width, rows, static_cast<int>(row_bytes(format, width)), in.weights.second()});
      step.groups_x = groups(rows, down ? nsg * 16 : nsg * 8);
      step.groups_y = static_cast<uint32_t>(sorted[i].size());
      step.threads = static_cast<uint32_t>(nsg * kSimd);
      step.group_memory = static_cast<uint32_t>((nsg / 2 * 32 + TILE) * 32) * sizeof(float);
      push(step, waits);
      waits = false;
      at += sorted[i].size();
    }
  }

  // With other numbers behind its end, a kernel may count to a billion.
  if (next_begin + static_cast<size_t>(n) + 1 > most_begins) throw std::runtime_error("too many groups");
  auto *where = reinterpret_cast<int *>(room.data + begins.offset) + next_begin;
  auto *item = reinterpret_cast<Item *>(room.data + items.offset) + next_item;
  int count = 0;
  for (int t = 0; t < n; t++) {
    std::vector<Item> &its_items = found[static_cast<size_t>(t)];
    where[t] = count;
    std::copy(its_items.begin(), its_items.end(), item + count);
    count += static_cast<int>(its_items.size());
    its_items.clear();
  }
  where[n] = count;
  Step step = make("settle", {}, {r, results, {begins.memory, begins.offset + next_begin * 4},
                                  {items.memory, items.offset + next_item * sizeof(Item)}});
  step.set_numbers(s.width / 4);
  step.groups_x = groups(s.width, 1024), step.groups_y = static_cast<uint32_t>(n);
  push(step, true);
  next_begin += static_cast<size_t>(n) + 1, next_item += static_cast<size_t>(count);
}

// Whether the CPU calculates this expert. It always gets the same ones, because the two processors
// round in different ways, and spread over all numbers, because they come from the SSD in this order.
bool Batch::on_cpu(size_t e) const {
  const size_t all_experts = named.size();
  return e < all_experts && (e + 1) * for_cpu / all_experts > e * for_cpu / all_experts;
}

void Batch::give(size_t e, const uint32_t *places) {
  const auto at = [&](int i) { return in.weights.memory.data + static_cast<size_t>(places[i]) * UNIT; };
  cores->give({static_cast<int>(e), at(0), at(1), at(2), std::move(uses[e])});
  uses[e].clear();
}

void Batch::add_those_of_cpu() {
  while (!cores->wait(100)) let_go();
  let_go();
  add(r, aside);
}

void Batch::feed(int layer) {
  const Shape &s = in.shape;
  const std::string name = "blk." + std::to_string(layer) + ".";
  next_tile = next_who = next_begin = next_item = 0;
  if (layer < s.dense_layers) {  // one expert for all
    wait(submit());  // the lists of the layer before may still be in use
    if (notes) note(layer);
    const Tensor &gate = in.file.tensor(name + "ffn_gate.weight");
    const Tensor &down = in.file.tensor(name + "ffn_down.weight");
    in.put_places({&gate, &in.file.tensor(name + "ffn_up.weight"), &down}, 1, locations.data());
    for (int from = 0; from < n; from += kChunk) {
      uses[0].clear();
      for (int t = from; t < std::min(from + kChunk, n); t++) uses[0].push_back({t, 1});
      experts(0, 1, {gate.format, down.format, s.hidden, locations.data()});
    }
    return;
  }
  route(layer);
  wait(submit());
  count_uses();
  if (notes) note(layer);
  const auto l = static_cast<size_t>(layer - s.dense_layers);
  const Matrices m{in.file.tensor(name + "ffn_gate_exps.weight").format,
                   in.file.tensor(name + "ffn_down_exps.weight").format, s.expert_hidden,
                   reinterpret_cast<const uint32_t *>(in.work.data + in.tables[l].offset)};
  if (for_cpu > 0) {
    cores->begin({m.in, m.out, s.width, m.hidden}, reinterpret_cast<const float *>(room.data + x.offset),
                 reinterpret_cast<float *>(room.data + aside.offset), n);
  }
  if (in.weights.store) return feed_from_ssd(layer, m);
  for (size_t e = 0; e < named.size(); e++) {
    if (!uses[e].empty() && on_cpu(e)) give(e, m.places + 3 * e);
  }
  size_t from = 0;
  int entries = 0;
  for (size_t e = 0; e < uses.size(); e++) {
    const int more = whole(static_cast<int>(uses[e].size()));
    if (entries + more > kEntries) experts(from, e, m), from = e, entries = 0;
    entries += more;
  }
  experts(from, uses.size(), m);
  if (for_cpu > 0) submit(), add_those_of_cpu();
}

// The same with a store: a group of experts begins once all of them are there.
void Batch::feed_from_ssd(int layer, Matrices m) {
  Store &store = *in.weights.store;
  const int l = layer - in.shape.dense_layers;
  const auto count = static_cast<size_t>(in.shape.experts);
  store.begin(l, n, named);
  // With many tokens, nearly all experts of the next layer will have something to do.
  if (n >= kManyTokens && layer + 1 < in.shape.layers) store.expect(l + 1);
  if (in.shape.shared_expert) {  // it is always there, and its places are behind the others
    std::copy_n(m.places + 3 * count, 3, &locations[3 * count]);
  }
  m.places = locations.data();
  now_on_cpu = l;
  size_t from = 0;
  int entries = 0;
  std::vector<int> group;
  const auto send = [&](size_t to) {
    experts(from, to, m);
    flights.push_back({submit(), l, std::move(group)});
    group.clear(), from = to, entries = 0;
  };
  for (size_t e = 0; e < uses.size(); e++) {
    if (uses[e].empty()) continue;
    const bool to_cpu = on_cpu(e);
    const int more = to_cpu ? 0 : whole(static_cast<int>(uses[e].size()));
    if (entries + more > kEntries || group.size() == store.spares() / 2) send(e);
    entries += more;
    if (e == count) break;  // the shared one
    Store::Place place;
    while (!store.there(l, static_cast<int>(e), place)) let_go(), in.gpu.keep_awake();
    for (size_t i = 0; i < 3; i++) {
      locations[3 * e + i] = static_cast<uint32_t>((in.weights.store_start + place[i]) / UNIT);
    }
    if (to_cpu) {
      give(e, &locations[3 * e]);
    } else {
      group.push_back(static_cast<int>(e));
    }
  }
  send(uses.size());
  if (for_cpu > 0) add_those_of_cpu();
}

// How many experts of a layer the CPU calculates
size_t Batch::share_of_cpu() const {
  const double share = in.weights.cpu >= 0 ? in.weights.cpu : best_share(chip(), n);
  return static_cast<size_t>(std::llround(share * in.shape.experts));
}

void Batch::read(std::span<const int> tokens, std::vector<std::vector<char>> *traces) {
  notes = traces;
  const Shape &s = in.shape;
  n = static_cast<int>(tokens.size());
  if (n < 1 || n > kMost) throw std::runtime_error("too many tokens at once");
  if (n > in.context - in.length) throw std::runtime_error("the text is too long for the cache");
  for (const int token : tokens) {
    if (token < 0 || token >= s.words) throw std::runtime_error("no such token");
  }
  first = 0;
  for_cpu = s.experts > 0 ? share_of_cpu() : 0;
  if (for_cpu > 0 && !cores) {  // one core feeds the GPU
    cores = std::make_unique<Cores>(std::max(1, chip().fast_cores - 1));
  }
  in.doubtful = true;
  if (in.last > 0) in.gpu.wait(in.last);
  in.need(in.length + n);
  Store *const store = in.weights.store.get();
  if (store && in.weights.text_used) in.gpu.finish(), store->take_back(store->spare_part());
  if (in.lending) {
    store->take_back(in.weights.text_room);
    // The products take whole blocks of tokens. What the experts have left there may be no numbers.
    const size_t row = static_cast<size_t>(s.width) * sizeof(float);
    std::memset(room.data + x.offset + static_cast<size_t>(n) * row, 0, static_cast<size_t>(whole(n) - n) * row);
  }
  if (notes) notes->resize(notes->size() + tokens.size());
  auto *text = reinterpret_cast<int32_t *>(in.tokens.data) + in.length;
  std::copy(tokens.begin(), tokens.end(), text);
  auto *tile = reinterpret_cast<Tile *>(room.data + all.offset);
  for (int i = 0; i < n; i += TILE) tile[i / TILE] = {0, 0, 0, i, std::min(n - i, TILE)};

  const Tensor &embeddings = in.file.tensor("token_embd.weight");
  Step embed = make(std::string("embed_many") + suffix(embeddings.format), {},
                    {in.weights.at(embeddings),
                     {in.tokens.id, static_cast<size_t>(in.length) * sizeof(int32_t)}, r});
  embed.set_numbers(Many{s.width, s.words, static_cast<int>(row_bytes(embeddings.format, s.width)), 0});
  embed.groups_x = groups(s.width / 4, kSimd), embed.groups_y = static_cast<uint32_t>(n);
  push(embed, true);
  try {
    all_layers();
    if (store) wait(in.last);  // until it is ready for other steps
    if (store && in.weights.text_used) store->lend(store->spare_part());
    if (in.lending) store->lend(in.weights.text_room);
  } catch (...) {
    if (for_cpu > 0) cores->wait(), cores->finished();  // the store forgets these experts, too
    steps.clear(), flights.clear(), inputs.clear();
    if (store) store->stop();
    throw;
  }
}

void Batch::all_layers() {
  const Shape &s = in.shape;
  const int tokens = n;
  const Tensor &embeddings = in.file.tensor("token_embd.weight");
  const auto at = [&](const std::string &name) { return in.weights.at(in.file.tensor(name)); };
  for (int l = 0; l < s.layers; l++) {
    const std::string name = "blk." + std::to_string(l) + ".";
    const bool attends = s.heads_kv[static_cast<size_t>(l)] > 0;
    for (first = 0; first < tokens; first += kChunk) {
      n = std::min(tokens - first, kChunk);
      if (attends) {
        attention(l, at(name + "attn_norm.weight"));
      } else {
        convolution(l, at(name + "attn_norm.weight"));
        if (notes) note_inputs();
      }
    }
    first = 0, n = tokens;
    norm(r, n, at(name + "ffn_norm.weight"), x);
    feed(l);
  }
  const bool own = in.file.find("output.weight") != nullptr;
  const size_t skip = static_cast<size_t>(n - 1) * static_cast<size_t>(s.width) * sizeof(float);
  norm({r.memory, r.offset + skip}, 1,
       at(in.file.find("output_norm.weight") ? "output_norm.weight" : "token_embd_norm.weight"), x);
  push(in.product(own ? in.file.tensor("output.weight") : embeddings, x, false, nullptr, nullptr,
                  in.scores), true);
  submit();
  in.length += n, in.scored = true;
  in.inputs_from = std::max(in.inputs_from, in.length - KEPT_INPUTS);
}

}  // namespace rowhide
