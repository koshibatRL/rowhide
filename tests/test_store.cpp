// Compares a store with a file of random bytes that the test writes itself, and what it keeps with
// a second version of the rule that is as simple as possible.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "store.h"
#include "temporary.h"

namespace {

using rowhide::Experts;
using rowhide::Pending;
using rowhide::Reader;
using rowhide::Store;
using Names = std::vector<int>;

constexpr size_t kBlock = 4096;
constexpr int kExperts = 12, kLayers = 4;
constexpr char kGuard = 0x5a;

// In each layer some matrix is larger than a block, so that two experts in one slot always overlap.
constexpr std::array<size_t, 3> kBytes[kLayers] = {
    {4128, 5152, 4096}, {8224, 8224, 12320}, {4096, 4096, 4096 + 32}, {32, 64, 20000}};

std::string path = temporary("test_store");
std::vector<Experts> layers;
std::vector<char> truth;  // what is in the file

uint64_t offset_of(int layer, int expert, size_t m) {
  const Experts &file = layers[static_cast<size_t>(layer)];
  return file.offset[m] + static_cast<uint64_t>(expert) * file.bytes[m];
}

// Without its end, the file lacks a part of the last matrix of these experts of the last layer.
constexpr int kFirstCut = 9;
bool is_cut = false;

void cut(bool now) {
  is_cut = now;
  const auto end = static_cast<off_t>(offset_of(kLayers - 1, kFirstCut, 2) + 12345);
  if (now) {
    assert(truncate(path.c_str(), end) == 0);
    return;
  }
  const int file = open(path.c_str(), O_WRONLY);
  const size_t bytes = truth.size() - static_cast<size_t>(end);
  assert(pwrite(file, &truth[static_cast<size_t>(end)], bytes, end) ==
         static_cast<ssize_t>(bytes));
  close(file);
}

void make_file() {
  uint64_t at = 7 * 32;
  for (const auto &bytes : kBytes) {
    Experts file{{}, bytes};
    for (size_t m = 0; m < 3; m++) file.offset[m] = at, at += kExperts * bytes[m] + 5 * 32;
    layers.push_back(file);
  }
  std::mt19937_64 random(1);
  while (truth.size() < at) truth.push_back(static_cast<char>(random()));
  const int file = mkstemp(path.data());
  assert(file >= 0);
  std::signal(SIGABRT, [](int) { unlink(path.c_str()); });  // also if an assert fails
  assert(write(file, truth.data(), truth.size()) == static_cast<ssize_t>(truth.size()));
  assert(fsync(file) == 0);
  close(file);
}

bool refuses(const std::function<void()> &what) {
  try {
    what();
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

// Until a reader with one thread is done with all it got before.
void settle(Reader &one) {
  alignas(kBlock) char to[kBlock];
  Pending pending;
  one.read({0, 32, to}, pending, false);
  assert(Reader::wait(pending, 0));
}

// What the header says, with all scores computed anew in every step.
struct Rule {
  // Returns those that are missing.
  Names take(const Names &named) {
    step++;
    for (double &each : score) each *= std::exp2(-1 / half_life);
    for (const int each : named) score[each] += 1, last[each] = step;
    Names missing;
    for (const int each : named) {
      if (in.contains(each)) continue;
      missing.push_back(each);
      if (in.size() == slots) in.erase(lowest());
      in.insert(each);
    }
    return missing;
  }
  // Many steps at once: only in the end some have to go.
  void sweep(int steps, const std::vector<Names> &uses) {
    for (int i = 0; i < steps; i++) {
      step++;
      for (double &each : score) each *= std::exp2(-1 / half_life);
      for (int each = 0; each < kExperts; each++) {
        const Names &named = uses[static_cast<size_t>(each)];
        if (std::find(named.begin(), named.end(), i) == named.end()) continue;
        score[each] += 1, last[each] = step, in.insert(each);
      }
    }
    while (in.size() > slots) in.erase(lowest(false));
  }
  int lowest(bool spares_named = true) const {
    int best = -1;
    for (const int each : in) {  // smaller numbers first
      if (spares_named && last[each] == step) continue;
      if (best < 0 || score[each] < score[best] ||
          (score[each] == score[best] && last[each] < last[best])) {
        best = each;
      }
    }
    assert(best >= 0 && score[best] >= DBL_MIN);  // otherwise a double is too small for this
    return best;
  }
  size_t slots;
  double half_life;
  std::set<int> in = {};
  long step = 0;
  double score[kExperts] = {};
  long last[kExperts] = {};
};

// Memory for a store, between guards.
struct Arena {
  explicit Arena(const Store::Setup &setup)
      : bytes(Store::bytes_needed(layers, setup)), all((bytes / kBlock + 3) * kBlock),
        room(static_cast<char *>(std::aligned_alloc(kBlock, all)), std::free) {
    std::memset(room.get(), kGuard, all);
  }
  char *begin() const { return room.get() + kBlock; }
  void check_guards() const {
    const auto guard = [](char c) { return c == kGuard; };
    assert(std::all_of(room.get(), begin(), guard));
    assert(std::all_of(begin() + bytes, room.get() + all, guard));
  }
  bool holds(const Store::Place &place, int layer, int expert) const {
    for (size_t m = 0; m < 3; m++) {
      const char *const right = &truth[offset_of(layer, expert, m)];
      if (std::memcmp(begin() + place[m], right, kBytes[layer][m]) != 0) return false;
    }
    return true;
  }
  size_t bytes, all;
  std::unique_ptr<char, decltype(&std::free)> room;
};

// A store that is compared with the rule and the file in every step.
class Checked {
 public:
  Checked(Reader &reader, const Store::Setup &setup)
      : arena_(setup), store_(std::make_unique<Store>(reader, layers, setup, arena_.begin())),
        rules_(kLayers, Rule{static_cast<size_t>(setup.slots), setup.half_life}) {}
  ~Checked() {
    store_.reset();
    arena_.check_guards();
  }

  void take(int layer, const Names &named) {
    std::vector<Store::Place> places(named.size());
    store_->take(layer, named, places);
    asked_[layer] = rule(layer).take(named);
    taken_ += named.size(), missing_ += asked_[layer].size();
    check_counts();
    for (size_t i = 0; i < named.size(); i++) {
      Store::Place &known = places_[layer][named[i]];
      if (was_asked(layer, named[i])) known = places[i];
      assert(known == places[i]);
      for (size_t m = 0; m < 3; m++) {
        assert(known[m] % 32 == 0);
        assert(known[m] % kBlock == offset_of(layer, named[i], m) % kBlock);
      }
    }
    if (!asked_[layer].empty()) check_apart();
  }

  void wait(int layer, int spin_us) {
    const auto lost = [&](int each) {
      return is_cut && layer == kLayers - 1 && each >= kFirstCut;
    };
    const bool good = std::none_of(asked_[layer].begin(), asked_[layer].end(), lost);
    assert(store_->wait(layer, spin_us) == good);
    assert(store_->ready(layer));
    assert(store_->wait(layer, spin_us) == good);  // says the same again
    for (const int each : asked_[layer]) {
      if (lost(each)) rule(layer).in.erase(each);
    }
    asked_[layer].clear();
  }

  // Some layers one after the other, as a model reads a prompt: for each, the steps that name its
  // experts. Those that the GPU would still need leave as late as possible, or by chance.
  void sweep(const std::vector<std::pair<int, std::vector<Names>>> &all, int steps, bool ahead,
             std::mt19937_64 &random) {
    struct Used {
      int layer, expert;
      Store::Place place;
    };
    std::deque<Used> used;
    const auto leave = [&] {
      const Used first = used.front();
      assert(arena_.holds(first.place, first.layer, first.expert));  // nobody has written there
      store_->leave(first.layer, first.expert);
      used.pop_front();
    };
    for (size_t l = 0; l < all.size(); l++) {
      const auto &[layer, uses] = all[l];
      store_->begin(layer, steps, uses);
      if (used_by(uses) > 0) assert(refuses([&] { store_->begin(layer, steps, uses); }));
      if (ahead && l + 1 < all.size()) store_->expect(all[l + 1].first);
      taken_ += used_by(uses);
      rule(layer).sweep(steps, uses);
      for (int each = 0; each < kExperts; each++) {
        if (uses[static_cast<size_t>(each)].empty()) continue;
        Store::Place place;
        while (!store_->there(layer, each, place)) {
          if (!used.empty()) leave();
        }
        assert(arena_.holds(place, layer, each));
        used.push_back({layer, each, place});
        while (!used.empty() && random() % 4 == 0) leave();
      }
    }
    while (!used.empty()) leave();
    missing_ = store_->counts().missing;
    check_counts();
    arena_.check_guards();
    // The layers have kept the right ones: a step that names them misses none.
    for (const auto &each : all) {
      const Names kept(rule(each.first).in.begin(), rule(each.first).in.end());
      std::vector<Store::Place> places(kept.size());
      store_->take(each.first, kept, places);
      assert(store_->wait(each.first, 0));
      rule(each.first).take(kept), taken_ += kept.size();
      check_counts();
      for (size_t i = 0; i < kept.size(); i++) {
        assert(arena_.holds(places[i], each.first, kept[i]));
        places_[each.first][kept[i]] = places[i];
      }
    }
  }

  // Everything that should be there, also in layers that are still waiting for others.
  void check_bytes() {
    for (int layer = 0; layer < kLayers; layer++) {
      for (const int each : rule(layer).in) {
        if (!was_asked(layer, each)) assert(arena_.holds(places_[layer][each], layer, each));
      }
    }
    arena_.check_guards();
  }

  // None of these may change anything, which the next steps show.
  void check_refusals(int layer, int expert) {
    std::vector<Store::Place> places(kExperts + 1);
    const auto wrong = [&](int where, const Names &named, size_t count) {
      assert(refuses([&] { store_->take(where, named, std::span(places).first(count)); }));
    };
    const int other = (expert + 1) % kExperts;
    wrong(-1, {expert}, 1), wrong(kLayers, {expert}, 1);
    wrong(layer, {expert, -1}, 2), wrong(layer, {expert, kExperts}, 2);
    wrong(layer, {expert, other}, 1);
    Names many(rule(layer).slots + 1);
    wrong(layer, {expert, other, expert}, 3);
    for (size_t i = 0; i < many.size(); i++) many[i] = static_cast<int>(i);
    wrong(layer, many, many.size());
    assert(refuses([&] { store_->wait(-1, 0); }) && refuses([&] { store_->wait(kLayers, 0); }));
    if (!asked_[layer].empty()) wrong(layer, {expert}, 1);
    check_counts();
  }

 private:
  Rule &rule(int layer) { return rules_[static_cast<size_t>(layer)]; }
  static size_t used_by(const std::vector<Names> &uses) {
    return static_cast<size_t>(
        std::count_if(uses.begin(), uses.end(), [](const Names &each) { return !each.empty(); }));
  }
  bool was_asked(int layer, int expert) const {
    const Names &asked = asked_[layer];
    return std::find(asked.begin(), asked.end(), expert) != asked.end();
  }
  void check_counts() const {
    assert(store_->counts().taken == taken_ && store_->counts().missing == missing_);
  }
  // A new expert can only be apart from all others if the right one had to go.
  void check_apart() {
    std::vector<std::pair<size_t, size_t>> parts;
    for (int layer = 0; layer < kLayers; layer++) {
      for (const int each : rule(layer).in) {
        for (size_t m = 0; m < 3; m++) {
          const size_t from = places_[layer][each][m];
          parts.emplace_back(from, from + kBytes[layer][m]);
        }
      }
    }
    std::sort(parts.begin(), parts.end());
    for (size_t i = 1; i < parts.size(); i++) assert(parts[i - 1].second <= parts[i].first);
    assert(parts.back().second <= arena_.bytes);
  }

  Arena arena_;
  std::unique_ptr<Store> store_;
  std::vector<Rule> rules_;
  Store::Place places_[kLayers][kExperts] = {};
  Names asked_[kLayers];  // by the last take(), if nobody has waited for it
  uint64_t taken_ = 0, missing_ = 0;
};

// Some experts are needed more often than others, and after a while it is others.
Names random_names(std::mt19937_64 &random, size_t count, int phase) {
  Names named;
  while (named.size() < count) {
    const int each = (static_cast<int>(std::min(random() % kExperts, random() % kExperts)) +
                      phase) % kExperts;
    if (std::find(named.begin(), named.end(), each) == named.end()) named.push_back(each);
  }
  return named;
}

void test_random_steps() {
  std::mt19937_64 random(2);
  const struct { int slots; double half_life; int steps; } cases[] = {
      {5, 16, 6000}, {6, 1, 3000}, {7, 1e18, 3000}, {4, 3.7, 3000},
      {8, 200, 3000}, {1, 16, 500}, {kExperts, 16, 1000}};
  for (const auto &[slots, half_life, steps] : cases) {
    Reader reader(path, {4, 1 << 20});
    Checked checked(reader, {kExperts, slots, half_life});
    bool waits[kLayers] = {};
    for (int i = 0; i < steps; i++) {
      // the layers take turns in any order, and up to all of them wait at the same time
      const int layer = static_cast<int>(random() % kLayers);
      if (random() % 16 == 0) checked.check_refusals(layer, static_cast<int>(random() % kExperts));
      if (waits[layer]) {
        checked.wait(layer, random() % 2 == 0 ? 0 : 50);
      } else {
        if (layer == kLayers - 1 && random() % 32 == 0) cut(!is_cut);
        const size_t most = random() % 8 == 0 ? static_cast<size_t>(slots) : 3;
        const size_t count = std::min<size_t>(random() % (most + 1), static_cast<size_t>(slots));
        checked.take(layer, random_names(random, count, i / 1000));
      }
      waits[layer] = !waits[layer];
      checked.check_bytes();
    }
    for (int layer = 0; layer < kLayers; layer++) checked.wait(layer, 0);
    checked.check_bytes();
    if (is_cut) cut(false);
  }
}

std::vector<Names> random_uses(std::mt19937_64 &random, int steps, int phase) {
  std::vector<Names> uses(kExperts);
  const auto most = static_cast<size_t>(random() % 4);
  for (int i = 0; i < steps; i++) {
    for (const int each : random_names(random, most, phase)) {
      uses[static_cast<size_t>(each)].push_back(i);
    }
  }
  return uses;
}

// Sweeps of a few steps up to many, with and without reading ahead, and single steps in between
void test_sweeps() {
  std::mt19937_64 random(4);
  const struct { int slots, spares; } cases[] = {{3, 1}, {5, 2}, {1, 4}, {7, 12}, {kExperts, 1}};
  for (const auto &[slots, spares] : cases) {
    for (const bool ahead : {false, true}) {
      Reader reader(path, {4, 1 << 20});
      Checked checked(reader, {kExperts, slots, 16, spares});
      for (int i = 0; i < 400; i++) {
        const int steps = static_cast<int>(random() % 40) + 1;
        std::vector<std::pair<int, std::vector<Names>>> all;
        for (int layer = static_cast<int>(random() % 2); layer < kLayers; layer++) {
          all.emplace_back(layer, random_uses(random, steps, i / 50));
        }
        checked.sweep(all, steps, ahead, random);
        if (ahead) continue;  // the rule does not know what else has been read
        const int layer = static_cast<int>(random() % kLayers);
        checked.take(layer, random_names(random, random() % static_cast<size_t>(std::min(slots, 3) + 1), i / 50));
        checked.wait(layer, 0);
        checked.check_bytes();
      }
    }
  }
}

// A sweep that cannot read an expert, or that is stopped, leaves a store that still works.
void test_stop() {
  const Store::Setup setup{kExperts, 3, 16, 4};
  const Arena arena(setup);
  Reader reader(path, {2, 1 << 20});
  Store store(reader, layers, setup, arena.begin());
  std::vector<Names> uses(kExperts, Names{0});
  Store::Place place;
  const auto whole = [&] {
    for (const int layer : {0, kLayers - 1}) {
      store.begin(layer, 1, uses);
      for (int each = 0; each < kExperts; each++) {
        while (!store.there(layer, each, place)) {
        }
        assert(arena.holds(place, layer, each));
        store.leave(layer, each);
      }
    }
  };
  whole();
  for (const int until : {0, 2, 9}) {
    store.begin(0, 1, uses), store.expect(1);
    std::vector<Store::Place> places(1);
    for (const int layer : {0, 2}) {  // also one that is not swept
      assert(refuses([&] { store.take(layer, Names{1}, places); }));
      assert(refuses([&] { store.prepare(layer, Names{1}); }));
    }
    assert(refuses([&] { store.expect(0); }) && refuses([&] { store.leave(1, 0); }));
    for (int each = 0; each < until; each++) {
      assert(refuses([&] { store.leave(0, each); }));
      while (!store.there(0, each, place)) {
      }
      store.leave(0, each);
      assert(refuses([&] { store.leave(0, each); }));
    }
    store.stop();
    whole();
  }
  std::vector<Names> last(kExperts);
  last[kFirstCut] = last[kFirstCut + 1] = {0};
  std::vector<Names> others(kExperts);
  others[0] = others[1] = others[2] = {0, 1, 2};
  store.begin(kLayers - 1, 3, others);
  for (const int each : {0, 1, 2}) {
    while (!store.there(kLayers - 1, each, place)) {
    }
    store.leave(kLayers - 1, each);
  }
  cut(true);
  store.begin(kLayers - 1, 1, last);
  assert(refuses([&] {
    while (!store.there(kLayers - 1, kFirstCut, place)) {
    }
  }));
  store.stop();
  cut(false);
  whole();
  assert(refuses([&] { store.begin(0, 1, std::span(uses).first(3)); }));
  {  // the same with a slot for each, so that none needs a spare one
    const Store::Setup all{kExperts, kExperts, 16, 4};
    const Arena large(all);
    Store other(reader, layers, all, large.begin());
    for (const bool now : {true, false}) {
      cut(now);
      other.begin(kLayers - 1, 1, last);
      const auto get = [&] {
        while (!other.there(kLayers - 1, kFirstCut, place)) {
        }
      };
      if (now) {
        assert(refuses(get));
      } else {
        get();
        assert(large.holds(place, kLayers - 1, kFirstCut));
      }
      other.stop();
    }
  }
  Store without(reader, layers, {kExperts, 3}, arena.begin());
  assert(refuses([&] { without.begin(0, 1, uses); }));
}

// What a store reads ahead may turn out to be of no use. If it has not arrived when the sweep is
// over, or never will, it must not count as there.
void test_ahead() {
  std::mt19937_64 random(5);
  const struct { int slots, spares; } cases[] = {{kExperts, 2}, {3, 4}, {6, 12}};
  for (const auto &[slots, spares] : cases) {
    for (int i = 0; i < 300; i++) {
      const Store::Setup setup{kExperts, slots, 16, spares};
      const Arena arena(setup);
      Reader reader(path, {1, kBlock});  // slow
      Store store(reader, layers, setup, arena.begin());
      Store::Place place;
      const auto go = [&](int layer, const std::vector<Names> &uses, int next) {
        store.begin(layer, 1, uses);
        if (next >= 0) store.expect(next);
        for (int each = 0; each < kExperts; each++) {
          if (uses[static_cast<size_t>(each)].empty()) continue;
          while (!store.there(layer, each, place)) {
          }
          assert(arena.holds(place, layer, each));
          store.leave(layer, each);
        }
      };
      std::vector<Names> uses(kExperts);
      uses[random() % kFirstCut] = {0};
      if (i % 2 == 0) cut(true);
      go(0, uses, kLayers - 1);
      go(kLayers - 1, uses, -1);
      std::vector<Store::Place> places(1);
      for (int more = 0; more < 9; more++) {
        // at first those that the shorter file still has, as others may fail at the same time
        if (more == 3 && is_cut) cut(false);
        const Names named = {static_cast<int>(random() % (is_cut ? kFirstCut : kExperts))};
        store.take(kLayers - 1, named, places);
        assert(store.wait(kLayers - 1, 0));
        assert(arena.holds(places[0], kLayers - 1, named[0]));
      }
      arena.check_guards();
    }
  }
}

// The same while there is a slot for each expert. If the next one got a slot that the SSD still
// fills with another, the one that arrives last would stay.
void test_slots_in_use() {
  const Store::Setup setup{kExperts, kExperts, 16, 2};
  for (int i = 0; i < 300; i++) {
    const Arena arena(setup);
    Reader reader(path, {12, kBlock});  // so many that all reads begin at once
    Store store(reader, layers, setup, arena.begin());
    const int layer = kLayers - 1;
    const auto go = [&](int first) {
      std::vector<Names> uses(kExperts);
      for (int each = first; each < kExperts; each++) uses[static_cast<size_t>(each)] = {0};
      store.begin(layer, 1, uses);
      for (int each = first; each < kExperts; each++) {
        Store::Place place;
        while (!store.there(layer, each, place)) {
        }
        store.leave(layer, each);
      }
    };
    go(2);
    store.expect(layer);     // reads 0 and 1,
    go(kExperts - 1);        // which nobody needs,
    std::vector<Store::Place> places(1);
    store.take(layer, Names{1}, places);  // but then 1 may get the slot of 0
    assert(store.wait(layer, 0) && arena.holds(places[0], layer, 1));
  }
}

// The same with fewer slots than experts. All that the sweep needs are in spare ones, and have to get
// those of the layer when they are free, also if the SSD fills them last with what nobody needs.
void test_slots_that_come_late() {
  const Store::Setup setup{kExperts, 3, 16, kExperts};
  const int layer = kLayers - 1;
  std::vector<Names> uses(kExperts);
  const Names needed = {2, 3, kExperts - 1};
  for (const int each : needed) uses[static_cast<size_t>(each)] = {0};
  const Arena arena(setup);
  Reader reader(path, {12, kBlock, 12});
  for (int i = 0; i < 300; i++) {
    Store store(reader, layers, setup, arena.begin());
    Store::Place place;
    store.expect(layer);  // 0, 1 and 2 in the slots of the layer, and the others in spare ones
    store.begin(layer, 1, uses);
    for (const int each : needed) {
      while (!store.there(layer, each, place)) {
      }
      store.leave(layer, each);
    }
    for (const int each : needed) assert(store.has(layer, each, place) && arena.holds(place, layer, each));
  }
}

// Guesses that are right cost no second read, wrong ones never touch what a step needs or has, and
// a step finds a slot for each of its experts whatever has been guessed before.
void test_guesses() {
  std::mt19937_64 random(7);
  Reader reader(path, {4, 1 << 20}), one(path, {1, 1 << 20});
  uint64_t dropped = 0;
  for (const int slots : {1, 3, 4, 6, 9, kExperts}) {
    const Arena arena({kExperts, slots, 16, 3});  // with spares for the sweeps below
    Store store(reader, layers, {kExperts, slots}, arena.begin());
    Store::Place place;
    const auto held = [&](int layer) {
      std::set<int> all;
      for (int each = 0; each < kExperts; each++) {
        if (!store.has(layer, each, place)) continue;
        assert(arena.holds(place, layer, each));
        all.insert(each);
      }
      assert(all.size() <= static_cast<size_t>(slots));
      return all;
    };
    const auto arrive = [&](int layer, const Names &guess) {  // the good ones
      for (const int each : guess) {
        for (int i = 0; i < 1000000 && !store.has(layer, each, place); i++) usleep(5);
      }
    };
    uint64_t right = 0;
    for (int i = 0; i < 3000; i++) {
      const int layer = static_cast<int>(random() % kLayers);
      if (layer == kLayers - 1 && random() % 16 == 0) cut(!is_cut);
      const auto lost = [&](int each) { return is_cut && layer == kLayers - 1 && each >= kFirstCut; };
      const size_t used = random() % static_cast<size_t>(std::min(slots, 5)) + 1;
      const Names guess = random_names(random, used, i / 100);
      const bool whole = std::none_of(guess.begin(), guess.end(), lost);
      const bool quiet = whole && random() % 2 == 0;
      if (quiet) store.stop();  // waits for all guesses before
      const std::set<int> before = held(layer);
      const Store::Counts old = store.counts();
      store.prepare(layer, guess);
      const auto asked = static_cast<size_t>(store.counts().guessed - old.guessed);
      assert(store.counts().missing - old.missing == asked);
      assert(asked == 0 || asked + used <= static_cast<size_t>(slots));
      if (quiet) {
        Names read;
        for (const int each : guess) {
          if (!before.contains(each)) read.push_back(each);
        }
        assert(asked == std::min(read.size(), static_cast<size_t>(slots) - used));
        read.resize(asked);  // the first ones
        arrive(layer, read);
        const std::set<int> now = held(layer);
        for (const int each : read) assert(now.contains(each));
        for (const int each : guess) assert(!before.contains(each) || now.contains(each));
        assert(now.size() == std::min(before.size() + asked, static_cast<size_t>(slots)));
      }
      // the same ones, others, or more than were guessed
      const size_t most = static_cast<size_t>(slots);
      Names named = guess;
      if (random() % 3 == 0) named = random_names(random, random() % most + 1, i / 100);
      std::vector<Store::Place> places(named.size());
      const Store::Counts middle = store.counts();
      const std::set<int> known = held(layer);
      store.take(layer, named, places);
      if (named == guess) assert(store.counts().dropped == middle.dropped);  // no wrong ones
      if (store.counts().missing > middle.missing) {
        assert(refuses([&] { store.prepare(layer, guess); }));
      }
      if (quiet) {
        const auto news = std::count_if(named.begin(), named.end(),
                                        [&](int each) { return !known.contains(each); });
        assert(store.counts().missing - middle.missing == static_cast<uint64_t>(news));
      }
      const auto comes = [&](int each) { return known.contains(each) || !lost(each); };
      assert(store.wait(layer, 0) == std::all_of(named.begin(), named.end(), comes));
      for (size_t n = 0; n < named.size(); n++) {
        assert(store.has(layer, named[n], place) == comes(named[n]));
        if (comes(named[n])) assert(place == places[n] && arena.holds(place, layer, named[n]));
      }
      right += store.counts().right - middle.right;
      assert(store.counts().right - middle.right <= named.size());
      if (i % 50 == 0) arena.check_guards();
    }
    if (is_cut) cut(false);
    assert(slots == 1 ? right == 0 : right > (slots == kExperts ? 0 : 100));
    assert(store.counts().right == right && store.counts().guessed >= right);
    dropped += store.counts().dropped;
    // a sweep takes over what has been guessed, also what could not be read
    if (slots < 4) continue;
    for (int i = 0; i < 40; i++) {
      Store sweeping(one, layers, {kExperts, slots, 16, 3}, arena.begin());
      const int layer = kLayers - 1;
      const Names lost = {kFirstCut, kExperts - 1};
      cut(i % 4 == 0);
      sweeping.prepare(layer, i % 4 < 2 ? lost : random_names(random, 2, i));
      if (i % 4 < 2) settle(one);  // so that it has failed
      cut(false);
      if (i % 8 == 0) {  // a step asks for them again, else a sweep
        std::vector<Store::Place> places(2);
        sweeping.take(layer, lost, places);
        assert(sweeping.wait(layer, 0) && arena.holds(places[0], layer, lost[0]));
        continue;
      }
      const std::vector<Names> uses(kExperts, Names{0});
      sweeping.begin(layer, 1, uses);
      assert(refuses([&] { sweeping.prepare(layer, Names{1}); }));
      for (int each = 0; each < kExperts; each++) {
        const bool fails = refuses([&] {
          while (!sweeping.there(layer, each, place)) {
          }
        });
        assert(!fails && arena.holds(place, layer, each));
        sweeping.leave(layer, each);
      }
    }
  }
  assert(dropped > 0);  // several hundred usually, fewer if the computer is busy
}

// If what is only read ahead for a sweep fails, the sweep asks for it once more. Only if that fails,
// too, it is over.
void test_lost_ahead() {
  const int layer = kLayers - 1;
  const std::vector<Names> uses(kExperts, Names{0});
  Reader one(path, {1, 1 << 20});
  // the ones that get lost in slots of the layer, and in spare ones
  for (const Store::Setup setup : {Store::Setup{kExperts, kExperts, 16, 3}, {kExperts, 3, 16, kExperts}}) {
    const Arena arena(setup);
    for (const bool guessed : {true, false}) {
      for (const bool again : {true, false}) {
        Store store(one, layers, setup, arena.begin());
        cut(true);
        if (guessed) store.prepare(layer, Names{kFirstCut, kFirstCut + 1});
        if (!guessed) store.expect(layer);
        settle(one);
        const uint64_t failed = guessed ? store.counts().guessed : kExperts - kFirstCut;
        assert(failed > 0);
        if (again) cut(false);
        if (guessed) store.expect(layer);
        store.begin(layer, 1, uses);
        bool lost = false;
        for (int each = 0; each < kExperts && !lost; each++) {
          Store::Place place;
          const time_t start = time(nullptr);
          lost = refuses([&] {
            while (!store.there(layer, each, place)) assert(time(nullptr) < start + 20);
          });
          if (lost) break;
          assert(arena.holds(place, layer, each));
          store.leave(layer, each);
        }
        assert(lost != again);
        assert(!again || store.counts().missing == kExperts + failed);  // no others twice
        store.stop();
        if (!again) cut(false);
      }
    }
    arena.check_guards();
  }
}

// What a guess may push out, step by step.
void test_guess_examples() {
  Reader reader(path, {4, 1 << 20});
  const Arena arena({kExperts, 5});
  Store store(reader, layers, {kExperts, 5}, arena.begin());
  Store::Place place;
  std::vector<Store::Place> places(5);
  const auto take = [&](const Names &named) {
    store.take(0, named, std::span(places).first(named.size()));
    assert(store.wait(0, 0));
  };
  const auto there = [&](int each) {
    for (int i = 0; i < 2000 && !store.has(0, each, place); i++) usleep(50);
    return store.has(0, each, place);
  };
  take({0, 1, 2, 3, 4}), take({0, 1, 3, 4}), take({0, 1});  // 2 has the lowest score, then 3 and 4
  store.prepare(0, Names{2, 7});
  assert(there(7) && there(0) && there(1) && there(2) && there(4));  // not 2, which it names
  assert(!store.has(0, 3, place) && store.counts().guessed == 1);
  store.prepare(0, Names{-1, kExperts, 7, 7, 8, 8});  // nonsense, twice, and no room for as many
  assert(store.counts().guessed == 1);
  store.prepare(0, Names{8, 7, 8});
  assert(there(8) && store.counts().guessed == 2 && store.counts().right == 0);
  take({8, 7}), take({8, 7});
  assert(store.counts().right == 2 && store.counts().missing == 7);
  assert(refuses([&] { store.prepare(kLayers, Names{1}); }));
}

// Takes these steps, then a new expert. Then all of stay must still be there, but not gone.
void expect(int slots, double half_life, const std::vector<Names> &steps, int next, Names stay,
            int gone) {
  const Store::Setup setup{kExperts, slots, half_life};
  const Arena arena(setup);
  Reader reader(path, {4, 1 << 20});
  Store store(reader, layers, setup, arena.begin());
  std::vector<Store::Place> places(static_cast<size_t>(slots));
  const auto missing = [&](const Names &named) {
    const uint64_t before = store.counts().missing;
    store.take(0, named, std::span(places).first(named.size()));
    while (!store.ready(0)) {
    }
    for (size_t i = 0; i < named.size(); i++) assert(arena.holds(places[i], 0, named[i]));
    assert(store.wait(0, 0));
    return store.counts().missing - before;
  };
  for (const Names &named : steps) missing(named);
  assert(missing({next}) == 1 && missing(stay) == 0 && missing({gone}) == 1);
}

void test_examples() {
  expect(3, 16, {{5}, {3}, {7}}, 1, {3, 7}, 5);       // used longest ago
  expect(3, 16, {{5}, {5}, {3}, {7}}, 1, {5, 7}, 3);  // used less
  expect(3, 1, {{5}, {5}, {3}, {7}}, 1, {3, 7}, 5);   // a half and a quarter are less than one
  expect(3, 16, {{5, 3}, {7}}, 1, {5, 7}, 3);         // equal, so the smaller number
  expect(3, 1e18, {{5}, {3}, {7}}, 1, {3, 7}, 5);     // equal, so the one used longest ago
  expect(3, 1e-300, {{5}, {5}, {3}, {7}}, 1, {3, 7}, 5);  // only the last use counts
  // uses that were 1 and 0.5 half-lives before that of 3: 2^-1 + 2^-0.5 is more than one
  expect(3, 2, {{5}, {5}, {3}, {7}}, 1, {5, 7}, 3);
  // a use 41 half-lives before still makes a difference, and steps without names count too
  std::vector<Names> steps(42);
  steps.front() = {3}, steps.back() = {3, 5};
  expect(2, 1, steps, 1, {3}, 5);
  // the same long after both scores are too small for a double
  steps.assign(1'000'000, {7, 8});
  steps[0] = steps[1] = {5}, steps[2] = {3};
  expect(4, 16, steps, 1, {5, 7, 8}, 3);
}

// Almost all steps find everything in memory, so that a million of them does not take long. Those
// needed seldom come one at a time: if two came together, and before that only one of them some
// 850 steps ago, the scores would differ by the last bit of a double, and rounding would decide.
void test_a_million_steps() {
  std::mt19937_64 random(3);
  Reader reader(path, {4, 1 << 20});
  Checked checked(reader, {kExperts, 8, 16});
  for (int i = 0; i < 1'000'000; i++) {
    const auto often = static_cast<int>(random() % 5) + i / 5000;
    Names named = {often % kExperts, (often + 1) % kExperts};
    if (random() % 256 == 0) named = random_names(random, 1, i / 7000);
    checked.take(2, named);
    checked.wait(2, 0);
    if (i % 1000 == 0) checked.check_bytes();
  }
  checked.check_bytes();
}

// The only thread of the reader is busy when the store asks it, and still is when take() returns.
// Once the store is gone, all has arrived, but not what was asked for earlier without urgency.
void test_take_and_destructor() {
  for (int attempt = 0;; attempt++) {
    assert(attempt < 20);
    const Store::Setup setup{kExperts, 3};
    const Arena arena(setup);
    std::vector<char> room(truth.size()), late(truth.size());
    Pending pending, later;
    Reader reader(path, {1, kBlock});
    std::vector<Store::Place> places(6);
    bool busy = false;
    {
      Store store(reader, layers, setup, arena.begin());
      reader.read({0, room.size(), room.data()}, pending, true);
      reader.read({0, late.size(), late.data()}, later, false);
      store.take(1, Names{4, 11, 0}, std::span(places).first(3));
      store.take(3, Names{8, 2, 5}, std::span(places).last(3));
      busy = pending.left.load(std::memory_order_acquire) == 1;
    }
    busy = busy && later.left.load(std::memory_order_acquire) == 1;
    assert(arena.holds(places[0], 1, 4) && arena.holds(places[1], 1, 11));
    assert(arena.holds(places[2], 1, 0) && arena.holds(places[3], 3, 8));
    assert(arena.holds(places[4], 3, 2) && arena.holds(places[5], 3, 5));
    arena.check_guards();
    assert(Reader::wait(pending, 0) && room == truth && Reader::wait(later, 0) && late == truth);
    if (busy) return;
  }
}

// Empty slots get experts before anybody needs one. Steps and sweeps can begin at once, and what
// they do not need goes, if the SSD has not begun it.
void test_fill() {
  constexpr int kSlots = 5;
  int steps = 0, sweeps = 0;  // that came before the SSD had begun any of their layer
  const auto seen = [&] { return steps > 0 && sweeps > 0; };
  for (int round = 0; round < 24 || (round < 1000 && !seen()); round++) {
    const Store::Setup setup{kExperts, kSlots, 16, 3};
    const Arena arena(setup);
    Reader reader(path, {round % 2 == 0 ? 1 : 4, kBlock});
    std::vector<Store::Place> places(3);
    Store::Place place;
    {
      Store store(reader, layers, setup, arena.begin());
      store.fill();
      const uint64_t all = kSlots * kLayers;
      assert(store.counts().missing == all && store.counts().guessed == all);
      if (round % 8 < 2) {
        for (int layer = 0; layer < kLayers; layer++) {
          for (int each = 0; each < kSlots; each++) {
            while (!store.has(layer, each, place)) {
            }
            assert(arena.holds(place, layer, each));
          }
        }
        store.take(0, Names{4, 0, 2}, places);
        assert(store.wait(0, 0) && store.counts().missing == all && store.counts().right == 3);
        store.fill();  // there is no room
        assert(store.counts().missing == all);
      } else if (round % 8 < 4) {
        store.take(kLayers - 1, Names{1, 9, 3}, places);
        assert(store.wait(kLayers - 1, 0) && arena.holds(places[0], kLayers - 1, 1));
        assert(arena.holds(places[1], kLayers - 1, 9) && arena.holds(places[2], kLayers - 1, 3));
        assert(store.counts().right == 2 && store.counts().dropped <= kSlots - 2);
        steps += store.counts().dropped == kSlots - 2;
      } else if (round % 8 < 6) {
        std::vector<Names> uses(kExperts);
        uses[2] = uses[7] = uses[8] = {0};
        store.begin(kLayers - 1, 1, uses);
        for (const int each : {8, 2, 7}) {
          while (!store.there(kLayers - 1, each, place)) {
          }
          assert(arena.holds(place, kLayers - 1, each));
          store.leave(kLayers - 1, each);
        }
        assert(store.counts().dropped <= kSlots - 1);
        sweeps += store.counts().dropped == kSlots - 1;
      } else {  // others take the slots
        std::mt19937_64 random(static_cast<uint64_t>(round));
        for (int i = 0; i < 100; i++) {
          const int layer = i % kLayers;
          const Names named = random_names(random, 3, i);
          store.take(layer, named, places);
          assert(store.wait(layer, 0));
          for (size_t n = 0; n < named.size(); n++) assert(arena.holds(places[n], layer, named[n]));
        }
      }
    }
    arena.check_guards();
  }
  assert(seen());
}

// Layers whose experts are equally large share their slots: the one with the lowest score of all has
// to go. Three layers of one size and one of another, compared with a simple version of the rule.
void test_shared_slots() {
  constexpr int kSlots = 5, kShared[] = {0, 2, 3};
  std::vector<Experts> four(4);
  for (size_t l = 0; l < 4; l++) {
    four[l].bytes = l == 1 ? kBytes[1] : kBytes[0];
    for (size_t m = 0; m < 3; m++) four[l].offset[m] = 32 * (l * 1231 + m * 97);
  }
  std::mt19937_64 random(8);
  uint64_t moved = 0;
  for (const bool guesses : {false, true}) {
    const Store::Setup setup{kExperts, kSlots, 16, 4};
    const size_t bytes = Store::bytes_needed(four, setup), all = (bytes / kBlock + 3) * kBlock;
    const std::unique_ptr<char, decltype(&std::free)> room(
        static_cast<char *>(std::aligned_alloc(kBlock, all)), std::free);
    std::memset(room.get(), kGuard, all);
    char *const begin = room.get() + kBlock;
    Reader reader(path, {4, 1 << 20});
    Store store(reader, four, setup, begin);
    const auto holds = [&](const Store::Place &place, int layer, int each) {
      const Experts &file = four[static_cast<size_t>(layer)];
      for (size_t m = 0; m < 3; m++) {
        const char *const right = &truth[file.offset[m] + static_cast<uint64_t>(each) * file.bytes[m]];
        if (std::memcmp(begin + place[m], right, file.bytes[m]) != 0) return false;
      }
      return true;
    };
    std::vector<Rule> rules(4, Rule{kSlots, 16});
    // A use counts twice as much as one 16 steps before, in any layer. So these only grow.
    std::vector<std::array<double, kExperts>> score(4);
    const auto rank_of = [&](int layer, int each) {
      const auto l = static_cast<size_t>(layer);
      return std::tuple(score[l][static_cast<size_t>(each)], rules[l].last[each], each);
    };
    std::vector<Names> last(4);
    const auto lowest = [&](int layer) {  // the layer that loses one, and which
      std::pair<int, int> best(-1, -1);
      for (int other = 0; other < 4; other++) {
        Rule &rule = rules[static_cast<size_t>(other)];
        if (other != layer && ((other == 1) != (layer == 1) || rule.slots == 1)) continue;
        for (const int each : rule.in) {
          const Names &named = last[static_cast<size_t>(other)];
          if (std::find(named.begin(), named.end(), each) != named.end()) continue;
          if (best.first < 0 || rank_of(other, each) < rank_of(best.first, best.second)) best = {other, each};
        }
      }
      assert(best.first >= 0);
      return best;
    };
    std::vector<std::vector<Store::Place>> places(4);
    for (int i = 0; i < 20000; i++) {
      const int layer = i % 4;
      const auto l = static_cast<size_t>(layer);
      // some layers name the same ones again and again, others always new ones
      Names named = random_names(random, layer == 2 ? 3 : random() % kSlots, layer == 2 ? i / 40 : i / 2000);
      if (guesses && random() % 3 == 0) {
        const int next = static_cast<int>(random() % 4);
        if (next != layer) {
          store.prepare(next, random_names(random, 2, i / 40)), last[static_cast<size_t>(next)].clear();
        }
      }
      if (guesses && random() % 500 == 0) {
        std::vector<Names> uses = random_uses(random, 9, i / 40);
        store.stop();
        store.begin(layer, 9, uses);
        for (int each = 0; each < kExperts; each++) {
          Store::Place place;
          if (uses[static_cast<size_t>(each)].empty()) continue;
          while (!store.there(layer, each, place)) {
          }
          assert(holds(place, layer, each));
          store.leave(layer, each);
        }
        for (Names &each : last) each.clear();
      }
      places[l].resize(named.size());
      const uint64_t before = store.counts().missing;
      store.take(layer, named, places[l]);
      last[l] = named;
      if (!guesses) {
        Rule &rule = rules[l];
        rule.step++;
        for (const int each : named) {
          score[l][static_cast<size_t>(each)] += std::exp2(static_cast<double>(rule.step) / 16);
          rule.last[each] = rule.step;
        }
        uint64_t missing = 0;
        for (const int each : named) {
          if (rule.in.contains(each)) continue;
          missing++;
          if (rule.in.size() == rule.slots) {
            int other = 0;  // the first with an empty slot, unless that is its last one
            const auto has_room = [&] {
              const Rule &each = rules[static_cast<size_t>(other)];
              return (other == 1) == (layer == 1) && each.slots > 1 && each.in.size() < each.slots;
            };
            while (other < 4 && !has_room()) other++;
            int gone = -1;
            if (other == 4) std::tie(other, gone) = lowest(layer);
            Rule &loser = rules[static_cast<size_t>(other)];
            loser.in.erase(gone), loser.slots--, rule.slots++;
            moved += other != layer;
          }
          rule.in.insert(each);
        }
        assert(store.counts().missing - before == missing);
      }
      assert(store.wait(layer, 0));
      // what the last step of any layer named is still there, also while others get new ones
      for (size_t other = 0; other < 4; other++) {
        for (size_t n = 0; n < last[other].size(); n++) {
          assert(holds(places[other][n], static_cast<int>(other), last[other][n]));
        }
      }
      if (i % 16 > 0 && guesses) continue;
      size_t shared = 0;
      for (int other = 0; other < 4; other++) {
        size_t count = 0;
        for (int each = 0; each < kExperts; each++) {
          Store::Place place;
          const bool there = store.has(other, each, place);
          if (there) assert(holds(place, other, each));
          if (!guesses) assert(there == rules[static_cast<size_t>(other)].in.contains(each));
          count += there;
        }
        if (other == 1) assert(count <= kSlots);
        if (other != 1) shared += count;
      }
      assert(shared <= kSlots * std::size(kShared));
    }
    const auto guard = [](char c) { return c == kGuard; };
    store.stop();
    assert(std::all_of(room.get(), begin, guard) && std::all_of(begin + bytes, room.get() + all, guard));
  }
  assert(moved > 1000);
}

// Memory that belongs to somebody else, who lends it for a time. The store may only touch it then, and
// if it has to go, the experts with the lowest scores do.
void test_lent() {
  constexpr int kSlots = 3, kParts = 3;
  std::vector<Experts> four(4);
  for (size_t l = 0; l < 4; l++) {
    four[l].bytes = l == 1 ? kBytes[1] : kBytes[0];
    for (size_t m = 0; m < 3; m++) four[l].offset[m] = 32 * (l * 1231 + m * 97);
  }
  std::mt19937_64 random(11);
  size_t losses = 0;
  for (const bool guesses : {false, true}) {
    const Store::Setup setup{kExperts, kSlots, 16, 4};
    const size_t own = (Store::bytes_needed(four, setup) + kBlock - 1) / kBlock * kBlock;
    constexpr size_t kPart = 40 * kBlock;  // for up to 6 experts of the small kind
    const size_t all = own + kParts * (kPart + kBlock) + 2 * kBlock;
    const std::unique_ptr<char, decltype(&std::free)> room(
        static_cast<char *>(std::aligned_alloc(kBlock, all)), std::free);
    std::memset(room.get(), kGuard, all);
    char *const begin = room.get() + kBlock;
    Reader reader(path, {4, 1 << 20});
    auto store = std::make_unique<Store>(reader, four, setup, begin);
    struct Owned {
      Store::Part part;
      size_t kept;  // so many bytes from its beginning on belong to its owner now
      char now;     // what the owner has written there
    };
    std::vector<Owned> parts;
    for (size_t p = 0; p < kParts; p++) {
      const size_t from = own + p * (kPart + kBlock);
      parts.push_back({{from, from + kPart}, kPart, kGuard});
      store->add(parts.back().part);
    }
    store->add({0, 100});  // too small for anything
    const Store::Part spares = store->spare_part();
    assert(spares.end - spares.begin == 4 * (kBytes[1][0] + kBytes[1][1] + kBytes[1][2] + 3 * kBlock));
    store->add(spares);
    bool spares_lent = false;
    const auto check_owned = [&] {
      for (const Owned &each : parts) {
        const char *const from = begin + each.part.begin;
        assert(std::all_of(from, from + each.kept, [&](char c) { return c == each.now; }));
      }
    };
    const auto holds = [&](const Store::Place &place, int layer, int each) {
      const Experts &file = four[static_cast<size_t>(layer)];
      for (size_t m = 0; m < 3; m++) {
        const char *const right = &truth[file.offset[m] + static_cast<uint64_t>(each) * file.bytes[m]];
        if (std::memcmp(begin + place[m], right, file.bytes[m]) != 0) return false;
      }
      return true;
    };
    double score[4][kExperts] = {};
    long step[4] = {}, last_step[4][kExperts] = {};
    using Rank = std::tuple<double, long, int>;
    const auto rank_of = [&](int l, int each) { return Rank(score[l][each], last_step[l][each], each); };
    const auto there = [&] {  // checks all of them
      std::vector<std::pair<size_t, size_t>> used;
      std::vector<Names> found(4);
      for (int l = 0; l < 4; l++) {
        for (int each = 0; each < kExperts; each++) {
          Store::Place place;
          if (!store->has(l, each, place)) continue;
          assert(holds(place, l, each));
          found[static_cast<size_t>(l)].push_back(each);
          const auto &bytes = four[static_cast<size_t>(l)].bytes;
          for (size_t m = 0; m < 3; m++) used.emplace_back(place[m], place[m] + bytes[m]);
        }
      }
      std::sort(used.begin(), used.end());
      for (size_t i = 1; i < used.size(); i++) assert(used[i - 1].second <= used[i].first);
      return found;
    };
    const auto count_of = [](const std::vector<Names> &found, bool second) {
      return second ? found[1].size() : found[0].size() + found[2].size() + found[3].size();
    };
    // Each part has gone to the layers that had got the least so far: the second one is of its own kind.
    const auto slots_of = [&](bool second) {
      const auto &bytes = four[second ? 1 : 0].bytes;
      const size_t slot = bytes[0] + bytes[1] + bytes[2] + 3 * kBlock;
      size_t count = kSlots * (second ? 1 : 3);
      const auto lent = [&](const Store::Part &part) {
        for (size_t end = part.end; end - part.begin >= slot; end -= slot) {
          count += end - slot >= store->first_lent(part);
        }
      };
      for (size_t p = 0; p < kParts; p++) {
        if ((p == 1) == second) lent(parts[p].part);
      }
      if (second) lent(spares);
      return count;
    };
    const auto take_back = [&](const Store::Part &part) {
      const std::vector<Names> before = there();
      store->take_back(part);
      const std::vector<Names> after = there();
      for (const bool second : {false, true}) {
        std::vector<Rank> lost, kept;
        for (int l = 0; l < 4; l++) {
          if ((l == 1) != second) continue;
          const auto n = static_cast<size_t>(l);
          for (const int each : after[n]) {
            if (after[n].size() > 1) kept.push_back(rank_of(l, each));
            // or a guess that has arrived just now
            assert(guesses || std::find(before[n].begin(), before[n].end(), each) != before[n].end());
          }
          for (const int each : before[n]) {
            const bool stays = std::find(after[n].begin(), after[n].end(), each) != after[n].end();
            if (!stays) lost.push_back(rank_of(l, each));
          }
        }
        losses += lost.size();
        for (const size_t l : {size_t{0}, size_t{1}, size_t{2}, size_t{3}}) {
          assert(guesses || before[l].empty() || !after[l].empty());
        }
        if (guesses || lost.empty()) continue;
        // no more than have to, and the right ones
        assert(count_of(after, second) == slots_of(second));
        for (const Rank &gone : lost) {
          for (const Rank &stays : kept) assert(gone < stays);
        }
      }
    };
    for (int i = 0; i < 12000; i++) {
      const int layer = i % 4;
      if (random() % 12 == 0) {
        Owned &each = parts[random() % kParts];
        const size_t bytes = each.part.end - each.part.begin;
        if (random() % 2 == 0) {  // lends more
          const size_t from = random() % (each.kept + 1);
          store->lend({each.part.begin + from, each.part.end});
        } else {
          const size_t to = each.kept + random() % (bytes - each.kept + 1);
          take_back({each.part.begin, each.part.begin + to});
          assert(store->first_lent(each.part) >= each.part.begin + to);
        }
        each.kept = store->first_lent(each.part) - each.part.begin;
        each.now = static_cast<char>(random());
        std::memset(begin + each.part.begin, each.now, each.kept);
      }
      if (random() % 30 == 0) {
        if (spares_lent) {
          assert(refuses([&] { store->expect(0); }));
          assert(refuses([&] { store->begin(0, 1, std::vector<Names>(kExperts)); }));
          take_back(spares);
          assert(store->first_lent(spares) == spares.end);
          std::vector<Names> uses = random_uses(random, 9, i / 40);
          store->begin(layer, 9, uses);
          if (std::any_of(uses.begin(), uses.end(), [](const Names &names) { return !names.empty(); })) {
            assert(refuses([&] { store->lend(spares); }) && refuses([&] { store->take_back(spares); }));
          }
          for (int each = 0; each < kExperts; each++) {
            const Names &names = uses[static_cast<size_t>(each)];
            for (const int name : names) {
              score[layer][each] += std::exp2(static_cast<double>(step[layer] + 1 + name) / 16);
              last_step[layer][each] = step[layer] + 1 + name;
            }
            Store::Place place;
            if (names.empty()) continue;
            while (!store->there(layer, each, place)) {
            }
            assert(holds(place, layer, each));
            store->leave(layer, each);
          }
          step[layer] += 9;
        } else {
          store->lend(spares);
        }
        spares_lent = !spares_lent;
      }
      if (guesses && random() % 3 == 0) {
        const int next = static_cast<int>(random() % 4);
        if (next != layer) store->prepare(next, random_names(random, 2, i / 40));
      }
      const Names named = random_names(random, random() % (kSlots + 1), i / 700);
      Store::Place place;
      const auto missing = static_cast<uint64_t>(std::count_if(named.begin(), named.end(), [&](int each) {
        return !store->has(layer, each, place);
      }));
      const uint64_t before = store->counts().missing;
      std::vector<Store::Place> places(named.size());
      store->take(layer, named, places);
      if (!guesses) assert(store->counts().missing - before == missing);
      if (missing > 0 && !named.empty()) {
        assert(refuses([&] { store->take_back({0, all}); }));
      }
      step[layer]++;
      for (const int each : named) {
        score[layer][each] += std::exp2(static_cast<double>(step[layer]) / 16);
        last_step[layer][each] = step[layer];
      }
      assert(store->wait(layer, 0));
      for (size_t n = 0; n < named.size(); n++) assert(holds(places[n], layer, named[n]));
      check_owned();
    }
    // The destructor waits for the SSD, also where memory is lent.
    for (const Owned &each : parts) store->lend(each.part);
    for (int l = 0; l < 4; l++) store->prepare(l, random_names(random, kExperts / 2, l));
    store.reset();
    std::memset(begin, 1, all - 2 * kBlock);
    settle(reader);
    assert(std::all_of(begin, begin + all - 2 * kBlock, [](char c) { return c == 1; }));
  }
  assert(losses > 300);
}

// The same, with one part and one thing at a time
void test_lending_examples() {
  const Store::Setup setup{kExperts, 3, 16};
  const std::vector<Experts> two = {layers[0], layers[0]};  // they share six slots
  const size_t slot = kBytes[0][0] + kBytes[0][1] + kBytes[0][2] + 3 * kBlock;
  const size_t own = (Store::bytes_needed(two, setup) + kBlock - 1) / kBlock * kBlock, bytes = 5 * slot;
  const std::unique_ptr<char, decltype(&std::free)> room(
      static_cast<char *>(std::aligned_alloc(kBlock, own + 40 * kBlock)), std::free);
  char *const begin = room.get();
  Reader reader(path, {1, 1 << 20});
  Store store(reader, two, setup, begin);
  const Store::Part part{own, own + bytes};
  store.add(part);
  assert(store.first_lent(part) == part.end);

  // Only whole slots are lent.
  store.lend({part.begin, part.begin + slot - 1}), store.lend({part.begin + 1, part.begin + slot});
  store.lend({part.begin + slot + 1, part.begin + 3 * slot - 1});
  assert(store.first_lent(part) == part.end);
  store.lend({part.begin + slot, part.begin + 2 * slot});
  assert(store.first_lent(part) == part.begin + slot);
  store.take_back({part.begin + 2 * slot - 1, part.end});
  assert(store.first_lent(part) == part.end);

  // Guesses leave slots for a step of as many others. With the slots that are lent, there is room for them.
  const Names nine = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  store.prepare(0, nine);
  assert(store.counts().guessed == 0);
  store.lend(part);
  store.prepare(0, nine);
  const uint64_t guessed = store.counts().guessed;
  assert(guessed > 0);
  settle(reader);
  store.take_back(part);
  store.prepare(1, nine);
  assert(store.counts().guessed == guessed);

  // The memory comes back while the SSD writes there, and nobody writes there after that.
  std::mt19937_64 random(12);
  for (int i = 0; i < 400; i++) {
    store.lend(part);
    for (const int layer : {0, 1}) store.prepare(layer, random_names(random, 4, i));
    for (volatile uint64_t wait = random() % 20000; wait > 0;) wait = wait - 1;
    const Store::Counts before = store.counts();
    store.take_back(part);
    const Store::Counts after = store.counts();
    assert(before.missing - after.missing == after.dropped - before.dropped);
    assert(before.guessed - after.guessed == after.dropped - before.dropped);
    std::memset(begin + own, i % 100, bytes);
    settle(reader);
    assert(std::all_of(begin + own, begin + own + bytes, [&](char c) { return c == i % 100; }));
    // so that the next guesses need the SSD again
    for (const int layer : {0, 1}) {
      std::vector<Store::Place> places(3);
      const Names named = random_names(random, 3, i + 6);
      store.take(layer, named, places);
      assert(store.wait(layer, 0));
    }
  }
  assert(store.counts().dropped > 100);
}

// What happens rarely
void test_lending_corners() {
  const size_t slot = kBytes[0][0] + kBytes[0][1] + kBytes[0][2] + 3 * kBlock;
  const std::unique_ptr<char, decltype(&std::free)> room(
      static_cast<char *>(std::aligned_alloc(kBlock, 60 * kBlock)), std::free);
  char *const begin = room.get();
  Reader reader(path, {1, 1 << 20});
  const auto take = [](Store &store, int layer, const Names &named) {
    std::vector<Store::Place> places(named.size());
    store.take(layer, named, places);
    return store.wait(layer, 0);
  };
  const auto part_after = [&](const std::vector<Experts> &all, const Store::Setup &setup, size_t slots) {
    const size_t own = (Store::bytes_needed(all, setup) + kBlock - 1) / kBlock * kBlock;
    assert(own + slots * slot <= 60 * kBlock);
    return Store::Part{own, own + slots * slot};
  };
  const std::vector<Experts> two = {layers[0], layers[0]};
  Store::Place place;
  {
    // Layers with equally large experts get as many of the slots.
    const Store::Setup setup{kExperts, 2, 16};
    Store store(reader, two, setup, begin);
    const Store::Part part = part_after(two, setup, 4);
    store.add(part), store.lend(part), store.fill();
    settle(reader);
    for (const int layer : {0, 1}) {
      int there = 0;
      for (int each = 0; each < kExperts; each++) there += store.has(layer, each, place);
      assert(there == 4);
    }
  }
  {
    // The only expert of a layer stays, though others have higher scores.
    const Store::Setup setup{kExperts, 1, 16};
    Store store(reader, two, setup, begin);
    const Store::Part part = part_after(two, setup, 1);
    store.add(part), store.lend(part);
    assert(take(store, 0, {5}) && take(store, 0, {6}) && take(store, 1, {3}) && take(store, 1, {3}));
    assert(take(store, 1, {4}));
    assert(!store.has(0, 5, place) && store.has(0, 6, place) && place[0] >= part.begin);
    store.take_back(part);
    assert(store.has(0, 6, place) && place[0] < part.begin && store.has(1, 3, place) && !store.has(1, 4, place));
  }
  {
    // An expert moves to a slot that another one could not be read into.
    std::vector<Experts> one = {layers[0]};
    one[0].offset[2] = truth.size() - 8 * kBytes[0][2];  // the file ends before its expert 8
    const Store::Setup setup{kExperts, 2, 16};
    Store store(reader, one, setup, begin);
    const Store::Part part = part_after(one, setup, 1);
    store.add(part);
    assert(take(store, 0, {0, 1}));
    store.lend(part);
    assert(take(store, 0, {2}) && !take(store, 0, {8}));
    assert(store.has(0, 2, place) && place[0] >= part.begin);
    store.take_back(part);
    assert(store.has(0, 1, place) && store.has(0, 2, place) && place[0] < part.begin);
    assert(std::memcmp(begin + place[1], &truth[one[0].offset[1] + 2 * kBytes[0][1]], kBytes[0][1]) == 0);
  }
  // The end of a store waits for the SSD, also where memory is lent.
  for (int i = 0; i < 300; i++) {
    const Store::Setup setup{kExperts, 1, 16};
    const Store::Part part = part_after(two, setup, 6);
    {
      Store store(reader, two, setup, begin);
      store.add(part), store.lend(part), store.fill();
      for (volatile int wait = i * 100; wait > 0;) wait = wait - 1;
    }
    std::memset(begin, i % 100, part.end);
    settle(reader);
    assert(std::all_of(begin, begin + part.end, [&](char c) { return c == i % 100; }));
  }
  // Spare slots that the SSD still writes to, though the sweep needs nothing there, are not lent before
  // it has finished.
  const Store::Setup setup{kExperts, 2, 16, 6};
  Store store(reader, {layers[0]}, setup, begin);
  const Store::Part spares = store.spare_part();
  store.add(spares);
  std::mt19937_64 random(13);
  for (int i = 0; i < 1000; i++) {
    std::vector<Names> uses(kExperts);
    uses[random() % 4] = {0};
    store.expect(0);
    // Without a pause, the sweep begins before a thread has begun to read into a spare slot.
    for (volatile int wait = i * 10; wait > 0;) wait = wait - 1;
    store.begin(0, 1, uses);
    for (int each = 0; each < kExperts; each++) {
      if (uses[static_cast<size_t>(each)].empty()) continue;
      while (!store.there(0, each, place)) {
      }
      store.leave(0, each);
    }
    store.lend(spares), store.take_back(spares);
    std::memset(begin + spares.begin, i % 100, spares.end - spares.begin);
    settle(reader);
    assert(std::all_of(begin + spares.begin, begin + spares.end, [&](char c) { return c == i % 100; }));
  }
}

// What has been guessed for a layer waits for its step, whatever other layers need until then. But
// if they have nothing else left, it goes.
void test_guesses_wait() {
  std::vector<Experts> three(3);
  for (size_t l = 0; l < 3; l++) three[l] = {{32 * l, 9000 + 32 * l - 8, 20000}, kBytes[0]};
  Reader reader(path, {4, 1 << 20});
  const Store::Setup setup{kExperts, 4};
  const size_t blocks = Store::bytes_needed(three, setup) / kBlock + 1;
  const std::unique_ptr<char, decltype(&std::free)> room(
      static_cast<char *>(std::aligned_alloc(kBlock, blocks * kBlock)), std::free);
  Store store(reader, three, setup, room.get());
  std::vector<Store::Place> places(4);
  Store::Place place;
  const auto take = [&](int layer, const Names &named) {
    const uint64_t before = store.counts().missing;
    store.take(layer, named, std::span(places).first(named.size()));
    assert(store.wait(layer, 0));
    return store.counts().missing - before;
  };
  const auto count = [&](int layer) {
    int all = 0;
    for (int each = 0; each < kExperts; each++) all += store.has(layer, each, place);
    return all;
  };
  for (const int layer : {0, 1, 2}) assert(take(layer, {0, 1, 2, 3}) == 4);
  for (const int layer : {0, 1, 2}) assert(take(layer, {0}) == 0);
  const auto holds = [&](int layer, const Names &all) {
    return count(layer) == static_cast<int>(all.size()) &&
           std::all_of(all.begin(), all.end(), [&](int each) { return store.has(layer, each, place); });
  };
  store.prepare(1, Names{8, 9});  // in place of 1 of the first layer, and then of the second
  while (!store.has(1, 8, place) || !store.has(1, 9, place)) {
  }
  assert(holds(0, {0, 2, 3}) && holds(1, {0, 2, 3, 8, 9}) && holds(2, {0, 1, 2, 3}));
  // 8 and 9 have the lowest scores of all, but stay
  assert(take(2, {4, 5, 6, 7}) == 4 && take(2, {1, 2}) == 2);
  assert(holds(0, {0}) && holds(1, {0, 8, 9}) && holds(2, {0, 1, 2, 3, 4, 5, 6, 7}));
  assert(take(1, {8, 9}) == 0 && store.counts().right == 2);
  // One layer gets nearly all slots, and then guesses keep them.
  take(0, {0}), take(2, {0});
  for (int i = 0; i < 9; i++) take(1, {1, 2, 3, 4}), take(1, {5, 6, 7, 8}), take(1, {9, 10});
  store.prepare(1, Names{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  assert(count(1) == 10 && holds(0, {0}) && holds(2, {0}));
  assert(!refuses([&] { assert(take(2, {4, 5, 6, 7}) == 4); }));
  assert(holds(0, {0}) && holds(2, {4, 5, 6, 7}) && count(1) == 7);
}

// Slots of another layer that got empty are as good as its own.
void test_empty_slots() {
  std::vector<Experts> three(3);
  for (size_t l = 0; l < 3; l++) three[l] = {{32 * l, 9000 + 32 * l - 8, 20000}, kBytes[0]};
  three[2].offset[2] = truth.size() - 8 * kBytes[0][2];  // the file ends before its expert 8
  Reader reader(path, {4, 1 << 20});
  const Store::Setup setup{kExperts, 4};
  const size_t blocks = Store::bytes_needed(three, setup) / kBlock + 1;
  const std::unique_ptr<char, decltype(&std::free)> room(
      static_cast<char *>(std::aligned_alloc(kBlock, blocks * kBlock)), std::free);
  Store store(reader, three, setup, room.get());
  std::vector<Store::Place> places(4);
  const auto take = [&](int layer, const Names &named) {
    store.take(layer, named, std::span(places).first(named.size()));
    return store.wait(layer, 0);
  };
  assert(take(0, {0, 1, 2, 3}) && take(0, {0}) && take(1, {0, 1, 2, 3}) && take(1, {0, 1, 2}));
  for (int i = 0; i < 9; i++) assert(take(2, {0, 1, 2, 3}));
  // The last layer gets four more slots, which are empty in the end.
  assert(take(2, {4, 5, 6, 7}) && !take(2, {8, 9, 10, 11}) && take(2, {0, 1, 2, 3}));
  // The first one has only one left, and the second needs all of its three.
  const uint64_t before = store.counts().missing;
  assert(!refuses([&] { assert(take(0, {4, 5, 6, 7})); }));
  assert(store.counts().missing == before + 4);
  Store::Place place;
  for (const int each : {4, 5, 6, 7}) assert(store.has(0, each, place));
  for (const int each : {0, 1, 2}) assert(store.has(1, each, place));
  for (const int each : {0, 1, 2, 3}) assert(store.has(2, each, place));
}

// The SSD has not begun with wrong guesses when the layer takes others. They leave empty slots, some of
// them from the next layer, which needs that many.
void test_dropped_guesses() {
  std::vector<Experts> two(2);
  for (size_t l = 0; l < 2; l++) two[l] = {{32 * l, 9000 + 32 * l - 8, 20000}, kBytes[0]};
  constexpr size_t kBusy = 64;
  const Store::Setup setup{kExperts, 4};
  const size_t blocks = Store::bytes_needed(two, setup) / kBlock + 1;
  const std::unique_ptr<char, decltype(&std::free)> room(
      static_cast<char *>(std::aligned_alloc(kBlock, blocks * kBlock)), std::free);
  const std::unique_ptr<char, decltype(&std::free)> other(
      static_cast<char *>(std::aligned_alloc(kBlock, 1 << 20)), std::free);
  assert(truth.size() <= 1 << 20);
  int dropped = 0, all_busy = 0;
  for (int i = 0; i < 40; i++) {
    Reader reader(path, {1, 1 << 20});
    Store store(reader, two, setup, room.get());
    std::vector<Store::Place> places(4);
    store.fill();
    settle(reader);
    Pending busy;
    for (size_t n = 0; n < kBusy; n++) reader.read({0, truth.size() / 32 * 32, other.get()}, busy, false);
    if (i % 2 == 0) {  // guesses for the next layer in all slots but one: the first one waits for them
      const uint64_t before = store.counts().guessed;
      for (int each = 4; each < kExperts; each++) store.prepare(1, Names{each});
      const uint64_t after = store.counts().guessed - before;
      // As many as a step of two needs stay free, whichever layers have the others.
      store.prepare(0, Names{10, 11});
      if (busy.left.load() > 0) assert(after == 7 && store.counts().guessed - before == 7), all_busy++;
      assert(!refuses([&] { store.take(0, Names{4, 5, 6, 7}, places); }) && store.wait(0, 0));
      assert(Reader::wait(busy, 0));
      continue;
    }
    store.prepare(0, Names{8, 9, 10});
    store.take(0, Names{2, 3, 4, 5}, places);
    dropped += store.counts().dropped == 3;
    assert(store.wait(0, 0));
    assert(!refuses([&] { store.take(1, Names{4, 5, 6, 7}, places); }) && store.wait(1, 0));
    Store::Place place;
    for (const int each : {4, 5, 6, 7}) assert(store.has(1, each, place));
    assert(Reader::wait(busy, 0));
  }
  assert(dropped > 0 && all_busy > 0);
  // A guess that another layer has pushed out was not right, even if the layer needs it later.
  Reader reader(path, {1, 1 << 20});
  Store store(reader, two, setup, room.get());
  std::vector<Store::Place> places(4);
  store.fill();
  settle(reader);
  store.take(0, Names{8, 9, 10, 11}, places);  // in place of 0 and 1 of both
  assert(store.wait(0, 0));
  store.take(1, Names{0, 1, 2}, std::span(places).first(3));
  assert(store.wait(1, 0) && store.counts().right == 1);
}

// After a sweep that only one of two layers has begun, equal uses count the same in both.
void test_stopped_steps() {
  std::vector<Experts> two(2);
  for (size_t l = 0; l < 2; l++) two[l] = {{32 * l, 9000 + 32 * l - 8, 20000}, kBytes[0]};
  Reader reader(path, {4, 1 << 20});
  const Store::Setup setup{kExperts, 4, 16, 1};
  const size_t blocks = Store::bytes_needed(two, setup) / kBlock + 1;
  const std::unique_ptr<char, decltype(&std::free)> room(
      static_cast<char *>(std::aligned_alloc(kBlock, blocks * kBlock)), std::free);
  for (const int first : {0, 1}) {
    Store store(reader, two, setup, room.get());
    std::vector<Store::Place> places(4);
    const auto take = [&](int layer, const Names &named) {
      store.take(layer, named, std::span(places).first(named.size()));
      assert(store.wait(layer, 0));
    };
    store.begin(first, 64, std::vector<Names>(kExperts));
    store.stop();
    take(0, {0, 1, 2, 3}), take(1, {0, 1, 2, 3}), take(0, {0}), take(1, {0});
    take(0, {4}), take(0, {5});  // in place of 1 of the first layer, and then of the second
    Store::Place place;
    for (const int layer : {0, 1}) assert(!store.has(layer, 1, place) && store.has(layer, 2, place));
  }
}

void test_setups() {
  Reader reader(path, {1, 1 << 20});
  const Arena arena({kExperts, kExperts});
  const auto wrong = [&](const std::vector<Experts> &files, const Store::Setup &setup) {
    return refuses([&] { Store::bytes_needed(files, setup); }) &&
           refuses([&] { const Store store(reader, files, setup, arena.begin()); });
  };
  assert(!wrong(layers, {kExperts, 1}) && !wrong(layers, {kExperts, kExperts}));
  assert(wrong(layers, {kExperts, 0}) && wrong(layers, {kExperts, -1}));
  assert(wrong(layers, {kExperts, kExperts + 1}) && wrong(layers, {0, 0}));
  assert(wrong(layers, {-2, -3}));
  assert(wrong(layers, {kExperts, 4, 0}) && wrong(layers, {kExperts, 4, -16}));
  assert(wrong(layers, {kExperts, 4, std::numeric_limits<double>::quiet_NaN()}));
  assert(wrong({{{0, 32, 64}, {32, 48, 32}}}, {kExperts, 4}));
  assert(wrong({{{0, 40, 64}, {32, 32, 32}}}, {kExperts, 4}));
  assert(wrong({{{0, 32, 64}, {32, 32, 0}}}, {kExperts, 4}));
  for (char *const memory : {static_cast<char *>(nullptr), arena.begin() + 32}) {
    assert(refuses([&] { const Store store(reader, layers, {kExperts, 4}, memory); }));
  }
  Store store(reader, layers, {kExperts, 4}, arena.begin());
  assert(store.wait(0, 0));  // nobody has taken anything yet
  store.take(0, {}, {});
  assert(store.wait(0, 0) && store.counts().taken == 0 && store.counts().missing == 0);
}

}  // namespace

int main() {
  make_file();
  test_setups();
  test_fill();
  test_examples();
  test_guess_examples();
  test_guesses();
  test_lost_ahead();
  test_sweeps();
  test_stop();
  test_ahead();
  test_slots_in_use();
  test_slots_that_come_late();
  test_shared_slots();
  test_lent();
  test_lending_examples();
  test_lending_corners();
  test_guesses_wait();
  test_empty_slots();
  test_dropped_guesses();
  test_stopped_steps();
  test_random_steps();
  test_a_million_steps();
  test_take_and_destructor();
  unlink(path.c_str());
  puts("store: ok");
}
