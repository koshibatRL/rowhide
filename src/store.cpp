#include "store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <tuple>

namespace rowhide {
namespace {

// The reader needs no copy only if a matrix lies as far into a block of memory as into one of the
// file. That differs between the experts that share a slot, so each matrix has a block to spare.
constexpr size_t kBlock = 4096;

size_t slot_bytes(const Experts &file) {
  size_t sum = 0;
  for (const size_t bytes : file.bytes) sum += bytes + kBlock;
  return sum;
}

void check(const std::vector<Experts> &layers, const Store::Setup &setup) {
  if (setup.slots < 1 || setup.slots > setup.experts) {
    throw std::runtime_error("a store needs slots, but not more than there are experts");
  }
  if (!(setup.half_life > 0)) throw std::runtime_error("a half-life has to be above zero");
  if (setup.spares < 0) throw std::runtime_error("a store cannot lack spare slots");
  for (const Experts &file : layers) {
    for (size_t m = 0; m < 3; m++) {
      if (file.bytes[m] == 0 || file.bytes[m] % 32 != 0 || file.offset[m] % 32 != 0) {
        throw std::runtime_error("the matrices of the experts have to be multiples of 32 bytes");
      }
    }
  }
}

}  // namespace

struct Store::Work {
  // The score is part * 2^(power - step / half_life). All scores fade alike, so power and part
  // are enough to compare them, and stay as they are while nobody names the expert. A double
  // alone would overflow after some thousand steps.
  struct Expert {
    int slot = -1;      // of the layer
    int spare = -1;     // or one of these, only during a sweep
    uint64_t call = 0;  // the last one that named it, even if that one threw
    uint64_t step = 0;  // the last one that named it
    int64_t power = 0;
    double part = 0;    // at least a half and below one
    bool guessed = false;  // by prepare(), and since then no take() has named it
  };
  struct Slot {
    int expert = -1;
    Pending pending;
    int layer = -1;  // of a spare one
    bool quiet() const { return pending.left.load(std::memory_order_acquire) == 0; }
    bool open() const { return expert < 0 && quiet(); }
    bool good() const { return expert >= 0 && quiet() && !pending.failed.load(std::memory_order_relaxed); }
    bool lost() const { return quiet() && pending.failed.load(std::memory_order_relaxed); }
  };
  // What a layer has to do in a sweep
  struct Sweep {
    bool begun = false;
    int next = 0;  // the first expert that nobody has looked at
    int open = 0;  // experts that have not left
    std::vector<char> needed, keep, in_use;
  };
  struct Layer {
    Experts file;
    size_t begin;  // of its slots in the memory
    uint64_t step = 0;
    std::vector<Expert> experts;
    std::vector<Slot> slots;
    std::vector<int> asked;  // slots that the reader fills since the last take()
    bool failed = false;     // one of these
    Sweep sweep;
  };

  Layer &layer(int number);
  // Or that of the expert that has to go. -1 if the reader writes into all that could be.
  int free_slot(const Layer &layer) const;
  static void use(Expert &expert, uint64_t step, double half_life);  // the score, one step more
  static auto rank(const Layer &layer, int number) {
    const Expert &expert = layer.experts[static_cast<size_t>(number)];
    return std::tuple(expert.power, expert.part, expert.step, number);
  }
  // Where the matrices of an expert would be in a slot that begins there
  static Place places(const Experts &file, size_t slot, int expert);
  void fetch(const Layer &layer, int expert, size_t slot, Pending &pending, bool urgent);
  void put(Layer &layer, int expert, int slot, bool urgent);  // reads it, not the one that is there
  bool swept(int number) const { return std::find(sweeps.begin(), sweeps.end(), number) != sweeps.end(); }
  void read_on();                        // of the sweep, what there is room for
  void release(Layer &layer, int expert);  // its slot
  void hurry(const Layer &layer, int expert);  // somebody waits for it now, if it is on its way
  // Moves experts to keep from spare slots into those of the layer. Returns how many still wait.
  int settle(Layer &layer);
  bool make_room(Layer &layer);
  void finish(int number);  // the sweep of a layer

  Reader &reader;
  char *memory;
  double half_life;
  std::vector<Layer> layers;
  uint64_t call = 0;
  Counts counts;
  size_t spare_begin = 0, spare_bytes = 0;  // of the first one, and of each
  std::vector<Slot> spares;
  std::deque<int> sweeps;  // layers, in their order
};

Store::Work::Layer &Store::Work::layer(int number) {
  if (number < 0 || static_cast<size_t>(number) >= layers.size()) {
    throw std::runtime_error("the store has no layer " + std::to_string(number));
  }
  return layers[static_cast<size_t>(number)];
}

int Store::Work::free_slot(const Layer &layer) const {
  int best = -1, lowest = -1;
  for (size_t i = 0; i < layer.slots.size(); i++) {
    const int number = layer.slots[i].expert;
    if (layer.slots[i].open()) return static_cast<int>(i);
    if (number < 0) continue;
    if (layer.experts[static_cast<size_t>(number)].call == call) continue;
    if (!layer.slots[i].quiet()) continue;  // the reader still writes into it, after a wrong guess
    if (best < 0 || rank(layer, number) < rank(layer, lowest)) {
      best = static_cast<int>(i), lowest = number;
    }
  }
  return best;
}

void Store::Work::use(Expert &expert, uint64_t step, double half_life) {
  const auto now = static_cast<double>(step);
  const double rest = std::fmod(now, half_life);  // exact, unlike now / half_life
  const auto power = static_cast<int64_t>(std::round((now - rest) / half_life));
  const double sum = std::exp2(rest / half_life) + std::scalbln(expert.part, expert.power - power);
  int up = 0;
  expert.part = std::frexp(sum, &up);
  expert.power = power + up;
  expert.step = step;
}

Store::Place Store::Work::places(const Experts &file, size_t slot, int expert) {
  Place place;
  for (size_t m = 0; m < 3; m++) {
    const uint64_t offset = file.offset[m] + static_cast<uint64_t>(expert) * file.bytes[m];
    place[m] = slot + (offset - slot) % kBlock;
    slot += file.bytes[m] + kBlock;
  }
  return place;
}

void Store::Work::fetch(const Layer &layer, int expert, size_t slot, Pending &pending, bool urgent) {
  counts.missing++;
  pending.failed.store(false, std::memory_order_relaxed);
  const Place place = places(layer.file, slot, expert);
  for (size_t m = 0; m < 3; m++) {
    const uint64_t offset = layer.file.offset[m] + static_cast<uint64_t>(expert) * layer.file.bytes[m];
    reader.read({offset, layer.file.bytes[m], memory + place[m]}, pending, urgent);
  }
}

void Store::Work::put(Layer &layer, int expert, int index, bool urgent) {
  Slot &slot = layer.slots[static_cast<size_t>(index)];
  if (slot.expert >= 0) {
    Expert &old = layer.experts[static_cast<size_t>(slot.expert)];
    old.slot = -1, old.guessed = false;
  }
  slot.expert = expert;
  layer.experts[static_cast<size_t>(expert)].slot = index;
  fetch(layer, expert, layer.begin + static_cast<size_t>(index) * slot_bytes(layer.file), slot.pending, urgent);
}

size_t Store::bytes_needed(const std::vector<Experts> &layers, const Setup &setup) {
  check(layers, setup);
  size_t sum = 0;
  size_t largest = 0;
  for (const Experts &file : layers) {
    sum += static_cast<size_t>(setup.slots) * slot_bytes(file);
    largest = std::max(largest, slot_bytes(file));
  }
  return sum + static_cast<size_t>(setup.spares) * largest;
}

Store::Store(Reader &reader, const std::vector<Experts> &layers, const Setup &setup,
             char *memory) {
  check(layers, setup);
  if (memory == nullptr || reinterpret_cast<uintptr_t>(memory) % kBlock != 0) {
    throw std::runtime_error("the memory of a store has to begin at a multiple of 4096");
  }
  // With a shorter half-life than this the last use alone decides, as it does with this one.
  const double half_life = std::max(setup.half_life, 1.0 / 1024);
  work_.reset(new Work{reader, memory, half_life, {}, 0, {}, 0, 0,
                       std::vector<Work::Slot>(static_cast<size_t>(setup.spares)), {}});
  size_t begin = 0;
  for (const Experts &file : layers) {
    const auto slots = static_cast<size_t>(setup.slots);
    work_->layers.push_back({file, begin, 0,
                             std::vector<Work::Expert>(static_cast<size_t>(setup.experts)),
                             std::vector<Work::Slot>(slots), {}, false, {}});
    begin += slots * slot_bytes(file);
    work_->spare_bytes = std::max(work_->spare_bytes, slot_bytes(file));
  }
  work_->spare_begin = begin;
}

Store::~Store() {
  const auto end = [&](Work::Slot &slot) {
    if (!slot.quiet()) work_->reader.drop(slot.pending);
  };
  // first all that need not come, so that the others do not have to wait for them
  for (Work::Layer &layer : work_->layers) std::for_each(layer.slots.begin(), layer.slots.end(), end);
  std::for_each(work_->spares.begin(), work_->spares.end(), end);
  for (Work::Layer &layer : work_->layers) {
    for (Work::Slot &slot : layer.slots) Reader::wait(slot.pending, 0);
  }
  for (Work::Slot &slot : work_->spares) Reader::wait(slot.pending, 0);
}

void Store::fill() {
  for (Work::Layer &layer : work_->layers) {
    for (size_t i = 0; i < layer.slots.size(); i++) {
      if (!layer.slots[i].open() || layer.experts[i].slot >= 0) continue;
      work_->put(layer, static_cast<int>(i), static_cast<int>(i), false);
      layer.experts[i].guessed = true;
      work_->counts.guessed++;
    }
  }
}

bool Store::has(int number, int each, Place &place) const {
  const Work::Layer &layer = work_->layer(number);
  const int slot = layer.experts.at(static_cast<size_t>(each)).slot;
  if (slot < 0 || !layer.slots[static_cast<size_t>(slot)].good()) return false;
  place = Work::places(layer.file, layer.begin + static_cast<size_t>(slot) * slot_bytes(layer.file), each);
  return true;
}

void Store::prepare(int number, std::span<const int> experts) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  if (!layer.asked.empty() || work.swept(number)) {
    throw std::runtime_error("a step has to wait for the one before");
  }
  const auto on_the_way = [](const Work::Slot &slot) { return !slot.quiet(); };
  auto busy = static_cast<size_t>(std::count_if(layer.slots.begin(), layer.slots.end(), on_the_way));
  work.call++;  // protects them from each other
  const auto known = [&](int each) { return each >= 0 && static_cast<size_t>(each) < layer.experts.size(); };
  for (const int each : experts) {
    if (known(each)) layer.experts[static_cast<size_t>(each)].call = work.call;
  }
  for (const int each : experts) {
    if (!known(each) || layer.experts[static_cast<size_t>(each)].slot >= 0) continue;
    if (busy + experts.size() >= layer.slots.size()) return;
    const int slot = work.free_slot(layer);
    if (slot < 0) return;
    work.put(layer, each, slot, false);
    layer.experts[static_cast<size_t>(each)].guessed = true;
    work.counts.guessed++, busy++;
  }
}

void Store::take(int number, std::span<const int> experts, std::span<Place> places) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  if (!layer.asked.empty() || work.swept(number)) {
    throw std::runtime_error("a step has to wait for the one before");
  }
  if (experts.size() > layer.slots.size() || experts.size() != places.size()) {
    throw std::runtime_error("a step needs a slot and a place for each expert");
  }
  work.call++;
  for (const int each : experts) {
    if (each < 0 || static_cast<size_t>(each) >= layer.experts.size()) {
      throw std::runtime_error("a layer has no expert " + std::to_string(each));
    }
    Work::Expert &expert = layer.experts[static_cast<size_t>(each)];
    if (expert.call == work.call) throw std::runtime_error("a step names an expert twice");
    expert.call = work.call;
  }

  // from here on nothing is wrong, and the step counts
  layer.step++;
  layer.failed = false;
  for (const int each : experts) {
    Work::use(layer.experts[static_cast<size_t>(each)], layer.step, work.half_life);
  }

  // Wrong guesses that the SSD has not begun need not cost it any time.
  for (Work::Slot &slot : layer.slots) {
    if (slot.expert < 0 || slot.quiet()) continue;
    Work::Expert &old = layer.experts[static_cast<size_t>(slot.expert)];
    if (!old.guessed || old.call == work.call || !work.reader.drop(slot.pending)) continue;
    old.slot = -1, old.guessed = false, slot.expert = -1;
    work.counts.missing--, work.counts.guessed--, work.counts.dropped++;
  }

  work.counts.taken += experts.size();
  for (size_t i = 0; i < experts.size(); i++) {
    const auto each = static_cast<size_t>(experts[i]);
    Work::Expert &expert = layer.experts[each];
    work.counts.right += expert.guessed;
    expert.guessed = false;
    bool there = expert.slot >= 0;
    if (!there) {
      int slot = work.free_slot(layer);
      for (size_t s = 0; slot < 0; s++) {  // only after wrong guesses for a smaller step
        if (layer.experts[static_cast<size_t>(layer.slots[s].expert)].call == work.call) continue;
        Reader::wait(layer.slots[s].pending, 0);
        slot = work.free_slot(layer);
      }
      work.put(layer, experts[i], slot, true);
    } else if (const Work::Slot &slot = layer.slots[static_cast<size_t>(expert.slot)]; !slot.quiet()) {
      there = false;  // a guess is still on its way,
      work.hurry(layer, experts[i]);
    } else if (slot.lost()) {
      there = false;  // or could not be read and gets another try
      work.put(layer, experts[i], expert.slot, true);
    }
    if (!there) layer.asked.push_back(expert.slot);
    places[i] = Work::places(layer.file, layer.begin + static_cast<size_t>(expert.slot) * slot_bytes(layer.file),
                             experts[i]);
  }
}

bool Store::ready(int number) const {
  const Work::Layer &layer = work_->layer(number);
  return std::all_of(layer.asked.begin(), layer.asked.end(), [&](int slot) {
    const Pending &pending = layer.slots[static_cast<size_t>(slot)].pending;
    return pending.left.load(std::memory_order_acquire) == 0;
  });
}

bool Store::wait(int number, int spin_us) {
  using std::chrono::steady_clock, std::chrono::microseconds;
  Work::Layer &layer = work_->layer(number);
  const auto end = steady_clock::now() + microseconds(spin_us);
  for (const int each : layer.asked) {
    Work::Slot &slot = layer.slots[static_cast<size_t>(each)];
    const auto left = std::chrono::duration_cast<microseconds>(end - steady_clock::now()).count();
    if (Reader::wait(slot.pending, static_cast<int>(std::max<int64_t>(left, 0)))) continue;
    layer.failed = true;
    layer.experts[static_cast<size_t>(slot.expert)].slot = -1;
    slot.expert = -1;
  }
  layer.asked.clear();
  return !layer.failed;
}

void Store::Work::read_on() {
  for (const int number : sweeps) {
    Layer &layer = layers[static_cast<size_t>(number)];
    Sweep &sweep = layer.sweep;
    for (; static_cast<size_t>(sweep.next) < layer.experts.size(); sweep.next++) {
      Expert &expert = layer.experts[static_cast<size_t>(sweep.next)];
      if (expert.slot >= 0 || expert.spare >= 0) continue;
      if (sweep.begun && !sweep.needed[static_cast<size_t>(sweep.next)]) continue;
      const auto open = [](const Slot &slot) { return slot.open(); };
      const auto own = std::find_if(layer.slots.begin(), layer.slots.end(), open);
      const auto spare = std::find_if(spares.begin(), spares.end(), open);
      if (own != layer.slots.end()) {
        expert.slot = static_cast<int>(own - layer.slots.begin());
        own->expert = sweep.next;
        fetch(layer, sweep.next, layer.begin + static_cast<size_t>(expert.slot) * slot_bytes(layer.file),
              own->pending, sweep.begun);
      } else if (spare != spares.end()) {
        expert.spare = static_cast<int>(spare - spares.begin());
        spare->expert = sweep.next, spare->layer = number;
        fetch(layer, sweep.next, spare_begin + static_cast<size_t>(expert.spare) * spare_bytes,
              spare->pending, sweep.begun);
      } else if (sweep.begun && make_room(layer)) {
        sweep.next--;  // once more
      } else {
        return;  // those of the next layers have to wait, too
      }
    }
    if (!sweep.begun) return;
  }
}

void Store::Work::release(Layer &layer, int number) {
  Expert &expert = layer.experts[static_cast<size_t>(number)];
  const auto empty = [&](Slot &slot) {
    slot.expert = -1;
    if (slot.quiet() || !reader.drop(slot.pending)) return;
    counts.missing--, counts.dropped++;
    if (expert.guessed) counts.guessed--;
  };
  if (expert.slot >= 0) empty(layer.slots[static_cast<size_t>(expert.slot)]);
  if (expert.spare >= 0) empty(spares[static_cast<size_t>(expert.spare)]);
  expert.slot = expert.spare = -1, expert.guessed = false;
}

// Some spare slots may hold experts that have left, but wait for a slot of the layer. If they fill
// all of them, an expert that comes later gives its slot away, and will be read once more.
void Store::Work::hurry(const Layer &layer, int number) {
  const Expert &expert = layer.experts[static_cast<size_t>(number)];
  const auto rush = [&](const Slot &slot, size_t begin) {
    if (slot.quiet()) return;
    for (const size_t to : places(layer.file, begin, number)) reader.hurry(memory + to);
  };
  if (expert.slot >= 0) {
    const auto slot = static_cast<size_t>(expert.slot);
    rush(layer.slots[slot], layer.begin + slot * slot_bytes(layer.file));
  }
  if (expert.spare >= 0) {
    const auto spare = static_cast<size_t>(expert.spare);
    rush(spares[spare], spare_begin + spare * spare_bytes);
  }
}

bool Store::Work::make_room(Layer &layer) {
  const Sweep &sweep = layer.sweep;
  if (settle(layer) == 0) return false;
  for (size_t e = layer.experts.size(); e-- > static_cast<size_t>(sweep.next);) {
    if (layer.experts[e].slot < 0 || sweep.keep[e] || sweep.in_use[e]) continue;
    release(layer, static_cast<int>(e));
    settle(layer);
    return true;
  }
  return false;  // the last ones to go are in use
}

int Store::Work::settle(Layer &layer) {
  int waiting = 0;
  for (size_t from = 0; from < spares.size(); from++) {
    Slot &spare = spares[from];
    if (spare.expert < 0 || &layers[static_cast<size_t>(spare.layer)] != &layer) continue;
    if (layer.sweep.needed[static_cast<size_t>(spare.expert)]) continue;  // the GPU still reads it
    const auto to = std::find_if(layer.slots.begin(), layer.slots.end(),
                                 [](const Slot &slot) { return slot.open(); });
    if (to == layer.slots.end()) {
      waiting++;
      continue;
    }
    const auto index = static_cast<size_t>(to - layer.slots.begin());
    const Place source = places(layer.file, spare_begin + from * spare_bytes, spare.expert);
    const Place target = places(layer.file, layer.begin + index * slot_bytes(layer.file), spare.expert);
    for (size_t m = 0; m < 3; m++) {
      std::memcpy(memory + target[m], memory + source[m], layer.file.bytes[m]);
    }
    Expert &expert = layer.experts[static_cast<size_t>(spare.expert)];
    to->expert = spare.expert, spare.expert = -1;
    to->pending.failed.store(false, std::memory_order_relaxed);  // that was another one
    expert.slot = static_cast<int>(index), expert.spare = -1;
  }
  return waiting;
}

// The reader may still write into slots of experts that had to go. Once it does not, there is one
// for each expert that waits in a spare slot, and take() can use the others.
void Store::Work::finish(int number) {
  Layer &layer = layers[static_cast<size_t>(number)];
  for (Slot &slot : layer.slots) {
    if (slot.expert < 0) Reader::wait(slot.pending, 0);
  }
  settle(layer);
  sweeps.erase(std::find(sweeps.begin(), sweeps.end(), number));
}

void Store::expect(int number) {
  Work::Layer &layer = work_->layer(number);
  if (!layer.asked.empty() || work_->swept(number)) {
    throw std::runtime_error("a step has to wait for the one before");
  }
  layer.sweep = {};
  work_->sweeps.push_back(number);
  work_->read_on();
}

void Store::begin(int number, int steps, std::span<const std::vector<int>> uses) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  if (uses.size() != layer.experts.size()) throw std::runtime_error("a layer has other experts");
  if (work.spares.empty()) throw std::runtime_error("a sweep needs spare slots");
  if (!layer.asked.empty()) throw std::runtime_error("a step has to wait for the one before");
  if (!work.swept(number)) layer.sweep = {}, work.sweeps.push_back(number);
  Work::Sweep &sweep = layer.sweep;
  if (sweep.begun) throw std::runtime_error("a step has to wait for the one before");
  sweep.begun = true;
  sweep.needed.assign(uses.size(), 0), sweep.keep = sweep.in_use = sweep.needed;
  // Those that could stay. What was read ahead for nothing has to go, unless it is there already:
  // nobody would look again whether it arrives.
  std::vector<int> known;
  for (size_t e = 0; e < uses.size(); e++) {
    const Work::Expert &expert = layer.experts[e];
    if ((expert.slot >= 0 && layer.slots[static_cast<size_t>(expert.slot)].lost()) ||
        (expert.spare >= 0 && work.spares[static_cast<size_t>(expert.spare)].lost())) {
      work.release(layer, static_cast<int>(e));  // and look at it again, as it may only have been a guess
      sweep.next = std::min(sweep.next, static_cast<int>(e));
    }
    for (const int step : uses[e]) {
      Work::use(layer.experts[e], layer.step + 1 + static_cast<uint64_t>(step), work.half_life);
    }
    sweep.needed[e] = !uses[e].empty();
    sweep.open += sweep.needed[e];
    const int slot = layer.experts[e].slot;
    if (sweep.needed[e] || (slot >= 0 && layer.slots[static_cast<size_t>(slot)].good())) {
      known.push_back(static_cast<int>(e));
    }
  }
  layer.step += static_cast<uint64_t>(steps);
  work.counts.taken += static_cast<uint64_t>(sweep.open);
  const size_t stay = std::min(known.size(), layer.slots.size());
  std::partial_sort(known.begin(), known.begin() + static_cast<std::ptrdiff_t>(stay), known.end(),
                    [&](int a, int b) { return Work::rank(layer, a) > Work::rank(layer, b); });
  for (size_t i = 0; i < stay; i++) sweep.keep[static_cast<size_t>(known[i])] = 1;
  for (size_t e = 0; e < uses.size(); e++) {
    if (!sweep.needed[e] && !sweep.keep[e]) work.release(layer, static_cast<int>(e));
    if (sweep.needed[e]) work.hurry(layer, static_cast<int>(e));
    layer.experts[e].guessed = false;
  }
  if (sweep.open == 0) work.finish(number);
  work.read_on();
}

bool Store::there(int number, int each, Place &place) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  const Work::Expert &expert = layer.experts.at(static_cast<size_t>(each));
  if (expert.slot < 0 && expert.spare < 0) {
    work.read_on();
    if (expert.slot < 0 && expert.spare < 0) return false;
  }
  const bool own = expert.slot >= 0;
  const auto index = static_cast<size_t>(own ? expert.slot : expert.spare);
  const Pending &pending = (own ? layer.slots : work.spares)[index].pending;
  if (pending.left.load(std::memory_order_acquire) > 0) return false;
  if (pending.failed.load(std::memory_order_relaxed)) throw std::runtime_error("cannot read an expert");
  place = Work::places(layer.file, own ? layer.begin + index * slot_bytes(layer.file)
                                       : work.spare_begin + index * work.spare_bytes, each);
  layer.sweep.in_use.at(static_cast<size_t>(each)) = 1;
  return true;
}

void Store::leave(int number, int each) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  Work::Sweep &sweep = layer.sweep;
  const auto e = static_cast<size_t>(each);
  if (!work.swept(number) || !sweep.begun || e >= layer.experts.size() || !sweep.needed[e]) {
    throw std::runtime_error("the sweep does not need this expert");
  }
  if (!sweep.in_use[e]) throw std::runtime_error("an expert cannot leave before it is there");
  sweep.needed[e] = 0;
  if (!sweep.keep[e]) work.release(layer, each);
  work.settle(layer);
  if (--sweep.open == 0) work.finish(number);
  work.read_on();
}

void Store::stop() {
  Work &work = *work_;
  for (Work::Layer &layer : work.layers) {
    for (Work::Slot &slot : layer.slots) {
      if (!Reader::wait(slot.pending, 0) && slot.expert >= 0) work.release(layer, slot.expert);
    }
    layer.asked.clear();
  }
  for (Work::Slot &slot : work.spares) {
    Reader::wait(slot.pending, 0);
    if (slot.expert >= 0) work.release(work.layers[static_cast<size_t>(slot.layer)], slot.expert);
  }
  work.sweeps.clear();
}

size_t Store::spares() const { return work_->spares.size(); }

Store::Counts Store::counts() const { return work_->counts; }

}  // namespace rowhide
