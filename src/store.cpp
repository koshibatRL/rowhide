#include "store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <map>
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
  struct Slot;
  struct Expert {
    Slot *slot = nullptr;   // of the layer
    Slot *spare = nullptr;  // or one of these, only during a sweep
    uint64_t call = 0;  // the last one that named it, even if that one threw
    uint64_t step = 0;  // the last one that named it
    int64_t power = 0;
    double part = 0;    // at least a half and below one
    bool guessed = false;  // by prepare(), and since then no take() has named it
  };
  struct Slot {
    size_t begin = 0;  // in the memory
    int expert = -1;
    Pending pending;
    int layer = -1;  // of a spare one
    size_t end = 0, group = 0;  // of one that can be lent
    bool lent = false;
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
    size_t group;            // of the layers that share their slots
    uint64_t step = 0;
    uint64_t call = 1;  // the last take(); that of an expert that nobody has named is 0
    std::vector<Expert> experts;
    std::vector<Slot *> slots;
    size_t leaving = 0;  // others, during take_back(), whose experts still have to move
    std::vector<Slot *> asked;  // that the reader fills since the last take()
    bool failed = false;        // one of these
    Sweep sweep;
  };

  struct Group {
    std::vector<int> layers;
    size_t slots = 0;  // of all of them
    size_t bytes = 0;  // of a slot
    size_t own = 0, more = 0;  // slots that are always there, and those that can be lent
    size_t turn = 0;   // the layer that gets the next one of these
  };

  Layer &layer(int number);
  // An empty slot, or that of the expert that has to go, but not of one that another layer still needs.
  // Null if the reader writes into all that could be, or if no other is left. If the slot was that of
  // another layer, it is not any more.
  enum class Needs { nothing, last_step, last_step_and_guesses };
  Slot *free_slot(Layer &layer, Needs needs);
  // The same, but changes nothing yet: the layer that has the slot, and the number of the slot there
  std::pair<Layer *, size_t> find_slot(Layer &layer, Needs needs);
  struct Leaving {  // a slot that was lent, the layer that had it, and the expert that was there
    Slot *slot;
    Layer *owner;
    int expert;
  };
  Leaving detach(Slot &slot);
  void move(const Leaving &leaving);  // to another slot, or drops it
  void check_spares() const {
    for (const Slot &slot : more) {
      if (slot.lent && slot.begin < spare_part.end && slot.end > spare_part.begin) {
        throw std::runtime_error("the spare slots are lent");
      }
    }
  }
  static void use(Expert &expert, uint64_t step, double half_life);  // the score, one step more
  static auto rank(const Layer &layer, int number) {
    const Expert &expert = layer.experts[static_cast<size_t>(number)];
    return std::tuple(expert.power, expert.part, expert.step, number);
  }
  // Where the matrices of an expert would be in a slot that begins there
  static Place places(const Experts &file, size_t slot, int expert);
  void fetch(const Layer &layer, int expert, size_t slot, Pending &pending, bool urgent);
  void put(Layer &layer, int expert, Slot &slot, bool urgent);  // reads it, not the one that is there
  bool swept(int number) const { return std::find(sweeps.begin(), sweeps.end(), number) != sweeps.end(); }
  void wait_for_slots(size_t group);  // until the reader writes into none that could be free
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
  int most;  // experts that a step may name
  std::vector<Layer> layers;
  std::vector<Group> groups;
  uint64_t call = 1;
  Counts counts;
  std::deque<Slot> slots;  // of all layers; they stay where they are
  std::vector<Slot> spares;
  std::deque<int> sweeps;  // layers, in their order
  std::deque<Slot> more;   // that can be lent
  Part spare_part;
};

Store::Work::Layer &Store::Work::layer(int number) {
  if (number < 0 || static_cast<size_t>(number) >= layers.size()) {
    throw std::runtime_error("the store has no layer " + std::to_string(number));
  }
  return layers[static_cast<size_t>(number)];
}

std::pair<Store::Work::Layer *, size_t> Store::Work::find_slot(Layer &layer, Needs needs) {
  for (size_t i = 0; i < layer.slots.size(); i++) {
    if (layer.slots[i]->open()) return {&layer, i};
  }
  Layer *owner = nullptr;
  size_t at = 0;
  for (const int number : groups[layer.group].layers) {
    Layer &other = layers[static_cast<size_t>(number)];
    // Another layer keeps its last slot, those of its last step, and what has been guessed for the
    // next one.
    if (&other != &layer && other.slots.size() + other.leaving == 1) continue;
    const auto open = std::find_if(other.slots.begin(), other.slots.end(),
                                   [](const Slot *slot) { return slot->open(); });
    if (open != other.slots.end()) {  // after a wrong guess, or an expert that the SSD could not read
      owner = &other, at = static_cast<size_t>(open - other.slots.begin());
      break;
    }
    for (size_t i = 0; i < other.slots.size(); i++) {
      const int each = other.slots[i]->expert;
      if (each < 0 || !other.slots[i]->quiet()) continue;  // still written to, after a wrong guess
      const uint64_t named = other.experts[static_cast<size_t>(each)].call;
      const bool stays = needs == Needs::last_step ? named == other.call : named >= other.call;
      if (needs != Needs::nothing && (named == call || (&other != &layer && stays))) continue;
      if (owner == nullptr || rank(other, each) < rank(*owner, owner->slots[at]->expert)) owner = &other, at = i;
    }
  }
  return {owner, at};
}

Store::Work::Slot *Store::Work::free_slot(Layer &layer, Needs needs) {
  const auto [owner, at] = find_slot(layer, needs);
  if (owner == nullptr) return nullptr;
  Slot *const slot = owner->slots[at];
  if (owner != &layer) {
    if (slot->expert >= 0) {
      Expert &old = owner->experts[static_cast<size_t>(slot->expert)];
      old.slot = nullptr, old.guessed = false, slot->expert = -1;
    }
    owner->slots[at] = owner->slots.back();
    owner->slots.pop_back();
    layer.slots.push_back(slot);
  }
  return slot;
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

void Store::Work::put(Layer &layer, int expert, Slot &slot, bool urgent) {
  if (slot.expert >= 0) {
    Expert &old = layer.experts[static_cast<size_t>(slot.expert)];
    old.slot = nullptr, old.guessed = false;
  }
  slot.expert = expert;
  layer.experts[static_cast<size_t>(expert)].slot = &slot;
  fetch(layer, expert, slot.begin, slot.pending, urgent);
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
  work_.reset(new Work{reader, memory, half_life, setup.slots, {}, {}, 1, {}, {},
                       std::vector<Work::Slot>(static_cast<size_t>(setup.spares)), {}, {}, {}});
  size_t begin = 0, spare_bytes = 0;
  std::map<size_t, size_t> groups;  // the bytes of a slot, and the number of the group
  for (const Experts &file : layers) {
    const size_t group = groups.emplace(slot_bytes(file), groups.size()).first->second;
    work_->groups.resize(groups.size());
    work_->groups[group].layers.push_back(static_cast<int>(work_->layers.size()));
    work_->groups[group].slots += static_cast<size_t>(setup.slots);
    work_->groups[group].own = work_->groups[group].slots;
    work_->groups[group].bytes = slot_bytes(file);
    Work::Layer &layer = work_->layers.emplace_back();
    layer.file = file, layer.group = group;
    layer.experts.resize(static_cast<size_t>(setup.experts));
    for (int i = 0; i < setup.slots; i++, begin += slot_bytes(file)) {
      layer.slots.push_back(&work_->slots.emplace_back());
      layer.slots.back()->begin = begin;
    }
    spare_bytes = std::max(spare_bytes, slot_bytes(file));
  }
  work_->spare_part.begin = begin;
  for (Work::Slot &slot : work_->spares) slot.begin = begin, begin += spare_bytes;
  work_->spare_part.end = begin;
}

Store::~Store() {
  const auto end = [&](Work::Slot &slot) {
    if (!slot.quiet()) work_->reader.drop(slot.pending);
  };
  // first all that need not come, so that the others do not have to wait for them
  std::for_each(work_->slots.begin(), work_->slots.end(), end);
  std::for_each(work_->spares.begin(), work_->spares.end(), end);
  std::for_each(work_->more.begin(), work_->more.end(), end);
  for (Work::Slot &slot : work_->slots) Reader::wait(slot.pending, 0);
  for (Work::Slot &slot : work_->more) Reader::wait(slot.pending, 0);
  for (Work::Slot &slot : work_->spares) Reader::wait(slot.pending, 0);
}

void Store::fill() {
  for (Work::Layer &layer : work_->layers) {
    for (size_t i = 0; i < std::min(layer.slots.size(), layer.experts.size()); i++) {
      if (!layer.slots[i]->open() || layer.experts[i].slot != nullptr) continue;
      work_->put(layer, static_cast<int>(i), *layer.slots[i], false);
      layer.experts[i].guessed = true;
      work_->counts.guessed++;
    }
  }
}

bool Store::has(int number, int each, Place &place) const {
  const Work::Layer &layer = work_->layer(number);
  const Work::Slot *const slot = layer.experts.at(static_cast<size_t>(each)).slot;
  if (slot == nullptr || !slot->good()) return false;
  place = Work::places(layer.file, slot->begin, each);
  return true;
}

void Store::prepare(int number, std::span<const int> experts) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  if (!layer.asked.empty() || !work.sweeps.empty()) {
    throw std::runtime_error("a step has to wait for the one before");
  }
  const Work::Group &group = work.groups[layer.group];
  size_t busy = 0;
  for (const int other : group.layers) {
    const std::vector<Work::Slot *> &slots = work.layers[static_cast<size_t>(other)].slots;
    busy += static_cast<size_t>(std::count_if(slots.begin(), slots.end(),
                                              [](const Work::Slot *slot) { return !slot->quiet(); }));
  }
  work.call++;  // protects them from each other
  const auto known = [&](int each) { return each >= 0 && static_cast<size_t>(each) < layer.experts.size(); };
  for (const int each : experts) {
    if (known(each)) layer.experts[static_cast<size_t>(each)].call = work.call;
  }
  for (const int each : experts) {
    if (!known(each) || layer.experts[static_cast<size_t>(each)].slot != nullptr) continue;
    if (busy + experts.size() >= group.slots) return;
    Work::Slot *const slot = work.free_slot(layer, Work::Needs::last_step_and_guesses);
    if (slot == nullptr) return;
    work.put(layer, each, *slot, false);
    layer.experts[static_cast<size_t>(each)].guessed = true;
    work.counts.guessed++, busy++;
  }
}

void Store::Work::wait_for_slots(size_t group) {
  for (const int number : groups[group].layers) {
    for (Slot *const slot : layers[static_cast<size_t>(number)].slots) Reader::wait(slot->pending, 0);
  }
}

void Store::take(int number, std::span<const int> experts, std::span<Place> places) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  if (!layer.asked.empty() || !work.sweeps.empty()) {
    throw std::runtime_error("a step has to wait for the one before");
  }
  if (experts.size() > static_cast<size_t>(work.most) || experts.size() != places.size()) {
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
  layer.call = work.call;
  layer.failed = false;
  for (const int each : experts) {
    Work::use(layer.experts[static_cast<size_t>(each)], layer.step, work.half_life);
  }

  // Wrong guesses that the SSD has not begun need not cost it any time.
  for (Work::Slot *const slot : layer.slots) {
    if (slot->expert < 0 || slot->quiet()) continue;
    Work::Expert &old = layer.experts[static_cast<size_t>(slot->expert)];
    if (!old.guessed || old.call == work.call || !work.reader.drop(slot->pending)) continue;
    old.slot = nullptr, old.guessed = false, slot->expert = -1;
    work.counts.missing--, work.counts.guessed--, work.counts.dropped++;
  }

  work.counts.taken += experts.size();
  for (size_t i = 0; i < experts.size(); i++) {
    const auto each = static_cast<size_t>(experts[i]);
    Work::Expert &expert = layer.experts[each];
    work.counts.right += expert.guessed;
    expert.guessed = false;
    bool there = expert.slot != nullptr;
    if (!there) {
      Work::Slot *slot = work.free_slot(layer, Work::Needs::last_step_and_guesses);
      if (slot == nullptr) slot = work.free_slot(layer, Work::Needs::last_step);
      if (slot == nullptr) {  // only after wrong guesses for a smaller step
        work.wait_for_slots(layer.group);
        slot = work.free_slot(layer, Work::Needs::last_step);
      }
      // Each of the others keeps at most as many slots as a step may name, and all of them together
      // have that many for each layer. So there is always one.
      if (slot == nullptr) throw std::runtime_error("no slot is free");
      work.put(layer, experts[i], *slot, true);
    } else if (!expert.slot->quiet()) {
      there = false;  // a guess is still on its way,
      work.hurry(layer, experts[i]);
    } else if (expert.slot->lost()) {
      there = false;  // or could not be read and gets another try
      work.put(layer, experts[i], *expert.slot, true);
    }
    if (!there) layer.asked.push_back(expert.slot);
    places[i] = Work::places(layer.file, expert.slot->begin, experts[i]);
  }
}

bool Store::ready(int number) const {
  const Work::Layer &layer = work_->layer(number);
  return std::all_of(layer.asked.begin(), layer.asked.end(),
                     [](const Work::Slot *slot) { return slot->quiet(); });
}

bool Store::wait(int number, int spin_us) {
  using std::chrono::steady_clock, std::chrono::microseconds;
  Work::Layer &layer = work_->layer(number);
  const auto end = steady_clock::now() + microseconds(spin_us);
  for (Work::Slot *const slot : layer.asked) {
    const auto left = std::chrono::duration_cast<microseconds>(end - steady_clock::now()).count();
    if (Reader::wait(slot->pending, static_cast<int>(std::max<int64_t>(left, 0)))) continue;
    layer.failed = true;
    layer.experts[static_cast<size_t>(slot->expert)].slot = nullptr;
    slot->expert = -1;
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
      if (expert.slot != nullptr || expert.spare != nullptr) continue;
      if (sweep.begun && !sweep.needed[static_cast<size_t>(sweep.next)]) continue;
      const auto own = std::find_if(layer.slots.begin(), layer.slots.end(),
                                    [](const Slot *slot) { return slot->open(); });
      const auto spare = std::find_if(spares.begin(), spares.end(), [](const Slot &slot) { return slot.open(); });
      if (own != layer.slots.end()) {
        expert.slot = *own;
        expert.slot->expert = sweep.next;
        fetch(layer, sweep.next, expert.slot->begin, expert.slot->pending, sweep.begun);
      } else if (spare != spares.end()) {
        expert.spare = &*spare;
        spare->expert = sweep.next, spare->layer = number;
        fetch(layer, sweep.next, spare->begin, spare->pending, sweep.begun);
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
  if (expert.slot != nullptr) empty(*expert.slot);
  if (expert.spare != nullptr) empty(*expert.spare);
  expert.slot = expert.spare = nullptr, expert.guessed = false;
}

// Some spare slots may hold experts that have left, but wait for a slot of the layer. If they fill
// all of them, an expert that comes later gives its slot away, and will be read once more.
void Store::Work::hurry(const Layer &layer, int number) {
  const Expert &expert = layer.experts[static_cast<size_t>(number)];
  for (const Slot *const slot : {expert.slot, expert.spare}) {
    if (slot == nullptr || slot->quiet()) continue;
    for (const size_t to : places(layer.file, slot->begin, number)) reader.hurry(memory + to);
  }
}

bool Store::Work::make_room(Layer &layer) {
  const Sweep &sweep = layer.sweep;
  if (settle(layer) == 0) return false;
  for (size_t e = layer.experts.size(); e-- > static_cast<size_t>(sweep.next);) {
    if (layer.experts[e].slot == nullptr || sweep.keep[e] || sweep.in_use[e]) continue;
    release(layer, static_cast<int>(e));
    settle(layer);
    return true;
  }
  return false;  // the last ones to go are in use
}

int Store::Work::settle(Layer &layer) {
  int waiting = 0;
  for (Slot &spare : spares) {
    if (spare.expert < 0 || &layers[static_cast<size_t>(spare.layer)] != &layer) continue;
    if (layer.sweep.needed[static_cast<size_t>(spare.expert)]) continue;  // the GPU still reads it
    const auto to = std::find_if(layer.slots.begin(), layer.slots.end(),
                                 [](const Slot *slot) { return slot->open(); });
    if (to == layer.slots.end()) {
      waiting++;
      continue;
    }
    Slot &slot = **to;
    const Place source = places(layer.file, spare.begin, spare.expert);
    const Place target = places(layer.file, slot.begin, spare.expert);
    for (size_t m = 0; m < 3; m++) {
      std::memcpy(memory + target[m], memory + source[m], layer.file.bytes[m]);
    }
    Expert &expert = layer.experts[static_cast<size_t>(spare.expert)];
    slot.expert = spare.expert, spare.expert = -1;
    slot.pending.failed.store(false, std::memory_order_relaxed);  // that was another one
    expert.slot = &slot, expert.spare = nullptr;
  }
  return waiting;
}

// The reader may still write into slots of experts that had to go. Once it does not, there is one
// for each expert that waits in a spare slot, and take() can use the others.
void Store::Work::finish(int number) {
  Layer &layer = layers[static_cast<size_t>(number)];
  for (Slot *const slot : layer.slots) {
    if (slot->expert < 0) Reader::wait(slot->pending, 0);
  }
  settle(layer);
  sweeps.erase(std::find(sweeps.begin(), sweeps.end(), number));
}

void Store::expect(int number) {
  Work::Layer &layer = work_->layer(number);
  if (!layer.asked.empty() || work_->swept(number)) {
    throw std::runtime_error("a step has to wait for the one before");
  }
  work_->check_spares();
  layer.sweep = {};
  work_->sweeps.push_back(number);
  work_->read_on();
}

void Store::begin(int number, int steps, std::span<const std::vector<int>> uses) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  if (uses.size() != layer.experts.size()) throw std::runtime_error("a layer has other experts");
  if (work.spares.empty()) throw std::runtime_error("a sweep needs spare slots");
  work.check_spares();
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
    if ((expert.slot != nullptr && expert.slot->lost()) || (expert.spare != nullptr && expert.spare->lost())) {
      work.release(layer, static_cast<int>(e));  // and look at it again, as it may only have been a guess
      sweep.next = std::min(sweep.next, static_cast<int>(e));
    }
    for (const int step : uses[e]) {
      Work::use(layer.experts[e], layer.step + 1 + static_cast<uint64_t>(step), work.half_life);
    }
    sweep.needed[e] = !uses[e].empty();
    sweep.open += sweep.needed[e];
    if (sweep.needed[e] || (expert.slot != nullptr && expert.slot->good())) {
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
  if (expert.slot == nullptr && expert.spare == nullptr) {
    work.read_on();
    if (expert.slot == nullptr && expert.spare == nullptr) return false;
  }
  const Work::Slot &slot = expert.slot != nullptr ? *expert.slot : *expert.spare;
  if (!slot.quiet()) return false;
  if (slot.lost()) throw std::runtime_error("cannot read an expert");
  place = Work::places(layer.file, slot.begin, each);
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
    for (Work::Slot *const slot : layer.slots) {
      if (!Reader::wait(slot->pending, 0) && slot->expert >= 0) work.release(layer, slot->expert);
    }
    layer.asked.clear();
  }
  for (Work::Slot &slot : work.spares) {
    Reader::wait(slot.pending, 0);
    if (slot.expert >= 0) work.release(work.layers[static_cast<size_t>(slot.layer)], slot.expert);
  }
  work.sweeps.clear();
  // If only some of the layers have begun, their scores would stay ahead of the others for good.
  for (const Work::Group &group : work.groups) {
    uint64_t last = 0;
    for (const int number : group.layers) last = std::max(last, work.layer(number).step);
    for (const int number : group.layers) work.layer(number).step = last;
  }
}

size_t Store::spares() const { return work_->spares.size(); }

void Store::add(Part part, size_t most) {
  Work &work = *work_;
  // A part goes to one group as a whole. Slots of different sizes would leave more of it unused.
  Work::Group *least = nullptr;
  for (Work::Group &group : work.groups) {
    if (part.end - part.begin < group.bytes || group.own == 0) continue;
    if (least == nullptr || group.more * least->own < least->more * group.own) least = &group;
  }
  if (least == nullptr) return;
  for (size_t end = part.end; most > 0 && end - part.begin >= least->bytes; end -= least->bytes, most--) {
    Work::Slot &slot = work.more.emplace_back();
    slot.begin = end - least->bytes, slot.end = end;
    least->more++;
    slot.group = static_cast<size_t>(least - work.groups.data());
  }
}

void Store::lend(Part part) {
  Work &work = *work_;
  if (!work.sweeps.empty()) throw std::runtime_error("nothing can be lent during a sweep");
  // The SSD may still write experts there that turned out to be of no use.
  for (Work::Slot &spare : work.spares) {
    if (spare.begin < part.end && work.spare_part.end > part.begin) Reader::wait(spare.pending, 0);
  }
  for (Work::Slot &slot : work.more) {
    if (slot.lent || slot.begin < part.begin || slot.end > part.end) continue;
    Work::Group &group = work.groups[slot.group];
    const int number = group.layers[group.turn++ % group.layers.size()];
    work.layers[static_cast<size_t>(number)].slots.push_back(&slot);
    slot.lent = true, group.slots++;
  }
}

// The slot belongs to no layer any more. What the SSD has not begun to write there need not come.
Store::Work::Leaving Store::Work::detach(Slot &slot) {
  Layer *owner = nullptr;
  for (const int number : groups[slot.group].layers) {
    Layer &layer = layers[static_cast<size_t>(number)];
    const auto at = std::find(layer.slots.begin(), layer.slots.end(), &slot);
    if (at == layer.slots.end()) continue;
    owner = &layer, *at = layer.slots.back();
    layer.slots.pop_back();
    break;
  }
  slot.lent = false, groups[slot.group].slots--;
  const Leaving leaving{&slot, owner, slot.expert};
  if (slot.expert < 0) return leaving;
  Expert &expert = owner->experts[static_cast<size_t>(slot.expert)];
  if (!slot.quiet() && reader.drop(slot.pending)) {
    counts.missing--, counts.dropped++;
    if (expert.guessed) counts.guessed--;
    expert.guessed = false, slot.expert = -1;
  }
  expert.slot = nullptr;
  return leaving;
}

void Store::Work::move(const Leaving &leaving) {
  Slot &slot = *leaving.slot;
  Layer &owner = *leaving.owner;
  const bool good = slot.good();
  owner.leaving -= good;
  slot.expert = -1, slot.pending.failed.store(false, std::memory_order_relaxed);
  // Every layer keeps a slot, even if it has nothing to put there.
  bool moves = owner.slots.size() + owner.leaving == 0;
  if (const auto [other, at] = find_slot(owner, Needs::nothing); good && other != nullptr) {
    const Slot &to = *other->slots[at];
    moves = moves || to.expert < 0 || rank(*other, to.expert) < rank(owner, leaving.expert);
  }
  Slot *to = moves ? free_slot(owner, Needs::nothing) : nullptr;
  if (moves && to == nullptr) {
    wait_for_slots(owner.group);
    to = free_slot(owner, Needs::nothing);
  }
  if (moves && to == nullptr) throw std::runtime_error("no slot is free");
  if (to != nullptr && to->expert >= 0) {  // that of the same layer
    Expert &old = owner.experts[static_cast<size_t>(to->expert)];
    old.slot = nullptr, old.guessed = false, to->expert = -1;
  }
  if (!good || to == nullptr) {
    if (leaving.expert >= 0) owner.experts[static_cast<size_t>(leaving.expert)].guessed = false;
    return;
  }
  const Place from = places(owner.file, slot.begin, leaving.expert);
  const Place there = places(owner.file, to->begin, leaving.expert);
  for (size_t m = 0; m < 3; m++) std::memcpy(memory + there[m], memory + from[m], owner.file.bytes[m]);
  to->expert = leaving.expert, to->pending.failed.store(false, std::memory_order_relaxed);
  owner.experts[static_cast<size_t>(leaving.expert)].slot = to;
}

void Store::take_back(Part part) {
  Work &work = *work_;
  if (!work.sweeps.empty()) throw std::runtime_error("nothing can be taken back during a sweep");
  for (const Work::Layer &layer : work.layers) {
    if (!layer.asked.empty()) throw std::runtime_error("a step has to wait for the one before");
  }
  std::vector<Work::Leaving> all;
  for (Work::Slot &slot : work.more) {
    if (slot.lent && slot.begin < part.end && slot.end > part.begin) all.push_back(work.detach(slot));
  }
  for (const Work::Leaving &each : all) {
    Reader::wait(each.slot->pending, 0);
    each.owner->leaving += each.slot->good();
  }
  // The highest scores first, so that no expert moves twice
  std::sort(all.begin(), all.end(), [](const Work::Leaving &a, const Work::Leaving &b) {
    if (!a.slot->good() || !b.slot->good()) return a.slot->good() && !b.slot->good();
    return Work::rank(*a.owner, a.expert) > Work::rank(*b.owner, b.expert);
  });
  for (const Work::Leaving &each : all) work.move(each);
}

size_t Store::first_lent(Part part) const {
  size_t first = part.end;
  for (const Work::Slot &slot : work_->more) {
    if (slot.lent && slot.end > part.begin) first = std::min(first, slot.begin);
  }
  return first;
}

Store::Part Store::spare_part() const { return work_->spare_part; }

Store::Counts Store::counts() const { return work_->counts; }

}  // namespace rowhide
