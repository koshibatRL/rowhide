#include "store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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
    int slot = -1;
    uint64_t call = 0;  // the last one that named it, even if that one threw
    uint64_t step = 0;  // the last one that named it
    int64_t power = 0;
    double part = 0;    // at least a half and below one
  };
  struct Slot {
    int expert = -1;
    Pending pending;
  };
  struct Layer {
    Experts file;
    size_t begin;  // of its slots in the memory
    uint64_t step = 0;
    std::vector<Expert> experts;
    std::vector<Slot> slots;
    std::vector<int> asked;  // slots that the reader fills since the last take()
    bool failed = false;     // one of these
  };

  Layer &layer(int number);
  int free_slot(const Layer &layer) const;  // or that of the expert that has to go

  Reader &reader;
  char *memory;
  double half_life;
  std::vector<Layer> layers;
  uint64_t call = 0;
  Counts counts;
};

Store::Work::Layer &Store::Work::layer(int number) {
  if (number < 0 || static_cast<size_t>(number) >= layers.size()) {
    throw std::runtime_error("the store has no layer " + std::to_string(number));
  }
  return layers[static_cast<size_t>(number)];
}

int Store::Work::free_slot(const Layer &layer) const {
  int best = -1, lowest = -1;
  const auto rank = [&](int number) {
    const Expert &expert = layer.experts[static_cast<size_t>(number)];
    return std::tuple(expert.power, expert.part, expert.step, number);
  };
  for (size_t i = 0; i < layer.slots.size(); i++) {
    const int number = layer.slots[i].expert;
    if (number < 0) return static_cast<int>(i);
    if (layer.experts[static_cast<size_t>(number)].call == call) continue;
    if (best < 0 || rank(number) < rank(lowest)) best = static_cast<int>(i), lowest = number;
  }
  return best;
}

size_t Store::bytes_needed(const std::vector<Experts> &layers, const Setup &setup) {
  check(layers, setup);
  size_t sum = 0;
  for (const Experts &file : layers) sum += static_cast<size_t>(setup.slots) * slot_bytes(file);
  return sum;
}

Store::Store(Reader &reader, const std::vector<Experts> &layers, const Setup &setup,
             char *memory) {
  check(layers, setup);
  if (memory == nullptr || reinterpret_cast<uintptr_t>(memory) % kBlock != 0) {
    throw std::runtime_error("the memory of a store has to begin at a multiple of 4096");
  }
  // With a shorter half-life than this the last use alone decides, as it does with this one.
  const double half_life = std::max(setup.half_life, 1.0 / 1024);
  work_.reset(new Work{reader, memory, half_life, {}, 0, {}});
  size_t begin = 0;
  for (const Experts &file : layers) {
    const auto slots = static_cast<size_t>(setup.slots);
    work_->layers.push_back({file, begin, 0,
                             std::vector<Work::Expert>(static_cast<size_t>(setup.experts)),
                             std::vector<Work::Slot>(slots), {}, false});
    begin += slots * slot_bytes(file);
  }
}

Store::~Store() {
  for (Work::Layer &layer : work_->layers) {
    for (const int slot : layer.asked) {
      Reader::wait(layer.slots[static_cast<size_t>(slot)].pending, 0);
    }
  }
}

void Store::take(int number, std::span<const int> experts, std::span<Place> places) {
  Work &work = *work_;
  Work::Layer &layer = work.layer(number);
  if (!layer.asked.empty()) throw std::runtime_error("a step has to wait for the one before");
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
  const auto step = static_cast<double>(layer.step);
  const double rest = std::fmod(step, work.half_life);  // exact, unlike step / half_life
  const auto power = static_cast<int64_t>(std::round((step - rest) / work.half_life));
  const double one = std::exp2(rest / work.half_life);
  for (const int each : experts) {
    Work::Expert &expert = layer.experts[static_cast<size_t>(each)];
    const double sum = one + std::scalbln(expert.part, expert.power - power);
    int up = 0;
    expert.part = std::frexp(sum, &up);
    expert.power = power + up;
    expert.step = layer.step;
  }

  work.counts.taken += experts.size();
  for (size_t i = 0; i < experts.size(); i++) {
    const auto each = static_cast<size_t>(experts[i]);
    Work::Expert &expert = layer.experts[each];
    const bool missing = expert.slot < 0;
    if (missing) expert.slot = work.free_slot(layer);
    const auto index = static_cast<size_t>(expert.slot);
    size_t at = layer.begin + index * slot_bytes(layer.file);
    std::array<uint64_t, 3> offset;
    for (size_t m = 0; m < 3; m++) {
      offset[m] = layer.file.offset[m] + each * layer.file.bytes[m];
      places[i][m] = at + (offset[m] - at) % kBlock;
      at += layer.file.bytes[m] + kBlock;
    }
    if (!missing) continue;

    work.counts.missing++;
    layer.asked.push_back(expert.slot);
    Work::Slot &slot = layer.slots[index];
    if (slot.expert >= 0) layer.experts[static_cast<size_t>(slot.expert)].slot = -1;
    slot.expert = experts[i];
    slot.pending.failed.store(false, std::memory_order_relaxed);
    for (size_t m = 0; m < 3; m++) {
      const Piece piece{offset[m], layer.file.bytes[m], work.memory + places[i][m]};
      work.reader.read(piece, slot.pending, true);
    }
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

Store::Counts Store::counts() const { return work_->counts; }

}  // namespace rowhide
