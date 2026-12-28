// Keeps some experts of every layer in memory, and brings the others from the SSD when they are
// needed. Each layer has slots of its own: a model goes through its layers in a circle, so with
// slots for all layers together those that come next would be the first to go.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "reader.h"

namespace rowhide {

// Where the three matrices (gate, up, down) of the experts of a layer are in the file. Those of
// expert e begin at offset[m] + e*bytes[m]. All are multiples of 32.
struct Experts {
  std::array<uint64_t, 3> offset;
  std::array<size_t, 3> bytes;
};

class Store {
 public:
  struct Setup {
    int experts;            // of a layer
    int slots;              // of a layer; at least as many as a step needs
    double half_life = 16;  // steps after which a use counts half
  };
  // The same three matrices in memory, in bytes from its beginning. Multiples of 32.
  using Place = std::array<size_t, 3>;

  // How much memory a store needs. It has to begin at a multiple of 4096.
  static size_t bytes_needed(const std::vector<Experts> &layers, const Setup &setup);

  // Throws std::runtime_error if the setup makes no sense. All slots are empty at first.
  Store(Reader &reader, const std::vector<Experts> &layers, const Setup &setup, char *memory);
  ~Store();  // waits until the reader writes no more into the memory

  // The next step of a layer needs these experts, each named once. Tells where they are or will be,
  // and asks the reader for those that are missing. Never waits for the SSD. They stay there until
  // the next take() for the same layer, which only comes after wait().
  // A missing expert takes an empty slot, or else that of the expert with the lowest score among
  // those not named. The score is the number of steps of this layer that named it, where a step
  // counts half as much for every half_life steps since. If two are equal, the one that was named
  // longest ago goes; if that is equal too, the one with the smaller number.
  void take(int layer, std::span<const int> experts, std::span<Place> places);

  // Whether wait() would return at once.
  bool ready(int layer) const;

  // Until all experts of the last take() of the layer are there, see Reader::wait. If one could
  // not be read, returns false and forgets that it is there, so that the next take() reads again.
  bool wait(int layer, int spin_us);

  struct Counts {
    uint64_t taken = 0, missing = 0;  // experts
  };
  Counts counts() const;

 private:
  struct Work;
  std::unique_ptr<Work> work_;
};

}  // namespace rowhide
