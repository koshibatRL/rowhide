// Keeps some experts of every layer in memory, and brings the others from the SSD when they are
// needed. Layers whose experts are equally large share their slots: some need only a few experts
// again and again, others many. What counts is how often a layer has named an expert, not when: a
// model goes through its layers in a circle, so those not used for longest are needed next.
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
    int slots;              // of a layer at first; at least as many as a step needs
    double half_life = 16;  // steps after which a use counts half
    int spares = 0;         // slots for a sweep that belong to no layer
  };
  // The same three matrices in memory, in bytes from its beginning. Multiples of 32.
  using Place = std::array<size_t, 3>;

  // How much memory a store needs. It has to begin at a multiple of 4096.
  static size_t bytes_needed(const std::vector<Experts> &layers, const Setup &setup);

  // Throws std::runtime_error if the setup makes no sense. All slots are empty at first.
  Store(Reader &reader, const std::vector<Experts> &layers, const Setup &setup, char *memory);
  ~Store();  // waits until the reader writes no more into the memory

  // Whether an expert is there. If so, tells where; it stays until the next prepare() or take() of
  // any layer.
  bool has(int layer, int expert, Place &place) const;

  // Asks the reader for experts for all empty slots, so that the SSD has something to do until the
  // first question comes. They count as guesses.
  void fill();

  // The next take() of the layer will probably need these experts, the first ones most. Asks the
  // reader for those that are missing, but leaves slots for a take() of as many others. Never waits.
  // A wrong guess costs some work of the SSD, and the slot of the expert with the lowest score. What
  // is there or comes now stays until the take(), unless other layers find no other slots.
  void prepare(int layer, std::span<const int> experts);

  // The next step of a layer needs these experts, each named once. Tells where they are or will be,
  // and asks the reader for those that are missing. Waits for the SSD only if it still writes into all
  // slots that could be free, because of wrong guesses. They stay there until the next prepare() or
  // take() for the same layer, which only comes after wait().
  // A missing expert takes an empty slot of the layer, or else that of the expert with the lowest
  // score among all layers with equally large ones, but not of one that must stay, and not the last
  // slot of another layer. The score is the number of steps of its layer that named it, where a step
  // counts half as much for every half_life steps since. If two are equal, the one that was named
  // longest ago goes; if that is equal too, the one with the smaller number, and then that of the
  // first layer.
  void take(int layer, std::span<const int> experts, std::span<Place> places);

  // Whether wait() would return at once.
  bool ready(int layer) const;

  // The bytes that the SSD has not begun to read, of guesses and of experts that fill empty slots.
  size_t waiting() const;

  // Until all experts of the last take() of the layer are there, see Reader::wait. If one could
  // not be read, returns false and forgets that it is there, so that the next take() reads again.
  bool wait(int layer, int spin_us);

  // A sweep: many steps at once, which go through each layer together. All experts of a layer that
  // one of them needs come by, in the order of their numbers, those that are missing in the spare
  // slots. In the end, the layer keeps those with the highest scores in the slots that it has. The
  // layers may overlap, but no prepare() or take() can come before the sweep is over: while
  // the last experts of one are in use, those of the next can be on their way.

  // The next layer to begin() will be this one, and it will need most of its experts. Reads them
  // ahead as far as there is room, after those of the layers before.
  void expect(int layer);

  // The next steps of a layer: uses[e] says which of them name expert e, in rising order, from 0 on.
  void begin(int layer, int steps, std::span<const std::vector<int>> uses);

  // Whether an expert that begin() named is there. If so, tells where; it stays until leave().
  // Throws std::runtime_error if it could not be read. Then only stop() may follow.
  bool there(int layer, int expert, Place &place);

  // Nobody needs the expert any more in this sweep. When all have left, the layer is done. (Then
  // this may wait for the SSD, if it still reads something that turned out to be of no use.)
  void leave(int layer, int expert);

  size_t spares() const;

  // Memory that has another purpose, but lies idle for a time, can hold experts, too. A place is counted
  // from the beginning of the memory of the store, and may be after its end.
  struct Part {
    size_t begin = 0, end = 0;
  };
  // Cuts such a part into slots, for layers that got the least so far, but not more than `most`. They
  // lie at its end, as a text fills its memory from the beginning. Nobody uses them before lend().
  void add(Part part, size_t most = SIZE_MAX);
  // From now on, slots that lie in the part as a whole hold experts.
  void lend(Part part);
  // The store does not touch the part any more. An expert that is there moves to the slot of the one
  // with the lowest score, unless that is its own. No step may still use any expert.
  void take_back(Part part);
  // Where the first slot in the part begins that is lent, or the end of the part.
  size_t first_lent(Part part) const;
  // The memory of the spare slots. They can be lent, too, but not during a sweep.
  Part spare_part() const;

  // Ends the sweep, wherever it is. The store forgets what is not in the slot of a layer. Layers that
  // had not begun count its steps too, as ones that named nothing.
  void stop();

  struct Counts {
    uint64_t taken = 0, missing = 0;  // experts; a sweep takes each only once
    uint64_t guessed = 0, right = 0;  // of the missing ones: by prepare(), and needed by the take()
    uint64_t dropped = 0;  // wrong guesses that the SSD had not begun, and that are not in guessed
  };
  Counts counts() const;

 private:
  struct Work;
  std::unique_ptr<Work> work_;
};

}  // namespace rowhide
