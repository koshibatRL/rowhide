// A copy of a model on a second SSD, so that both bring the experts at once, see reader.h. It has the whole
// file, or only the beginning of each matrix, and of those of each expert, so that it needs less space.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gguf.h"
#include "reader.h"

namespace rowhide {

// Writes such a copy with this share of each matrix, above 0 and up to 1, and compares it with the model
// in the end. progress gets a number from 0 to 1, and returns whether to go on. Returns whether it has
// become complete. If not, or if it throws std::runtime_error, there is no file. Never writes over one.
bool write_copy(const Gguf &file, const std::string &path, double share,
                const std::function<bool(double)> &progress = {}, uint64_t spare = uint64_t{1} << 30);

// Throws std::runtime_error if the file is no complete copy of the model: if the settings are others, or the
// weights at some places, see below. If the model has another date than when it was copied, this compares all,
// which takes about as long as to read both. Both stay open.
Copy find_copy(const Gguf &file, const std::string &path);

// The places in the copy where it looks: at least one in any 8 MB of the file, wherever they begin, and one at
// the end. If more than that is missing, it sees it.
std::vector<uint64_t> places_to_compare(const std::vector<Copy::Run> &runs);

}  // namespace rowhide
