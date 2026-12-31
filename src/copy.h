// A copy of a model on a second SSD, so that both bring the experts at once, see reader.h. It has the whole
// file, or only the beginning of each matrix, and of those of each expert, so that it needs less space.
#pragma once

#include <functional>
#include <string>

#include "gguf.h"
#include "reader.h"

namespace rowhide {

// Writes such a copy with this share of each matrix, above 0 and up to 1, and compares it with the model
// in the end. progress gets a number from 0 to 1, and returns whether to go on. Returns whether it has
// become complete. If not, or if it throws std::runtime_error, there is no file. Never writes over one.
bool write_copy(const Gguf &file, const std::string &path, double share,
                const std::function<bool(double)> &progress = {});

// Throws std::runtime_error if the file is no complete copy of a model with this name, these settings, and
// the same weights wherever it looks: at least once in 8 MB. Who changes a model has to make a new copy.
Copy find_copy(const Gguf &file, const std::string &path);

}  // namespace rowhide
