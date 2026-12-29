// A file lies on the SSD in one piece or in many. macOS decides that when it is written: on an SSD that
// is nearly full, a model can end up in hundreds of thousands of pieces, and then it takes much longer
// to read an expert. This finds the parts of a file that are like that, and writes them again.
#pragma once

#include <cstddef>
#include <functional>
#include <string>

namespace rowhide {

// The share of the file that lies in many small pieces, from a sample of it. 0 if the system does not
// tell.
double scattered(const std::string &path);

struct Tidied {
  size_t before = 0, after = 0;  // pieces of the file
  size_t written = 0;            // parts of 8 MB that it wrote again
  bool over = true;              // if not, there was too little space on the SSD, or only in small pieces
};

// The bytes stay the same. No other program may use the file meanwhile, and it throws
// std::runtime_error if one has it open. Tells the progress from 0 to 1.
// If the computer stops in the middle, a part may be missing, but there is a copy in another file next
// to this one. Then tidy() has to run again before anybody reads the file.
Tidied tidy(const std::string &path, const std::function<void(double)> &progress = {});
bool is_half_tidy(const std::string &path);

}  // namespace rowhide
