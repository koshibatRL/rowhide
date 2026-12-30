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
  size_t written = 0;            // parts that it wrote again
  bool over = true;  // if not, there was too little space on the SSD, only in small pieces, or it had to stop
};

// Writes those parts again. The bytes stay the same. Throws std::runtime_error if something goes wrong,
// also if another program of the same user has the file open. It also stops if another one has written into
// the file since then, but it cannot notice that while it writes a part itself, nor always if the other one
// has mapped the file. So nobody should write into it meanwhile.
// progress gets a number from 0 to 1, and returns whether to go on. The parts are smaller in tests.
//
// If the computer stops in the middle, one part of the file may be missing. The file has an attribute
// then that says so, and there is a copy of the part in another file next to it. The next tidy() puts
// it back. Nobody may read the file before.
Tidied tidy(const std::string &path, const std::function<bool(double)> &progress = {}, size_t part = 8 << 20);
bool is_half_tidy(const std::string &path);

}  // namespace rowhide
