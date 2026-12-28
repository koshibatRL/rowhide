// Reads and writes JSON, as much of it as the server needs.
#pragma once

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace rowhide {

struct Json {
  enum class Kind { kNull, kBool, kNumber, kText, kList, kObject };
  Kind kind = Kind::kNull;
  bool truth = false;
  double number = 0;
  std::string text;
  std::vector<Json> list;
  std::map<std::string, Json> object;

  // Throws std::runtime_error if the text is anything but one value.
  static Json parse(std::string_view text);

  // A part of an object, or null if it is not there or this is no object
  const Json *find(const std::string &name) const;
};

// The text in quotes, with escapes. It has to be valid UTF-8.
std::string quoted(std::string_view text);

// How many bytes at the start of the text are whole characters. What is not UTF-8 at all counts as
// whole, too; replace_broken() takes care of it.
size_t whole_characters(std::string_view text);
std::string replace_broken(std::string_view text);  // with U+FFFD

}  // namespace rowhide
