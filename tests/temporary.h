// Names for the files of tests. macOS cleans this folder up if a test fails and leaves one there.
#pragma once

#include <cstdlib>
#include <string>

// For mkstemp() or mkdtemp()
inline std::string temporary(const std::string &name) {
  const char *const folder = std::getenv("TMPDIR");
  return std::string(folder && *folder ? folder : "/tmp") + "/" + name + ".XXXXXX";
}
