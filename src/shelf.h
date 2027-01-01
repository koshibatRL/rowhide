// Keeps on the SSD what the model remembers of texts, so that it can go on with one of them later,
// also after the program has ended, without reading it again. A text is cut into blocks of BLOCK
// tokens. The name of a block depends on all tokens up to its end. So texts that begin alike share
// their first blocks, and no file ever changes.
#pragma once

#include <sys/stat.h>

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace rowhide {

// Changes with the file
std::string mark_of(const struct stat &about);
std::string mark_of_file(const std::string &path);  // throws std::runtime_error

class Shelf {
 public:
  // Where the model has the numbers of a block. Several threads may write into them.
  using Memory = std::function<std::vector<std::span<char>>(int block)>;

  // Makes the folder if there is none. All its files together get at most so many bytes; those that
  // nobody has used for the longest time go first. The mark says what the numbers depend on, besides
  // the tokens: files with another mark are not found. Throws std::runtime_error.
  Shelf(const std::string &folder, uint64_t most, const std::string &mark);

  // Blocks of the text that are there, from the first on without a gap.
  int find(std::span<const int> tokens) const;

  // Brings blocks into the memory. If a file is damaged or gone, it stops there. Returns the first
  // block that is not in the memory now.
  int load(std::span<const int> tokens, int from, int to, const Memory &memory);

  // Writes all whole blocks of the text that are not there yet. Throws std::runtime_error, for
  // example if the disk is full.
  void save(std::span<const int> tokens, const Memory &memory);

 private:
  using Name = std::array<unsigned char, 32>;
  struct File {
    uint64_t bytes;
    int64_t used;  // when, in nanoseconds
  };

  std::vector<Name> names(std::span<const int> tokens) const;  // of the whole blocks
  std::string path(const Name &name) const;
  void use(const std::vector<Name> &all, size_t count);
  void remove(const std::string &file);

  std::string folder_;
  uint64_t most_, sum_ = 0;  // bytes
  Name first_;
  std::unordered_map<std::string, File> files_;  // by path
};

}  // namespace rowhide
