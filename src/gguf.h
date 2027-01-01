// Reads the head of a GGUF file: its settings and where its tensors are.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "file.h"

namespace rowhide {

// The numbers of the formats in the file.
enum class Format : uint32_t { kF32 = 0, kF16 = 1, kQ4K = 12, kQ6K = 14, kI32 = 26 };

// Bytes of a row with so many weights. Throws for a format or a width that we do not know.
size_t row_bytes(Format format, int64_t weights);

struct Tensor {
  std::string name;
  Format format;
  std::array<int64_t, 4> shape;  // the first is the length of a row
  uint64_t offset;               // from the start of the file
  uint64_t bytes;
};

class Gguf {
 public:
  explicit Gguf(const std::string &path);  // throws std::runtime_error
  Gguf(const Gguf &) = delete;
  Gguf &operator=(const Gguf &) = delete;

  const std::string &path() const { return file_.path; }
  const struct stat &about() const { return file_.about; }  // when it was opened
  const std::vector<Tensor> &tensors() const { return tensors_; }
  const Tensor *find(const std::string &name) const;  // null if there is none
  const Tensor &tensor(const std::string &name) const;  // throws if there is none

  // Settings. These throw if there is none, or one of another kind.
  bool has(const std::string &key) const;
  std::vector<std::string> settings() const;  // the names of all
  int64_t integer(const std::string &key) const;  // booleans too
  double real(const std::string &key) const;
  std::string_view text(const std::string &key) const;
  std::vector<int64_t> integers(const std::string &key) const;  // one value gives one
  std::vector<std::string_view> texts(const std::string &key) const;

 private:
  struct Value {
    uint32_t kind;
    uint32_t of;     // the kind of the elements of a list
    uint64_t count;  // elements of a list, otherwise 1
    size_t at;       // where the first one is
  };
  const Value &value(const std::string &key) const;
  int64_t integer_at(uint32_t kind, size_t at) const;

  File file_;  // stays open, as `rowhide tidy` may not begin while a program waits with the model that it chose
  std::vector<char> head_;  // of the file, without the weights; views point into it
  size_t size_ = 0;
  std::unordered_map<std::string, Value> settings_;
  std::vector<Tensor> tensors_;
  std::unordered_map<std::string, size_t> places_;
};

}  // namespace rowhide
