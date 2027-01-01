#include "gguf.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "file.h"

namespace rowhide {
namespace {

enum Kind : uint32_t {
  kU8, kI8, kU16, kI16, kU32, kI32, kFloat, kBool, kText, kList, kU64, kI64, kDouble
};

size_t bytes_of(uint32_t kind) {
  switch (kind) {
    case kU8: case kI8: case kBool: return 1;
    case kU16: case kI16: return 2;
    case kU32: case kI32: case kFloat: return 4;
    case kU64: case kI64: case kDouble: return 8;
    default: throw std::runtime_error("a setting of an unknown kind");
  }
}

// Walks through the head of the file, never beyond the end, and reads it into memory on the way. A view of a
// text is good until the next step.
//
// The file is not mapped. If somebody empties a mapped file, a private mapping makes macOS copy all of it into
// memory first, and with a shared one, the next look at it ends the program.
class Cursor {
 public:
  Cursor(const File &file, std::vector<char> &head) : file_(file), head_(head) {}

  size_t skip(size_t bytes) {
    constexpr size_t kAtFirst = 1 << 20, kMost = 1 << 28;
    if (bytes > file_.size() - at_) throw std::runtime_error("the file ends too early");
    const size_t was = at_, had = head_.size();
    at_ += bytes;
    if (at_ > kMost) throw std::runtime_error("more than 256 MB of settings");
    if (at_ > had) {
      head_.resize(std::min<size_t>(std::max({at_, 2 * had, kAtFirst}), file_.size()));
      file_.read(head_.data() + had, head_.size() - had, had);
    }
    return was;
  }
  template <typename T>
  T take() {
    T found;
    const size_t at = skip(sizeof(T));
    std::memcpy(&found, head_.data() + at, sizeof(T));
    return found;
  }
  std::string_view text() {
    const auto length = take<uint64_t>();
    const size_t at = skip(length);
    return {head_.data() + at, length};
  }
  size_t at() const { return at_; }

 private:
  const File &file_;
  std::vector<char> &head_;
  size_t at_ = 0;
};

}  // namespace

size_t row_bytes(Format format, int64_t weights) {
  int64_t block = 1;
  size_t bytes = 0;
  switch (format) {
    case Format::kF32: case Format::kI32: bytes = 4; break;
    case Format::kF16: bytes = 2; break;
    case Format::kQ4K: block = 256, bytes = 144; break;
    case Format::kQ6K: block = 256, bytes = 210; break;
    default:
      throw std::runtime_error("unknown format " + std::to_string(static_cast<uint32_t>(format)) +
                               "; only files in Q4_K_M work");
  }
  if (weights < 0 || weights % block != 0) throw std::runtime_error("a row ends within a block");
  if (weights >> 40 != 0) throw std::runtime_error("a row is too long");
  return static_cast<size_t>(weights / block) * bytes;
}

Gguf::Gguf(const std::string &path) : path_(path) {
  const File file(path, O_RDONLY);
  about_ = file.about, size_ = file.size();
  try {
    Cursor cursor(file, head_);
    if (cursor.take<uint32_t>() != 0x46554747) throw std::runtime_error("not a GGUF file");
    if (const auto version = cursor.take<uint32_t>(); version != 2 && version != 3) {
      throw std::runtime_error("an unknown version of GGUF");
    }
    const auto count = cursor.take<uint64_t>(), settings = cursor.take<uint64_t>();
    for (uint64_t i = 0; i < settings; i++) {
      const std::string key(cursor.text());
      Value value{cursor.take<uint32_t>(), 0, 1, 0};
      if (value.kind == kList) {
        value.of = cursor.take<uint32_t>();
        value.count = cursor.take<uint64_t>();
      }
      value.at = cursor.at();
      const uint32_t kind = value.kind == kList ? value.of : value.kind;
      if (kind == kText) {
        for (uint64_t j = 0; j < value.count; j++) cursor.text();
      } else {
        const size_t each = bytes_of(kind);
        if (value.count > size_ / each) throw std::runtime_error("the file ends too early");
        cursor.skip(value.count * each);
      }
      settings_[key] = value;
    }
    for (uint64_t i = 0; i < count; i++) {
      Tensor tensor{std::string(cursor.text()), Format::kF32, {1, 1, 1, 1}, 0, 0};
      const auto dimensions = cursor.take<uint32_t>();
      if (dimensions > 4) throw std::runtime_error("a tensor with too many dimensions");
      for (uint32_t d = 0; d < dimensions; d++) {
        tensor.shape[d] = cursor.take<int64_t>();
        if (tensor.shape[d] < 0) throw std::runtime_error("a tensor with a negative size");
      }
      tensor.format = static_cast<Format>(cursor.take<uint32_t>());
      tensor.offset = cursor.take<uint64_t>();
      if (!places_.emplace(tensor.name, tensors_.size()).second) {
        throw std::runtime_error(tensor.name + " is there twice");
      }
      tensors_.push_back(std::move(tensor));
    }
    const auto align = has("general.alignment")
                           ? static_cast<uint64_t>(integer("general.alignment")) : 32;
    if (align == 0) throw std::runtime_error("no alignment");
    const uint64_t start = (cursor.at() + align - 1) / align * align;
    for (Tensor &tensor : tensors_) {
      const auto &shape = tensor.shape;
      unsigned __int128 bytes = row_bytes(tensor.format, shape[0]);
      for (int d = 1; d < 4; d++) {
        bytes *= static_cast<uint64_t>(shape[static_cast<size_t>(d)]);
        if (bytes > size_) throw std::runtime_error(tensor.name + " does not fit into the file");
      }
      tensor.bytes = static_cast<uint64_t>(bytes);
      if (start > size_ || tensor.offset > size_ - start ||
          tensor.bytes > size_ - start - tensor.offset) {
        throw std::runtime_error(tensor.name + " does not fit into the file");
      }
      tensor.offset += start;
    }
    // They follow each other without gaps, and the last one ends the file. If not, a size or a
    // format is wrong, and the numbers would mean something else.
    std::vector<const Tensor *> sorted;
    for (const Tensor &tensor : tensors_) sorted.push_back(&tensor);
    std::sort(sorted.begin(), sorted.end(), [](const Tensor *a, const Tensor *b) {
      return std::pair(a->offset, a->bytes) < std::pair(b->offset, b->bytes);
    });
    uint64_t at = start;
    for (const Tensor *tensor : sorted) {
      if (tensor->offset != at) {
        throw std::runtime_error(tensor->name + " does not begin where the one before it ends");
      }
      at = (tensor->offset + tensor->bytes + align - 1) / align * align;
    }
    if (!sorted.empty() && size_ > at) throw std::runtime_error("there is more after the tensors");
    head_.resize(cursor.at()), head_.shrink_to_fit();
  } catch (const std::exception &error) {
    throw std::runtime_error(path + ": " + error.what());
  }
}

const Tensor *Gguf::find(const std::string &name) const {
  const auto found = places_.find(name);
  return found == places_.end() ? nullptr : &tensors_[found->second];
}

const Tensor &Gguf::tensor(const std::string &name) const {
  const Tensor *found = find(name);
  if (found == nullptr) throw std::runtime_error(path_ + ": no tensor " + name);
  return *found;
}

bool Gguf::has(const std::string &key) const { return settings_.count(key) > 0; }

std::vector<std::string> Gguf::settings() const {
  std::vector<std::string> names;
  for (const auto &each : settings_) names.push_back(each.first);
  return names;
}

const Gguf::Value &Gguf::value(const std::string &key) const {
  const auto found = settings_.find(key);
  if (found == settings_.end()) throw std::runtime_error(path_ + ": no setting " + key);
  return found->second;
}

int64_t Gguf::integer_at(uint32_t kind, size_t at) const {
  const auto as = [&](auto example) {
    std::memcpy(&example, head_.data() + at, sizeof(example));
    return static_cast<int64_t>(example);
  };
  switch (kind) {
    case kU8: case kBool: return as(uint8_t{});
    case kI8: return as(int8_t{});
    case kU16: return as(uint16_t{});
    case kI16: return as(int16_t{});
    case kU32: return as(uint32_t{});
    case kI32: return as(int32_t{});
    case kU64: return as(uint64_t{});
    case kI64: return as(int64_t{});
    default: throw std::runtime_error(path_ + ": a setting is not an integer");
  }
}

int64_t Gguf::integer(const std::string &key) const {
  const Value &found = value(key);
  return integer_at(found.kind, found.at);
}

double Gguf::real(const std::string &key) const {
  const Value &found = value(key);
  if (found.kind == kFloat) {
    float number;
    std::memcpy(&number, head_.data() + found.at, sizeof(number));
    return static_cast<double>(number);
  }
  if (found.kind == kDouble) {
    double number;
    std::memcpy(&number, head_.data() + found.at, sizeof(number));
    return number;
  }
  return static_cast<double>(integer_at(found.kind, found.at));
}

std::string_view Gguf::text(const std::string &key) const {
  const Value &found = value(key);
  if (found.kind != kText) throw std::runtime_error(path_ + ": " + key + " is not a text");
  uint64_t length;
  std::memcpy(&length, head_.data() + found.at, sizeof(length));
  return {head_.data() + found.at + sizeof(length), length};
}

std::vector<int64_t> Gguf::integers(const std::string &key) const {
  const Value &found = value(key);
  if (found.kind != kList) return {integer_at(found.kind, found.at)};
  std::vector<int64_t> numbers;
  if (found.of == kText) throw std::runtime_error(path_ + ": " + key + " is a list of texts");
  for (uint64_t i = 0; i < found.count; i++) {
    numbers.push_back(integer_at(found.of, found.at + i * bytes_of(found.of)));
  }
  return numbers;
}

std::vector<std::string_view> Gguf::texts(const std::string &key) const {
  const Value &found = value(key);
  if (found.kind != kList || found.of != kText) {
    throw std::runtime_error(path_ + ": " + key + " is not a list of texts");
  }
  std::vector<std::string_view> all;
  size_t at = found.at;
  for (uint64_t i = 0; i < found.count; i++) {
    uint64_t length;
    std::memcpy(&length, head_.data() + at, sizeof(length));
    all.emplace_back(head_.data() + at + sizeof(length), length);
    at += sizeof(length) + length;
  }
  return all;
}

}  // namespace rowhide
