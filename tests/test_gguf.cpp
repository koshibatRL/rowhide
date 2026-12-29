// Compares the reader of GGUF files with facts about small files that it writes itself.
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>

#include "gguf.h"
#include "temporary.h"

namespace {

std::string bytes;
template <typename T>
void put(T value) { bytes.append(reinterpret_cast<const char *>(&value), sizeof(value)); }
void put_text(const std::string &text) { put<uint64_t>(text.size()), bytes += text; }

void make(uint64_t rows) {
  bytes = "GGUF";
  put<uint32_t>(3), put<uint64_t>(2), put<uint64_t>(5);
  put_text("name"), put<uint32_t>(8), put_text("tiny");
  put_text("count"), put<uint32_t>(4), put<uint32_t>(7);
  put_text("eps"), put<uint32_t>(6), put<float>(0.5f);
  put_text("heads"), put<uint32_t>(9), put<uint32_t>(5), put<uint64_t>(2), put<int32_t>(0);
  put<int32_t>(-8);
  put_text("words"), put<uint32_t>(9), put<uint32_t>(8), put<uint64_t>(2), put_text("a");
  put_text("");
  put_text("w"), put<uint32_t>(2), put<uint64_t>(256), put<uint64_t>(rows), put<uint32_t>(12);
  put<uint64_t>(0);
  put_text("n"), put<uint32_t>(1), put<uint64_t>(3), put<uint32_t>(0), put<uint64_t>(288);
  while (bytes.size() % 32 != 0) bytes += '\0';
  bytes.append(288 + 12, 'x');
}

bool throws(const std::function<void()> &what) {
  try {
    what();
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  std::string path = temporary("test_gguf");
  close(mkstemp(path.data()));
  const auto save = [&](size_t size) {
    std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(size));
  };
  make(2);
  save(bytes.size());
  {
    const rowhide::Gguf file(path);
    assert(file.text("name") == "tiny" && file.integer("count") == 7 && file.real("eps") == 0.5);
    assert((file.integers("heads") == std::vector<int64_t>{0, -8}));
    assert(file.integers("count") == std::vector<int64_t>{7});
    assert(file.texts("words").size() == 2 && file.texts("words")[0] == "a");
    const rowhide::Tensor &w = file.tensor("w");
    assert(w.bytes == 288 && w.offset == bytes.size() - 300 && w.shape[1] == 2 && w.shape[2] == 1);
    assert(file.tensor("n").bytes == 12 && file.find("other") == nullptr);
    assert(throws([&] { file.integer("name"); }) && throws([&] { file.text("absent"); }));
  }
  for (size_t size = 1; size < bytes.size(); size += 7) {  // a file that ends too early
    save(size);
    assert(throws([&] { rowhide::Gguf file(path); }));
  }
  make(3);  // more rows than the file has
  save(bytes.size());
  assert(throws([&] { rowhide::Gguf file(path); }));
  make(uint64_t{1} << 62);
  save(bytes.size());
  assert(throws([&] { rowhide::Gguf file(path); }));
  std::remove(path.c_str());
  std::puts("gguf: ok");
}
