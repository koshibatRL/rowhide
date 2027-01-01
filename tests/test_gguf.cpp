// Compares the reader of GGUF files with facts about small files that it writes itself.
#include <mach/mach.h>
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

int copied_pages() {
  task_events_info_data_t about{};
  mach_msg_type_number_t count = TASK_EVENTS_INFO_COUNT;
  assert(task_info(mach_task_self(), TASK_EVENTS_INFO, reinterpret_cast<task_info_t>(&about), &count) == 0);
  return about.cow_faults;
}

// Millions of bytes of settings, which are read in several steps
void test_long(const std::string &path) {
  constexpr size_t kTexts = 400000;
  bytes = "GGUF";
  put<uint32_t>(3), put<uint64_t>(1), put<uint64_t>(1);
  put_text("words"), put<uint32_t>(9), put<uint32_t>(8), put<uint64_t>(kTexts);
  for (size_t i = 0; i < kTexts; i++) put_text(std::to_string(i));
  put_text("w"), put<uint32_t>(1), put<uint64_t>(3), put<uint32_t>(0), put<uint64_t>(0);
  while (bytes.size() % 32 != 0) bytes += '\0';
  const size_t head = bytes.size();
  bytes.append(12, 'x');
  assert(head > 4 << 20);
  std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  assert(!throws([&] { rowhide::Gguf file(path); }));
  const rowhide::Gguf file(path);
  const auto words = file.texts("words");
  assert(words.size() == kTexts && file.tensor("w").offset == head);
  for (size_t i = 0; i < kTexts; i++) assert(words[i] == std::to_string(i));
}

// A broken file must not make us read all of it into memory. This one has 300 MB, nearly all of them a hole.
void test_too_long(const std::string &path) {
  bytes = "GGUF";
  put<uint32_t>(3), put<uint64_t>(0), put<uint64_t>(1);
  put_text("numbers"), put<uint32_t>(9), put<uint32_t>(0), put<uint64_t>(290'000'000);
  std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  assert(truncate(path.c_str(), 300'000'000) == 0);
  std::string said;
  try {
    const rowhide::Gguf file(path);
  } catch (const std::runtime_error &error) {
    said = error.what();
  }
  assert(said.find("more than 256 MB of settings") != std::string::npos);
}

// Somebody writes another file over the model while it is open. The settings stay, and macOS must not copy the
// old weights into memory first, as they can be larger than that. Here they have 16 MB, which are 1,024 pages.
void test_overwritten(const std::string &path) {
  bytes = "GGUF";
  put<uint32_t>(3), put<uint64_t>(1), put<uint64_t>(1);
  put_text("name"), put<uint32_t>(8), put_text("tiny");
  put_text("w"), put<uint32_t>(2), put<uint64_t>(1 << 20), put<uint64_t>(4), put<uint32_t>(0), put<uint64_t>(0);
  while (bytes.size() % 32 != 0) bytes += '\0';
  std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  assert(truncate(path.c_str(), static_cast<off_t>(bytes.size()) + (16 << 20)) == 0);
  const rowhide::Gguf file(path);
  const int before = copied_pages();
  std::ofstream(path, std::ios::binary) << "another";
  assert(copied_pages() - before < 100);
  assert(file.text("name") == "tiny" && file.tensor("w").bytes == 16 << 20);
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
  test_long(path);
  test_too_long(path);
  test_overwritten(path);
  std::remove(path.c_str());
  std::puts("gguf: ok");
}
