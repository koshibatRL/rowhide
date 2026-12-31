// Writes copies of a small model that the test makes itself, and compares what they have with the model.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cassert>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "copy.h"
#include "gguf.h"
#include "reader.h"
#include "temporary.h"

namespace {

using rowhide::Copy;
using rowhide::Gguf;
using rowhide::Tensor;

constexpr uint64_t kBlock = 4096;
std::string folder = temporary("test_copy");
std::string at(const char *name) { return folder + "/" + name; }
void remove_all() {
  for (const char *name : {"model", "other", "copy", "half", "other.tidy"}) unlink(at(name).c_str());
  rmdir(folder.c_str());
}

std::string bytes;
template <typename T>
void put(T value) { bytes.append(reinterpret_cast<const char *>(&value), sizeof(value)); }
void put_text(const std::string &text) { put<uint64_t>(text.size()), bytes += text; }

// A model of floats: a large matrix, a few numbers, and two layers with five experts
void make(const char *name, const char *title, uint32_t seed) {
  const struct { const char *name; uint64_t shape[3]; } tensors[] = {
      {"large.weight", {1000, 700, 1}}, {"small.weight", {10, 1, 1}},
      {"blk.0.ffn_up_exps.weight", {100, 333, 5}}, {"blk.1.ffn_up_exps.weight", {64, 50, 5}}};
  bytes = "GGUF";
  put<uint32_t>(3), put<uint64_t>(std::size(tensors)), put<uint64_t>(1);
  put_text("name"), put<uint32_t>(8), put_text(title);
  uint64_t offset = 0;
  std::vector<uint64_t> sizes;
  for (const auto &each : tensors) {
    put_text(each.name), put<uint32_t>(3);
    for (const uint64_t count : each.shape) put(count);
    put<uint32_t>(0), put(offset);
    sizes.push_back(each.shape[0] * each.shape[1] * each.shape[2] * 4);
    offset += (sizes.back() + 31) / 32 * 32;
  }
  std::mt19937 random(seed);
  for (const uint64_t size : sizes) {
    while (bytes.size() % 32 != 0) bytes += '\0';
    for (uint64_t i = 0; i < size; i += 4) put(static_cast<uint32_t>(random()));
  }
  std::ofstream(at(name), std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string all_of(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}
void save(const std::string &path, const std::string &what) {
  std::ofstream(path, std::ios::binary).write(what.data(), static_cast<std::streamsize>(what.size()));
}
bool there(const char *name) { return access(at(name).c_str(), F_OK) == 0; }

// What it says when it refuses, or nothing
std::string refusal(const std::function<void()> &what) {
  try {
    what();
  } catch (const std::runtime_error &error) {
    return error.what();
  }
  return "";
}
bool says(const std::string &text, const char *part) { return text.find(part) != std::string::npos; }

// Whether the copy has these bytes of the model in one piece, and what it has of them
uint64_t has(const Copy &copy, uint64_t offset) {
  for (const Copy::Run &run : copy.runs) {
    if (offset >= run.offset && offset - run.offset < run.bytes) return run.bytes - (offset - run.offset);
  }
  return 0;
}

void check_bytes(const Copy &copy, const std::string &model) {
  const std::string its = all_of(copy.path);
  uint64_t end = 0, place = 0;
  for (const Copy::Run &run : copy.runs) {
    assert(run.offset >= end && run.place >= place && run.offset % kBlock == run.place % kBlock);
    end = run.offset + run.bytes, place = run.place + run.bytes;
    assert(end <= model.size() && place <= its.size());
    assert(std::memcmp(&model[run.offset], &its[run.place], run.bytes) == 0);
  }
}

void test_shares(const Gguf &file, const std::string &model) {
  double last = 0;
  int calls = 0;
  const auto watch = [&](double part) { return assert(part > last && part <= 1), last = part, calls++, true; };
  assert(rowhide::write_copy(file, at("copy"), 1, watch) && calls >= 2 && last == 1);
  const Copy whole = rowhide::find_copy(file, at("copy"));
  check_bytes(whole, model);
  // everything that belongs to a matrix, and almost in one piece
  for (const Tensor &each : file.tensors()) assert(has(whole, each.offset) >= each.bytes);
  assert(whole.runs.size() == 1);

  assert(rowhide::write_copy(file, at("half"), 0.5));
  const Copy half = rowhide::find_copy(file, at("half"));
  check_bytes(half, model);
  uint64_t bytes_of_all = 0;
  for (const Copy::Run &run : half.runs) bytes_of_all += run.bytes;
  uint64_t wanted = 0;
  for (const Tensor &each : file.tensors()) {
    const uint64_t count = each.name.find("_exps.") != std::string::npos ? 5 : 1, size = each.bytes / count;
    for (uint64_t i = 0; i < count; i++) {
      const uint64_t from = each.offset + i * size, to = (from + size / 2) / kBlock * kBlock;
      const uint64_t part = to > from ? to - from : 0;  // of those that are small, nothing
      assert(has(half, from) == part);
      wanted += part;
    }
  }
  assert(bytes_of_all == wanted && all_of(at("half")).size() < model.size() * 6 / 10);

  // And the reader gets the same from there
  std::string room(model.size(), 'x');
  for (const Copy *copy : {&whole, &half}) {
    rowhide::Reader reader(at("model"), {4, 65536, 3, 0, SIZE_MAX}, copy);
    reader.divide(1);
    for (const Tensor &each : file.tensors()) {
      rowhide::Pending pending;
      reader.read({each.offset, each.bytes, &room[each.offset]}, pending, true);
      assert(rowhide::Reader::wait(pending, 0));
      assert(std::memcmp(&room[each.offset], &model[each.offset], each.bytes) == 0);
    }
    assert(reader.bytes_of_copy() > 0);
  }
}

void test_refusals(const Gguf &file) {
  for (const double share : {0.0, -0.5, 1.01, std::nan("")}) {
    assert(says(refusal([&] { rowhide::write_copy(file, at("other"), share); }), "a share"));
  }
  assert(says(refusal([&] { rowhide::write_copy(file, at("other"), 1e-9); }), "is nothing"));
  assert(!there("other"));
  const std::string before = all_of(at("copy"));
  assert(says(refusal([&] { rowhide::write_copy(file, at("copy"), 1); }), "exists"));
  assert(all_of(at("copy")) == before);  // nobody loses a file
  assert(says(refusal([&] { rowhide::write_copy(file, at("none/copy"), 1); }), "cannot open"));
  // stopped at once, and while it compares
  for (const double stop : {0.0, 0.9}) {
    assert(!rowhide::write_copy(file, at("other"), 1, [&](double part) { return part < stop; }));
    assert(!there("other"));
  }
  // While it writes and compares, something happens after this part of the work.
  const auto after = [&](double part, const std::function<void()> &what) {
    bool done = false;
    return refusal([&] {
      rowhide::write_copy(file, at("other"), 1, [&](double now) {
        if (now >= part && !done) what(), done = true;
        return true;
      });
      assert(done);
    });
  };
  assert(says(after(0, [] { throw std::runtime_error("no"); }), "no") && !there("other"));
  const std::string model = all_of(at("model"));
  assert(says(after(0.5, [&] {  // the SSD keeps something else than it got
    const int its = open(at("other").c_str(), O_WRONLY);
    assert(pwrite(its, "wrong", 5, 2'000'000) == 5 && fsync(its) == 0 && close(its) == 0);
  }), "does not give back"));
  assert(!there("other"));
  assert(says(after(0.5, [&] { save(at("model"), model); }), "has changed meanwhile") && !there("other"));
  // Whoever finds it before the end, for example because the power has gone, must not take it for complete.
  for (const double part : {0.5, 1.0}) {
    std::string said;
    assert(after(part, [&] { said = refusal([&] { rowhide::find_copy(file, at("other")); }); }).empty());
    assert(says(said, "is no complete copy") && unlink(at("other").c_str()) == 0);
  }
}

// What is not a complete copy of this model must not be used.
void test_other_files(const Gguf &file, const std::string &model) {
  const std::string good = all_of(at("half"));
  const auto refused = [&](const std::string &its) {
    save(at("other"), its);
    return refusal([&] { rowhide::find_copy(file, at("other")); });
  };
  assert(refused(good).empty());
  for (const std::string &its : {std::string(), std::string("abc"), model}) {
    assert(says(refused(its), "is no complete copy"));
  }
  std::string its = good;
  std::fill(its.begin(), its.begin() + 64, '\0');  // as if the power had gone before the end
  assert(says(refused(its), "is no complete copy"));
  assert(says(refused(good.substr(0, good.size() - 1)), "is damaged"));
  assert(says(refused(good + "x"), "is damaged"));
  its = good, its[16] = '\0', its[17] = '\0';  // no runs, or more than the file has room for
  assert(says(refused(its), "is damaged"));
  its[19] = '\1';
  assert(says(refused(its), "is damaged"));
  for (const size_t place : {size_t{40}, size_t{64}, size_t{64 + 24 * 6 + 8}}) {  // the sum, or a run
    its = good, its[place] ^= 1;
    assert(says(refused(its), "another model, or damaged"));
  }
  assert(!refusal([&] { rowhide::find_copy(file, at("none")); }).empty());

  // Other settings, other weights, and another size
  save(at("other"), good);
  for (const auto &[title, seed, what] : {std::tuple{"tinY", 1u, "another model, or damaged"},
                                          std::tuple{"tiny", 2u, "has other weights"}}) {
    make("model", title, seed);
    const Gguf changed(at("model"));
    assert(says(refusal([&] { rowhide::find_copy(changed, at("other")); }), what));
  }
  make("model", "tiny, but longer", 1);
  assert(says(refusal([&] { rowhide::find_copy(Gguf(at("model")), at("other")); }), "copy of another model"));
  // One matrix is another one, for example in a model that somebody has trained further
  for (const size_t from : {size_t{3'000'000}, size_t{1'000'000}}) {
    its = model;
    for (size_t i = 0; i < 200'000; i++) its[from + i] ^= 1;
    save(at("model"), its);
    assert(says(refusal([&] { rowhide::find_copy(Gguf(at("model")), at("copy")); }), "has other weights"));
  }
  save(at("model"), model);
  assert(refusal([&] { rowhide::find_copy(Gguf(at("model")), at("copy")); }).empty());

  // A gap: anywhere, if it has a part in 50 of the copy, and at the end already if it has one block
  const std::string whole = all_of(at("copy"));
  const size_t head = 4096, gap = (whole.size() - head) / 50;
  for (size_t from = head; from + gap <= whole.size(); from += gap / 2) {
    its = whole, std::fill_n(its.begin() + static_cast<std::ptrdiff_t>(from), gap, '\0');
    assert(says(refused(its), "has other weights"));
  }
  its = whole, std::fill(its.end() - 4096, its.end(), '\0');
  assert(says(refused(its), "has other weights"));
  // rowhide tidy moves the parts of any file. If it was stopped, one of them may be missing.
  assert(refused(whole).empty());
  save(at("other.tidy"), "");
  assert(says(refused(whole), "is not whole") && unlink(at("other.tidy").c_str()) == 0);
}

}  // namespace

int main() {
  assert(mkdtemp(folder.data()) != nullptr);
  std::signal(SIGABRT, [](int) { remove_all(); });  // also if an assert fails
  make("model", "tiny", 1);
  const std::string model = bytes;
  {
    const Gguf file(at("model"));
    test_shares(file, model);
    test_refusals(file);
    test_other_files(file, model);
  }
  remove_all();
  std::puts("copy: ok");
}
