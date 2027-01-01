// Writes copies of a small model that the test makes itself, and compares what they have with the model.
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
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
// The model with other weights, but with the date that it had, if somebody has not written it but damaged it
void save_with_date(const std::string &path, const std::string &what) {
  struct stat about {};
  assert(stat(path.c_str(), &about) == 0);
  save(path, what);
  const timespec times[] = {about.st_atimespec, about.st_mtimespec};
  assert(utimensat(AT_FDCWD, path.c_str(), times, 0) == 0);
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
  assert(says(refusal([&] { rowhide::write_copy(file, at("copy"), 1); }), "exists already"));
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
  for (const std::string &its : {std::string(), std::string("abc")}) {
    assert(says(refused(its), "is no complete copy"));
  }
  assert(says(refused(model), "is a model"));  // and not that somebody should delete it
  std::string its = good;
  std::fill(its.begin(), its.begin() + 72, '\0');  // as if the power had gone before the end
  assert(says(refused(its), "is no complete copy"));
  assert(!refused(good.substr(0, good.size() - 1)).empty());
  assert(says(refused(good + "x"), "is damaged"));
  its = good, its[16] = '\0', its[17] = '\0';  // no runs, or more than the file has room for
  assert(says(refused(its), "is damaged"));
  its[19] = '\1';
  assert(says(refused(its), "is damaged"));
  for (const size_t place : {size_t{48}, size_t{72}, size_t{72 + 24 * 6 + 8}}) {  // the sum, or a run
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
    save_with_date(at("model"), its);
    assert(says(refusal([&] { rowhide::find_copy(Gguf(at("model")), at("copy")); }), "has other weights"));
  }
  save(at("model"), model);
  // Only one number is another one, as if somebody had changed a single expert. The date tells that something
  // may be different, and then it compares all.
  for (const size_t place : {size_t{5000}, size_t{1'500'001}, model.size() - 1}) {
    its = model, its[place] ^= 1;
    save(at("model"), its);
    assert(says(refusal([&] { rowhide::find_copy(Gguf(at("model")), at("copy")); }), "has other weights"));
  }
  save(at("model"), model);
  assert(refusal([&] { rowhide::find_copy(Gguf(at("model")), at("copy")); }).empty());

  // From here on, the date is that of the copies, so that it only looks at some places.
  for (const char *name : {"copy", "half"}) unlink(at(name).c_str());
  assert(rowhide::write_copy(Gguf(at("model")), at("copy"), 1));
  assert(rowhide::write_copy(Gguf(at("model")), at("half"), 0.5));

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

// Between the look at a copy and its use, another file gets its name, or that of the model. Nobody has compared
// that one.
void test_other_file_later(const Gguf &file, const std::string &model) {
  const std::string good = all_of(at("copy"));
  for (const char *const name : {"other", "model"}) {
    save(at("other"), good);
    const Copy found = rowhide::find_copy(file, at("other"));
    const std::string before = all_of(at(name));
    assert(unlink(at(name).c_str()) == 0);
    save(at(name), std::string(before.size(), 'x'));
    rowhide::Reader reader(at("model"), {4, 65536, 3, 0, SIZE_MAX}, &found);
    const Tensor &large = file.tensor("large.weight");
    std::string room(large.bytes, 'y');
    rowhide::Pending pending;
    reader.read({large.offset, large.bytes, room.data()}, pending, true);
    const uint64_t its = reader.bytes_of_copy();
    assert(rowhide::Reader::wait(pending, 0));
    assert(its <= large.bytes && reader.bytes_of_copy() > large.bytes / 3);
    assert(std::memcmp(room.data(), &model[large.offset], large.bytes) == 0);
    save(at(name), before);
  }
}

// It must not begin to write if too little stays free. The model is a small one: macOS copies a mapped file into
// memory when somebody empties it, so a huge file with a hole made the Mac freeze here, twice.
void test_too_large(const Gguf &file) {
  unlink(at("other").c_str());
  const auto stop = [](double) { return false; };
  assert(says(refusal([&] { rowhide::write_copy(file, at("other"), 1, stop, uint64_t{1} << 50); }),
              "GB of free space"));
  assert(!there("other"));
}

// Who stops a copy may have deleted its file before, and begun another one with the same name.
void test_another_with_its_name(const Gguf &file) {
  const auto replace = [](double) {
    unlink(at("other").c_str());
    save(at("other"), "another");
    return false;
  };
  unlink(at("other").c_str());
  assert(!rowhide::write_copy(file, at("other"), 1, replace, 0) && all_of(at("other")) == "another");
}

// A matrix without weights, but for 2^62 experts
void test_experts_of_nothing() {
  bytes = "GGUF";
  put<uint32_t>(3), put<uint64_t>(2), put<uint64_t>(0);
  put_text("w"), put<uint32_t>(1), put<uint64_t>(8), put<uint32_t>(0), put<uint64_t>(0);
  put_text("blk.0.ffn_up_exps.weight"), put<uint32_t>(3), put<uint64_t>(0), put<uint64_t>(1);
  put<uint64_t>(uint64_t{1} << 62), put<uint32_t>(0), put<uint64_t>(32);
  while (bytes.size() % 32 != 0) bytes += '\0';
  save(at("other"), bytes + std::string(32, 'x'));
  const Gguf file(at("other"));
  unlink(at("half").c_str());
  std::promise<bool> done;
  std::future<bool> comes = done.get_future();
  std::thread([&] { done.set_value(rowhide::write_copy(file, at("half"), 1, {}, 0)); }).detach();
  assert(comes.wait_for(std::chrono::seconds(20)) == std::future_status::ready && comes.get());
}

// For a model of 18 GB with 18,432 matrices, and for small ones: whatever part of 8 MB is missing in the copy,
// one of the places lies in it. And there are not many more than that needs.
void test_places() {
  constexpr uint64_t kMost = 8 << 20, kSmall = 64 * 4096;
  for (const uint64_t size : {uint64_t{1'000'003}, uint64_t{4099}, uint64_t{40'000'000}}) {
    for (const uint64_t parts : {1u, 7u, 300u, 18432u}) {
      for (const double share : {1.0, 0.5, 0.1, 0.002}) {
        if (parts * size > 20'000'000'000) continue;
        std::vector<Copy::Run> runs;
        uint64_t end = 5 * kBlock;
        for (uint64_t i = 0; i < parts; i++) {
          const uint64_t offset = 777 + i * size;
          const auto part = static_cast<uint64_t>(share * static_cast<double>(size));
          runs.push_back({offset, std::max<uint64_t>(part, 1), end + offset % kBlock});
          end = (runs.back().place + runs.back().bytes + kBlock - 1) / kBlock * kBlock;
        }
        const std::vector<uint64_t> places = rowhide::places_to_compare(runs);
        const uint64_t last = runs.back().place + runs.back().bytes, all = last - runs[0].place;
        assert(places.front() == runs[0].place && places.back() == last - 1);
        size_t run = 0;
        for (size_t i = 0; i < places.size(); i++) {
          while (places[i] >= runs[run].place + runs[run].bytes) run++;
          assert(run < runs.size() && places[i] >= runs[run].place);
          if (i > 0) assert(places[i] >= places[i - 1] && places[i] - places[i - 1] < kMost);
          if (i > 0) assert(all > kSmall * 64 || places[i] - places[i - 1] <= all / 64 + 2 * kBlock + 1);
        }
        assert(places.size() <= std::max<uint64_t>(64, all / (kMost - 4 * kBlock)) + 2);
      }
    }
  }
}

}  // namespace

int main() {
  test_places();
  assert(mkdtemp(folder.data()) != nullptr);
  std::signal(SIGABRT, [](int) { remove_all(); });  // also if an assert fails
  make("model", "tiny", 1);
  const std::string model = bytes;
  {
    const Gguf file(at("model"));
    test_shares(file, model);
    test_refusals(file);
    test_other_file_later(file, model);
    test_other_files(file, model);
    test_too_large(file);
    test_another_with_its_name(file);
  }
  test_experts_of_nothing();
  remove_all();
  std::puts("copy: ok");
}
