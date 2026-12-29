// Does the shelf give back what it got, and nothing else?
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "shared.h"
#include "shelf.h"
#include "temporary.h"

using rowhide::Shelf;

namespace {

constexpr int kBlocks = 6;
constexpr uint64_t kOwn = 16384;  // bytes of a file besides the numbers
std::mt19937 random_number(7);
std::string home;

// What a model would have in its memory: pieces of several sizes for each block.
struct Numbers {
  std::vector<std::vector<std::vector<char>>> of;  // block, piece

  explicit Numbers(bool random) {
    for (int b = 0; b < kBlocks; b++) {
      auto &pieces = of.emplace_back();
      for (const size_t bytes : {131072u, 16384u, 131072u, 72u, 7u}) {
        pieces.emplace_back(bytes);
        for (char &byte : pieces.back()) byte = random ? static_cast<char>(random_number()) : 1;
      }
    }
  }
  std::vector<std::span<char>> pieces(int block) {
    std::vector<std::span<char>> all;
    for (std::vector<char> &piece : of.at(static_cast<size_t>(block))) all.emplace_back(piece);
    return all;
  }
  Shelf::Memory memory() {
    return [this](int block) { return pieces(block); };
  }
};
constexpr uint64_t kFile = kOwn + 131072 + 16384 + 131072 + 72 + 7;

std::vector<int> text(size_t tokens) {
  std::vector<int> all(tokens);
  for (int &token : all) token = static_cast<int>(random_number() % 1000);
  return all;
}

std::vector<std::string> files(const std::string &folder) {
  std::vector<std::string> all;
  DIR *const list = opendir(folder.c_str());
  assert(list);
  while (const dirent *entry = readdir(list)) {
    if (entry->d_name[0] != '.') all.push_back(folder + "/" + entry->d_name);
  }
  closedir(list);
  std::sort(all.begin(), all.end());
  return all;
}

std::string refusal(const std::function<void()> &work) {
  try {
    work();
  } catch (const std::runtime_error &error) {
    return error.what();
  }
  return "";
}

void test_going_on() {
  const std::string folder = home + "/a/b/c";
  const std::vector<int> tokens = text(3 * BLOCK + 100);
  Numbers written(true);
  {
    Shelf shelf(folder, 1 << 30, "a model");
    assert(shelf.find(tokens) == 0);
    shelf.save(std::span(tokens).first(BLOCK - 1), written.memory());  // nothing whole
    assert(files(folder).empty());
    shelf.save(tokens, written.memory());
    assert(shelf.find(tokens) == 3 && files(folder).size() == 3);
  }
  struct stat info;
  assert(stat(folder.c_str(), &info) == 0 && (info.st_mode & 0777) == 0700);
  for (const std::string &file : files(folder)) {
    assert(stat(file.c_str(), &info) == 0 && (info.st_mode & 0777) == 0600);
    assert(static_cast<uint64_t>(info.st_size) == kFile);
  }

  Shelf shelf(folder, 1 << 30, "a model");
  assert(shelf.find(tokens) == 3 && shelf.find(std::span(tokens).first(2 * BLOCK)) == 2);
  Numbers found(false);
  assert(shelf.load(tokens, 1, 3, found.memory()) == 3);
  const Numbers nothing(false);
  assert(found.of[0] == nothing.of[0] && found.of[3] == nothing.of[3]);
  assert(found.of[1] == written.of[1] && found.of[2] == written.of[2]);

  // another text with the same beginning
  std::vector<int> other = tokens;
  other[BLOCK + 5]++;
  assert(shelf.find(other) == 1);
  Numbers more(true);
  more.of[0] = written.of[0];
  shelf.save(other, more.memory());
  assert(files(folder).size() == 5 && shelf.find(other) == 3 && shelf.find(tokens) == 3);
  assert(shelf.load(other, 0, 3, found.memory()) == 3 && found.of[2] == more.of[2]);
  assert(shelf.load(tokens, 0, 3, found.memory()) == 3 && found.of[2] == written.of[2]);
  // The third block has the same tokens in both. It must not count without those before.
  assert(shelf.find(std::span(tokens).subspan(2 * BLOCK)) == 0);

  assert(Shelf(folder, 1 << 30, "another model").find(tokens) == 0);
}

void test_damage() {
  const std::string folder = home + "/damage";
  const std::vector<int> tokens = text(4 * BLOCK);
  Numbers written(true);
  for (int i = 0; i < 60; i++) {
    {
      Shelf shelf(folder, 1 << 30, "a model");
      shelf.save(tokens, written.memory());
      assert(shelf.find(tokens) == 4);
    }
    const std::string file = files(folder)[random_number() % 4];
    if (i % 4 == 0) {
      assert(truncate(file.c_str(), static_cast<off_t>(random_number() % kFile)) == 0);
    } else {
      // One bit, in what the head says or in the numbers. The rest of the page is empty. The kind, the
      // size, the sum, the name before and the tokens begin here; each of them has its turn.
      constexpr size_t kBegin[] = {0, 8, 16, 24, 56, 56 + BLOCK * 4};
      const size_t which = static_cast<size_t>(i / 4) % 5;
      const size_t place = i % 4 == 1
                               ? kBegin[which] + random_number() % (kBegin[which + 1] - kBegin[which])
                               : kOwn + random_number() % (kFile - kOwn);
      std::fstream change(file, std::ios::in | std::ios::out | std::ios::binary);
      change.seekg(static_cast<std::streamoff>(place));
      const char byte = static_cast<char>(change.get() ^ (1 << random_number() % 8));
      change.seekp(static_cast<std::streamoff>(place));
      change.put(byte);
    }
    Shelf shelf(folder, 1 << 30, "a model");
    assert(shelf.find(tokens) == 4);
    Numbers found(false);
    const int end = shelf.load(tokens, 0, 4, found.memory());
    assert(end < 4 && shelf.find(tokens) == end && files(folder).size() == 3);
    for (int b = 0; b < end; b++) {
      assert(found.of[static_cast<size_t>(b)] == written.of[static_cast<size_t>(b)]);
    }
    for (const std::vector<char> &piece : found.of[static_cast<size_t>(end)]) {
      assert(std::count(piece.begin(), piece.end(), 0) == static_cast<ptrdiff_t>(piece.size()));
    }
  }

  // two files that have changed places
  Shelf(folder, 1 << 30, "a model").save(tokens, written.memory());
  const std::vector<std::string> all = files(folder);
  assert(rename(all[0].c_str(), (home + "/x").c_str()) == 0);
  assert(rename(all[1].c_str(), all[0].c_str()) == 0);
  assert(rename((home + "/x").c_str(), all[1].c_str()) == 0);
  Shelf shelf(folder, 1 << 30, "a model");
  Numbers found(false);
  assert(shelf.load(tokens, 0, 4, found.memory()) < 4 && files(folder).size() == 2);

  // files that have gone since
  shelf.save(tokens, written.memory());
  for (const std::string &file : files(folder)) unlink(file.c_str());
  assert(shelf.find(tokens) == 4 && shelf.load(tokens, 0, 4, found.memory()) == 0);
  assert(shelf.find(tokens) == 0);
  shelf.save(tokens, written.memory());
  assert(shelf.load(tokens, 0, 4, found.memory()) == 4 && found.of == [&] {
    Numbers same = found;
    for (size_t b = 0; b < 4; b++) same.of[b] = written.of[b];
    return same.of;
  }());
}

void test_limit() {
  const std::string folder = home + "/limit";
  Numbers written(true);
  const std::vector<int> a = text(2 * BLOCK), b = text(2 * BLOCK), c = text(2 * BLOCK),
                         d = text(kBlocks * BLOCK);
  {
    Shelf shelf(folder, 5 * kFile, "a model");
    shelf.save(a, written.memory());
    shelf.save(b, written.memory());
    shelf.save(c, written.memory());  // only one more fits: the end of a goes, not its beginning
    assert(files(folder).size() == 5 && shelf.find(a) == 1 && shelf.find(b) == 2 && shelf.find(c) == 2);
    Numbers found(false);
    assert(shelf.load(b, 0, 2, found.memory()) == 2);
  }
  usleep(2000);
  // Another day it still knows the order. b was the last one.
  Shelf shelf(folder, 5 * kFile, "a model");
  shelf.save(std::span(d).first(3 * BLOCK), written.memory());
  assert(files(folder).size() == 5 && shelf.find(a) == 0 && shelf.find(c) == 0);
  assert(shelf.find(b) == 2 && shelf.find(d) == 3);
  shelf.save(d, written.memory());  // more than fits
  assert(files(folder).size() == 5 && shelf.find(b) == 0 && shelf.find(d) == 5);
  shelf.save(d, written.memory());
  assert(files(folder).size() == 5 && shelf.find(d) == 5);
  Shelf small(folder, kFile - 1, "a model");
  // The limit has changed, and holds for what is there, too. Nothing fits any more, so it says that.
  assert(refusal([&] { small.save(a, written.memory()); }).find("too small") != std::string::npos);
  assert(small.find(a) == 0 && files(folder).empty());

  // Two models share a folder, and its limit.
  Shelf(folder, 5 * kFile, "a model").save(d, written.memory());
  Shelf other(folder, 5 * kFile, "another model");
  other.save(a, written.memory());
  assert(files(folder).size() == 5 && other.find(a) == 2);
  assert(Shelf(folder, 5 * kFile, "a model").find(d) == 3);
}

void test_folder() {
  const std::string folder = home + "/folder";
  Numbers written(true);
  const std::vector<int> tokens = text(BLOCK);
  Shelf(folder, 1 << 30, "a model").save(tokens, written.memory());
  const std::string file = files(folder).at(0);
  std::ofstream(folder + "/notes") << "of someone else";
  std::ofstream(file + ".new") << "a program that ended too early";
  Shelf shelf(folder, 1, "a model");
  assert(files(folder).size() == 2 && access((folder + "/notes").c_str(), F_OK) == 0);
  assert(shelf.find(tokens) == 1);

  if (geteuid() != 0) {
    Shelf closed(folder, 1 << 30, "a model");
    assert(chmod(folder.c_str(), 0500) == 0);
    const std::string said = refusal([&] { closed.save(text(BLOCK), written.memory()); });
    assert(said.find("Permission denied") != std::string::npos);
    assert(chmod(folder.c_str(), 0700) == 0 && files(folder).size() == 2);
  }
  assert(!refusal([&] { Shelf(folder + "/notes", 1, ""); }).empty());
  assert(!refusal([&] { Shelf(folder + "/notes/more", 1, ""); }).empty());

  const std::string model = home + "/model";
  std::ofstream(model) << "abc";
  const std::string first = rowhide::mark_of_file(model);
  assert(first == rowhide::mark_of_file(model));
  usleep(2000);
  std::ofstream(model) << "abd";
  assert(first != rowhide::mark_of_file(model));
  assert(!refusal([&] { rowhide::mark_of_file(home + "/none"); }).empty());
}

}  // namespace

int main() {
  home = temporary("test_shelf");
  assert(mkdtemp(home.data()));
  test_going_on();
  test_damage();
  test_limit();
  test_folder();
  const std::string clean = "rm -r " + home;
  assert(std::system(clean.c_str()) == 0);
  std::puts("shelf: ok");
}
