#include "talk.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <stdexcept>

#include "shared.h"

namespace rowhide {
namespace {

constexpr size_t kMarks = 16;

double now_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

}  // namespace

// Drops what the text of the model does not have in common with these tokens, or more if it cannot go
// back to that place, and gets from the shelf what is there. One token at least has to be left to
// read. Returns the length that stays.
int Talk::go_back(std::span<const int> tokens) {
  const std::span<const int> known = tokens.first(tokens.size() - 1);
  const auto drop_marks = [&](int after) {
    while (!marks_.empty() && marks_.back().length > after) marks_.pop_back();
  };
  int same = 0;
  while (same < std::min(model_.length(), static_cast<int>(known.size())) &&
         model_.written(same) == known[static_cast<size_t>(same)]) {
    same++;
  }
  const int block = same / BLOCK, stored = shelf_ ? shelf_->find(known) : 0;
  if (stored > block) {
    same = block * BLOCK;
    model_.back_to(same);
    const int end = shelf_->load(known, block, stored, [&](int b) { return model_.memory(b); });
    if (end > block) same = end * BLOCK;
    drop_marks(block * BLOCK);
    model_.go_on_after(known.first(static_cast<size_t>(same)));
    return same;
  }
  drop_marks(same);
  if (model_.back_to(same)) return same;
  if (!marks_.empty() && marks_.back().length > block * BLOCK) {
    model_.back_to(marks_.back());
  } else {
    model_.back_to(block * BLOCK);
  }
  return model_.length();
}

void Talk::keep() {
  if (!shelf_ || read_ == 0) return;
  std::vector<int> tokens;
  for (int i = 0; i < read_; i++) tokens.push_back(model_.written(i));
  read_ = 0;
  try {
    shelf_->save(tokens, [&](int block) { return model_.memory(block); });
  } catch (const std::runtime_error &error) {
    std::fprintf(stderr, "%s. From now on, no text is kept.\n", error.what());
    shelf_ = nullptr;
  }
}

// The GPU is always a few tokens ahead of what is said. What it wrote after the end of the answer goes
// away with the next conversation.
Answer Talk::answer(std::span<const int> tokens, int count,
                    const std::function<bool(const std::string &)> &say) {
  Answer done;
  const double start = now_ms();
  read_ = 0;
  done.kept = go_back(tokens);
  tokens = tokens.subspan(static_cast<size_t>(done.kept));
  done.read = static_cast<int>(tokens.size());
  model_.read(tokens);
  model_.wait();
  if (marks_.size() == kMarks) marks_.erase(marks_.begin());
  marks_.push_back(model_.mark());
  const double read = now_ms();
  const int from = model_.length();
  bool stop = false;
  const auto say_until = [&](int until) {
    while (!stop && done.written < until) {
      const int token = model_.written(from + done.written);
      done.ended = stop = tokenizer_.ends(token);
      if (stop) break;
      done.written++;
      stop = !say(tokenizer_.decode(token));
    }
  };
  for (int asked = 1; asked <= count && !stop; asked++) {
    model_.write();
    model_.wait(kAhead);
    say_until(asked - kAhead);
  }
  model_.wait();
  say_until(model_.length() - from);
  done.read_ms = read - start, done.write_ms = now_ms() - read;
  model_.finish();
  read_ = from;
  return done;
}

}  // namespace rowhide
