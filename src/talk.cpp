#include "talk.h"

#include <algorithm>
#include <ctime>

namespace rowhide {
namespace {

constexpr size_t kMarks = 16;

double now_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

}  // namespace

// Drops what the text of the model does not have in common with these tokens, or more if it cannot go
// back to that place. One token at least has to be left to read. Returns the length that stays.
int Talk::go_back(std::span<const int> tokens) {
  const int most = std::min(model_.length(), static_cast<int>(tokens.size()) - 1);
  int same = 0;
  while (same < most && model_.written(same) == tokens[static_cast<size_t>(same)]) same++;
  while (!marks_.empty() && marks_.back().length > same) marks_.pop_back();
  if (model_.back_to(same)) return same;
  if (marks_.empty()) {
    model_.forget();
  } else {
    model_.back_to(marks_.back());
  }
  return model_.length();
}

// The GPU is always a few tokens ahead of what is said. What it wrote after the end of the answer goes
// away with the next conversation.
Answer Talk::answer(std::span<const int> tokens, int count,
                    const std::function<bool(const std::string &)> &say) {
  Answer done;
  const double start = now_ms();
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
  return done;
}

}  // namespace rowhide
