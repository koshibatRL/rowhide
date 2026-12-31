#include "trials.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>

#include "compare.h"
#include "gguf.h"
#include "shared.h"
#include "shelf.h"
#include "talk.h"
#include "tokenizer.h"

namespace rowhide {
namespace {

constexpr int kContext = 1500;  // of the random conversations
constexpr int kMostTokens = 1 << 20;  // to write

double now_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

// The scores of all words, and what the last token did.
void put_scores(const Model &model, std::ofstream &out) {
  out.write(reinterpret_cast<const char *>(model.scores()),
            static_cast<std::streamsize>(sizeof(float)) * model.words());
}
void put_trace(const Model &model, std::ofstream &out) {
  const std::vector<char> did = model.trace();
  out.write(did.data(), static_cast<std::streamsize>(did.size()));
}

// Only the scores after the tokens at some positions; none named: after all.
void scores(Model &model, const std::vector<int> &tokens, const std::vector<int> &positions,
            bool single, std::ofstream &out, std::ofstream &trace) {
  model.forget();
  if (!single && !positions.empty()) {  // reads as much at once as the positions allow
    const std::span all(tokens);
    std::vector<std::vector<char>> did;
    int at = 0;
    for (const int position : positions) {
      model.read(all.subspan(static_cast<size_t>(at), static_cast<size_t>(position + 1 - at)), &did);
      at = position + 1;
      model.wait();
      put_scores(model, out);
    }
    model.read(all.subspan(static_cast<size_t>(at)), &did);
    for (const std::vector<char> &each : did) {
      trace.write(each.data(), static_cast<std::streamsize>(each.size()));
    }
    model.finish();
    return;
  }
  for (const int token : tokens) {
    model.read(token);
    model.wait();
    const auto here = std::find(positions.begin(), positions.end(), model.length() - 1);
    if (positions.empty() || here != positions.end()) put_scores(model, out);
    put_trace(model, trace);
  }
  model.finish();
}

void write(Model &model, const std::vector<int> &tokens, bool single, int count) {
  model.forget();
  const double start = now_ms();
  if (single) {
    for (const int token : tokens) model.read(token), model.wait();
  } else {
    model.read(tokens);
  }
  model.wait();
  const double read = now_ms();
  const int from = model.length();
  const Store::Counts before = model.experts();
  const uint64_t ahead = model.ran_ahead(), back = model.taken_back(), copied = model.bytes_of_copy();
  for (int i = 0; i < count; i++) {
    model.write();
    model.wait(kAhead);
  }
  model.wait();
  const double end = now_ms();
  model.finish();
  std::printf("{\"read_ms\": %.3f, \"write_ms\": %.3f, \"gpu_ms\": %.3f, ",
              (read - start) / static_cast<double>(tokens.size()), (end - read) / count,
              model.gpu_seconds() * 1e3);
  const Store::Counts after = model.experts();
  std::printf("\"missing\": %llu, \"guessed\": %llu, \"right\": %llu, \"ahead\": %llu, \"back\": %llu, "
              "\"copy_mb\": %.3f, \"tokens\": [",
              after.missing - before.missing, after.guessed - before.guessed, after.right - before.right,
              model.ran_ahead() - ahead, model.taken_back() - back,
              static_cast<double>(model.bytes_of_copy() - copied) / 1e6);
  for (int i = 0; i < count; i++) std::printf(i ? ", %d" : "%d", model.written(from + i));
  std::printf("]}\n");
}

// Goes on with a text that is on the shelf, as far as it is there, and puts all of it there. Prints
// how many blocks it found, and numbers that change with any bit of the scores or any token.
void from_shelf(Model &model, Shelf &shelf, std::span<const int> tokens, bool single) {
  const auto memory = [&](int block) { return model.memory(block); };
  // one token at once goes another way, with other rounding
  const std::span<const int> known = tokens.first(tokens.size() - (single ? 1 : 2));
  model.forget();
  const int blocks = shelf.load(known, 0, shelf.find(known), memory);
  const size_t length = static_cast<size_t>(blocks) * BLOCK;
  model.go_on_after(known.first(length));
  if (single) {
    for (const int token : tokens.subspan(length)) model.read(token), model.wait();
  } else {
    model.read(tokens.subspan(length));
  }
  std::printf("%d", blocks);
  const auto print_scores = [&] {
    model.finish();
    const auto *const scores = reinterpret_cast<const char *>(model.scores());
    const std::string_view all(scores, static_cast<size_t>(model.words()) * sizeof(float));
    std::printf(" %zu", std::hash<std::string_view>()(all));
  };
  print_scores();
  for (int i = 0; i < 40; i++) model.write();
  print_scores();
  std::printf("\n");
  shelf.save(tokens, memory);
}

// Whether the model finds the same scores, to the last bit, when it goes back in a text and reads the
// end again: after it has written something else, by reading it one by one or at once.
bool again(Model &model, const std::vector<int> &tokens, bool single) {
  const std::span all(tokens);
  const auto read = [&](size_t from) {
    if (single) {
      for (const int token : all.subspan(from)) model.read(token), model.wait();
    } else {
      model.read(all.subspan(from));
    }
    model.wait();
    return std::vector<float>(model.scores(), model.scores() + model.words());
  };
  std::vector<float> wanted;
  // one token at once goes another way, with other rounding
  for (const int back : {single ? 1 : 2, 3, 16, 29}) {
    model.forget();
    const std::vector<float> found = read(0);
    if (wanted.empty()) wanted = found;
    const Model::Mark end = model.mark();
    for (int i = 0; i < 30 - back; i++) model.write();
    // It may refuse to go one further, but if it does not, it has to be right.
    int from = std::max(0, static_cast<int>(tokens.size()) - back);
    if (from > 0 && model.back_to(from - 1)) {
      from--;
    } else if (!model.back_to(from)) {
      return false;
    }
    if (found != wanted || read(static_cast<size_t>(from)) != wanted) return false;
    // Back twice: the tokens after the first place are gone, and so is what they have overwritten.
    if (!model.back_to(from)) return false;
    const auto end_of_text = all.subspan(static_cast<size_t>(from));
    const auto some = end_of_text.first(std::min<size_t>(2, end_of_text.size()));
    if (single) {
      model.read(some[0]);
    } else {
      model.read(some);
    }
    if (const int before = std::max(0, from - 8); model.back_to(before)) {
      from = before;
    } else if (!model.back_to(from)) {
      return false;
    }
    if (read(static_cast<size_t>(from)) != wanted) return false;
    // A mark also works after more tokens than a convolution keeps, but nothing before it does.
    const auto on = [&] {
      model.read(tokens[0]), model.read(tokens[1]), model.wait();
      return std::vector<float>(model.scores(), model.scores() + model.words());
    };
    const std::vector<float> after = on();
    for (int i = 0; i < 50; i++) model.write();
    model.back_to(end);
    if (single && model.back_to(end.length - 1) && read(tokens.size() - 1) != wanted) return false;
    model.back_to(end);
    if (on() != after) return false;
  }
  // It can go back to the end of each block, and from there again a little.
  const auto read_block = [&](size_t from) {
    const auto part = all.subspan(from, std::min<size_t>(BLOCK, tokens.size() - from));
    if (single) {
      for (const int token : part) model.read(token), model.wait();
    } else {
      model.read(part);
    }
    model.wait();
    return std::vector<float>(model.scores(), model.scores() + model.words());
  };
  model.forget();
  std::vector<std::vector<float>> ends;  // the scores after each block
  for (size_t from = 0; from < tokens.size(); from += BLOCK) ends.push_back(read_block(from));
  model.forget();
  read(0);
  for (size_t b = ends.size() - 1; b > 0; b--) {
    const int from = static_cast<int>(b * BLOCK);
    if (!model.back_to(from) || read_block(b * BLOCK) != ends[b] || !model.back_to(from)) return false;
    model.read(tokens[b * BLOCK]), model.write(), model.write(), model.wait();
    if (!model.back_to(from + 1) || !model.back_to(from)) return false;
    if (read_block(b * BLOCK) != ends[b]) return false;
  }
  model.finish();
  return true;
}

// A number that changes with any bit of what the model keeps of a block
uint64_t number_of(const Model &model, int block) {
  uint64_t sum = 0;
  for (const std::span<char> &part : model.memory(block)) {
    for (size_t i = 0; i < part.size(); i += sizeof(uint64_t)) {
      uint64_t bits = 0;
      std::memcpy(&bits, part.data() + i, std::min(sizeof(bits), part.size() - i));
      sum = (sum ^ bits) * 0x9E3779B97F4A7C15ull;
      sum ^= sum >> 32;
    }
  }
  return sum;
}

// Reads a text from its beginning, the tokens that are alone one by one, and the others together
void read_like(Model &model, std::span<const int> tokens, const std::vector<bool> &alone) {
  model.forget();
  for (size_t from = 0, to = 0; from < tokens.size(); from = to) {
    while (to < tokens.size() && alone[to] == alone[from]) to++;
    if (alone[from]) {
      for (size_t i = from; i < to; i++) model.read(tokens[i]), model.wait();
    } else if (to - from > 1) {
      model.read(tokens.subspan(from, to - from));
    } else {  // it has been read together with a token that is gone
      model.read(std::vector<int>{tokens[from], 0});
      if (!model.back_to(static_cast<int>(to))) throw std::runtime_error("cannot forget a token");
    }
  }
  model.finish();
}

// Random conversations like those of chat and serve: they go on, go back, or begin anew, and sometimes
// the program starts again. A second model reads each one from its beginning, and has to find the same
// scores, bit for bit. As a token that is read alone gets another rounding, it reads those alone that
// the first one has read alone. Prints how many conversations were the same, and how many tokens did
// not have to be read again. Shortly before the end, a new model takes the place of the first one, and
// must not use memory again that the first one has lent.
void talks(const Weights &weights, const Tokenizer &tokenizer, const std::string &folder, int rounds) {
  std::mt19937 random(5);
  const auto below = [&](size_t end) { return static_cast<int>(random() % end); };
  auto first = std::make_unique<Model>(weights, kContext);
  Model fresh(weights, kContext);
  std::unique_ptr<Shelf> shelf;
  std::unique_ptr<Talk> talk;
  const auto start = [&] {
    const uint64_t most = below(2) ? 1 << 30 : 2 << 20;  // so small that old blocks have to go
    first->forget();
    shelf = std::make_unique<Shelf>(folder, most, "");
    talk = std::make_unique<Talk>(*first, tokenizer, shelf.get());
  };
  start();
  std::vector<std::vector<int>> earlier;
  bool back_a_little = false;
  long kept = 0, all = 0;
  int same = 0;
  // Which tokens the model has read alone: those that it knows now, and those of each block that it
  // knew at some time, as it may get the block back from the SSD
  std::vector<bool> alone;
  std::map<uint64_t, std::vector<bool>> blocks;
  for (int i = 0; i < rounds; i++) {
    if (i == rounds * 3 / 4) {
      talk.reset(), first.reset();
      first = std::make_unique<Model>(weights, kContext);
      start();
      back_a_little = false;
    }
    Model &model = *first;
    std::vector<int> text;
    // One of the last few is often still on the SSD, and what the model found in between is not of it.
    const auto one_of_the_last = [&](size_t few) {
      return earlier[earlier.size() - 1 - random() % std::min(few, earlier.size())];
    };
    if (below(2) && model.length() > 0) {
      for (int k = 0; k < model.length(); k++) text.push_back(model.written(k));
    } else if (!earlier.empty() && below(8)) {
      text = one_of_the_last(4);
    }
    const size_t length = text.size();
    if (length > 0) {
      const auto any = static_cast<size_t>(below(length));
      const size_t cuts[] = {length,
                             length - std::min(length, size_t{random() % 40}),
                             any,
                             any / BLOCK * BLOCK,
                             any / BLOCK * BLOCK + random() % 5,
                             one_of_the_last(3).size() + random() % 40};
      text.resize(std::min(length, cuts[below(std::size(cuts))]));
    }
    const size_t more = 1 + random() % (below(4) ? 60 : 900);
    while (text.size() < 1 || (text.size() < length + more && text.size() < kContext - 20)) {
      text.push_back(below(static_cast<size_t>(model.words())));
    }
    if (text.size() > kContext - 20) text.resize(kContext - 20);
    // Now and then, whole blocks from the SSD with hardly anything after them, and then back to a place
    // shortly before their end. The convolutions need inputs there that were never on the SSD.
    if (back_a_little) {
      text.clear();
      for (int k = 0; k < model.length(); k++) text.push_back(model.written(k));
      text.resize(text.size() - std::min(text.size() - 1, size_t{5 + random() % 30}));
      text.push_back(below(static_cast<size_t>(model.words())));
      back_a_little = false;
    } else if (below(5) == 0 && text.size() > BLOCK && !earlier.empty()) {
      start();
      text = one_of_the_last(4);
      text.resize(std::min(text.size(), text.size() / BLOCK * BLOCK + 1 + random() % 8));
      back_a_little = text.size() > BLOCK;
    }
    const auto known =
        static_cast<size_t>(talk->answer(text, below(10), [](const std::string &) { return true; }).kept);
    kept += static_cast<long>(known), all += static_cast<long>(text.size());
    alone.resize(known);
    alone.resize(static_cast<size_t>(model.length()), true);  // what it wrote
    for (size_t k = known; k < text.size(); k++) alone[k] = text.size() - known == 1;
    for (size_t k = 0; k + BLOCK <= alone.size(); k += BLOCK) {
      const auto begin = alone.begin() + static_cast<std::ptrdiff_t>(k);
      const uint64_t number = number_of(model, static_cast<int>(k / BLOCK));
      if (k + BLOCK > known) {
        blocks[number] = {begin, begin + BLOCK};
      } else if (const auto found = blocks.find(number); found != blocks.end()) {
        std::copy(found->second.begin(), found->second.end(), begin);
      } else {
        throw std::runtime_error("the model knows a block that it has never read");
      }
    }

    std::vector<int> now;
    for (int k = 0; k < model.length(); k++) now.push_back(model.written(k));
    read_like(fresh, now, alone);
    same += std::memcmp(model.scores(), fresh.scores(), static_cast<size_t>(model.words()) * sizeof(float)) == 0;
    talk->keep();
    earlier.push_back(std::move(text));
    if (below(8) == 0 && !back_a_little) start();
  }
  std::printf("{\"same\": %d, \"kept\": %.3f}\n", same, static_cast<double>(kept) / static_cast<double>(all));
}

}  // namespace

std::vector<std::vector<int>> texts_in(const std::string &path) {
  std::ifstream file(path);
  std::vector<std::vector<int>> texts;
  for (std::string line; std::getline(file, line);) {
    std::istringstream words(line);
    std::vector<int> &ids = texts.emplace_back();
    for (std::string word; words >> word;) {
      const char *const end = word.data() + word.size();
      const auto [stop, error] = std::from_chars(word.data(), end, ids.emplace_back());
      if (stop != end || error != std::errc()) throw std::runtime_error(path + ": no id: " + word);
    }
    if (ids.empty()) throw std::runtime_error(path + ": an empty line");
  }
  if (texts.empty()) throw std::runtime_error("no texts in " + path);
  return texts;
}

bool is_trial(const std::string &what, size_t others) {
  return (what == "scores" && (others == 2 || others == 3)) || (what == "again" && others == 0) ||
         (what == "talks" && others == 2) || (what == "shelf" && others == 1) ||
         (what == "write" && (others == 1 || others == 3)) || (what == "compare" && others >= 1);
}

int count_in(const std::string &text) {
  char *end = nullptr;
  errno = 0;
  const long count = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != 0 || errno != 0 || count < 1 || count > kMostTokens) {
    throw std::runtime_error("\"" + text + "\" is not a number of tokens from 1 to " +
                             std::to_string(kMostTokens) + "; a question has to be in quotes");
  }
  return static_cast<int>(count);
}

int context_for(const std::string &what, const std::vector<std::vector<int>> &texts,
                const std::vector<std::string> &others, int wanted) {
  if (what == "talks") return kContext;
  size_t longest = 0;
  for (const std::vector<int> &text : texts) longest = std::max(longest, text.size());
  // For scores no more than needed, so that a step that writes behind the last token has no room.
  const int more = what == "write" ? count_in(others[0]) : what == "scores" ? 0 : kComparedTokens;
  return std::max(static_cast<int>(longest) + more + 1, wanted);
}

int try_out(const Weights &weights, const Gguf &file, const std::string &what,
            const std::vector<std::vector<int>> &texts, const std::vector<std::string> &others,
            const Sampling &sampling, bool single, int context) {
  if (what == "compare") {
    std::vector<Contender> contenders{{"now", ""}};
    for (const std::string &path : std::span(others).subspan(1)) {
      std::ifstream in(path);
      const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      if (source.empty()) throw std::runtime_error("no kernels in " + path);
      contenders.push_back({path, source});
    }
    return compare(weights, contenders, texts[0], count_in(others[0]), context) ? 0 : 3;
  }
  if (what == "talks") {
    talks(weights, Tokenizer(file), others[0], count_in(others[1]));
    return 0;
  }
  Model model(weights, context);
  if (what == "shelf") {
    Shelf shelf(others[0], 1 << 30, mark_of_file(file.path()));
    for (const std::vector<int> &text : texts) from_shelf(model, shelf, text, single);
    return 0;
  }
  if (what == "again") {
    for (const std::vector<int> &text : texts) std::puts(again(model, text, single) ? "same" : "other");
    return 0;
  }
  model.choose_by(sampling);
  std::ofstream out, trace;
  const size_t first = what == "scores" ? 0 : 1;
  if (others.size() > first) {
    out.open(others[first], std::ios::binary), trace.open(others[first + 1], std::ios::binary);
  }
  if (what == "scores") {
    std::vector<std::vector<int>> positions(texts.size());
    if (others.size() == 3) positions = texts_in(others[2]);
    if (positions.size() != texts.size()) throw std::runtime_error("other positions");
    for (size_t t = 0; t < texts.size(); t++) scores(model, texts[t], positions[t], single, out, trace);
  } else {
    for (const std::vector<int> &text : texts) {
      write(model, text, single, count_in(others[0]));
      if (out.is_open()) put_scores(model, out), put_trace(model, trace);
    }
  }
  if (!out.flush() || !trace.flush()) throw std::runtime_error("cannot write the scores");
  return 0;
}

}  // namespace rowhide
