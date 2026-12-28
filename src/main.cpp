// Rowhide on the command line.
//   rowhide ask MODEL QUESTION [COUNT]        prints the answer while it is written, at most COUNT
//                                            tokens
// The others are for tests:
//   rowhide tokens MODEL TEXT                 prints the tokens of a file with a text
//   rowhide scores MODEL TOKENS SCORES TRACE [POSITIONS]   reads the tokens, writes the scores of
//                                            all words after each of them as floats, and what else
//                                            is needed to check them (Model::trace). Positions: a
//                                            file like TOKENS, for fewer scores. Then it reads all
//                                            tokens up to the next position at once
//   rowhide write MODEL TOKENS COUNT [SCORES TRACE]   goes on with the most likely tokens, prints
//                                            them and the time, and writes the same as above, but
//                                            only for the last token
//   rowhide compare MODEL TOKENS ROUNDS [KERNELS ...]   which kernels are the fastest? The first are
//                                            those of the program, the others are source files; the
//                                            text is the first one in TOKENS
//   rowhide drop MODEL                       makes macOS forget its copy of the file in memory,
//                                            and prints the share that stays
// With --share S before all that, only a share S of the experts stays in memory (0 to 1). With
// --single, it always reads one token at a time.
// TOKENS is a file with the ids of the tokens, separated by spaces, one text per line.
#include <mach/mach_time.h>

#include <fcntl.h>
#include <sys/file.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "compare.h"
#include "gguf.h"
#include "gpu.h"
#include "model.h"
#include "tokenizer.h"
#include "watch.h"

namespace {

using rowhide::Gguf;
using rowhide::Gpu;
using rowhide::Model;

constexpr int kMostTokens = 1 << 20;  // to write
constexpr int kAhead = 2;  // tokens that the GPU gets before it has finished the last one

double now_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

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
  for (int i = 0; i < count; i++) {
    model.write();
    model.wait(kAhead);
  }
  model.wait();
  const double end = now_ms();
  model.finish();
  std::printf("{\"read_ms\": %.3f, \"write_ms\": %.3f, \"gpu_ms\": %.3f, \"tokens\": [",
              (read - start) / static_cast<double>(tokens.size()), (end - read) / count,
              model.gpu_seconds() * 1e3);
  for (int i = 0; i < count; i++) std::printf(i ? ", %d" : "%d", model.written(from + i));
  std::printf("]}\n");
}

// Prints the answer to a question. The GPU is always a few tokens ahead of what is printed; what it
// wrote after the end of the answer is dropped.
void ask(Model &model, const rowhide::Tokenizer &tokenizer, const std::vector<int> &question,
         int count) {
  const double start = now_ms();
  model.read(question);
  model.wait();
  const double read = now_ms();
  const int from = model.length();
  int written = 0;
  bool ended = false;
  const auto print = [&](int until) {
    for (; !ended && written < until; written++) {
      const int token = model.written(from + written);
      ended = tokenizer.ends(token);
      if (ended) break;
      const std::string piece = tokenizer.decode(token);
      std::fwrite(piece.data(), 1, piece.size(), stdout);
      std::fflush(stdout);
    }
  };
  for (int asked = 1; asked <= count && !ended; asked++) {
    model.write();
    model.wait(kAhead);
    print(asked - kAhead);
  }
  model.wait();
  print(model.length() - from);
  const double end = now_ms();
  std::printf("\n");
  std::fflush(stdout);
  model.finish();
  const int steps = model.length() - from;
  std::fprintf(stderr, "%s%d tokens read, %.1f ms each; %d written, %.1f ms each\n",
               ended ? "" : "stopped at the limit; ", from, (read - start) / from, written,
               (end - read) / steps);
}

// Two models at once do not fit into the memory: then the GPU stands still, sometimes for minutes.
// So each program that loads one waits here for the others. The lock ends with the program.
void wait_for_turn() {
  // only to read, because it may belong to another user
  const int file = open("/tmp/one-model-at-a-time.lock", O_RDONLY | O_CREAT | O_CLOEXEC, 0644);
  if (file >= 0 && flock(file, LOCK_EX | LOCK_NB) == 0) return;
  std::fprintf(stderr, "waiting until another program has finished with its model\n");
  if (file < 0 || flock(file, LOCK_EX) != 0) throw std::runtime_error("cannot get the lock");
}

// macOS stops a program without a word when the memory runs out.
void warn_of_memory(const Gguf &file, double share) {
  double needed = 0;
  for (const rowhide::Tensor &each : file.tensors()) {
    const bool expert = each.name.find("_exps.") != std::string::npos;
    needed += static_cast<double>(each.bytes) * (expert ? share : 1);
  }
  const auto there = static_cast<double>(rowhide::take_note().free_bytes);
  if (there <= 0 || needed < there) return;
  std::fprintf(stderr, "only %.1f GB of memory are free now, and this needs %.1f GB; if macOS stops "
                       "it, close other programs or try a smaller --share\n",
               there / 1e9, needed / 1e9);
}

// Of tokens, on the command line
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

int run(int argc, char **argv) {
  double share = 1;
  const bool single = argc > 1 && std::string(argv[1]) == "--single";
  if (single) argc--, argv++;
  if (argc > 2 && std::string(argv[1]) == "--share") {
    char *end = nullptr;
    share = std::strtod(argv[2], &end);
    if (end == argv[2] || *end != 0 || !(share > 0 && share <= 1)) {
      throw std::runtime_error("--share needs a number above 0 and up to 1, for example 0.5");
    }
    argc -= 2, argv += 2;
  }
  const std::string what = argc > 1 ? argv[1] : "";
  const auto has = [&](std::initializer_list<int> counts) {
    return std::find(counts.begin(), counts.end(), argc) != counts.end();
  };
  if (what == "ask" && argc > 5) throw std::runtime_error("put the question in quotes");
  if (!(what == "ask" && has({4, 5})) && !(what == "tokens" && has({4})) &&
      !(what == "scores" && has({6, 7})) && !(what == "write" && has({5, 7})) &&
      !(what == "compare" && argc >= 5) && !(what == "drop" && has({3}))) {
    std::fprintf(stderr, "usage: rowhide [--share S] ask MODEL \"QUESTION\" [COUNT]\n\n"
                         "MODEL is a GGUF file, and COUNT the most tokens of the answer (1024).\n"
                         "S is the share of the experts that stays in memory (1, all of them).\n\n"
                         "For the tests, see src/main.cpp:\n"
                         "       rowhide tokens MODEL TEXT\n"
                         "       rowhide [--share S] scores MODEL TOKENS SCORES TRACE [POSITIONS]\n"
                         "       rowhide [--share S] write MODEL TOKENS COUNT [SCORES TRACE]\n"
                         "       rowhide compare MODEL TOKENS ROUNDS [KERNELS ...]\n"
                         "       rowhide drop MODEL\n");
    return 2;
  }
  if (what == "drop") {
    std::printf("%.4f\n", rowhide::drop_from_cache(argv[2]));
    return 0;
  }
  const Gguf file(argv[2]);
  if (what == "tokens") {
    std::ifstream in(argv[3], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.empty()) throw std::runtime_error(std::string("nothing in ") + argv[3]);
    for (const int token : rowhide::Tokenizer(file).encode(text, true, true)) {
      std::printf("%d ", token);
    }
    std::printf("\n");
    return 0;
  }
  if (what == "ask") {
    const rowhide::Tokenizer tokenizer(file);
    if (tokenizer.size() < file.tensor("token_embd.weight").shape[1]) {
      throw std::runtime_error("the model has more words than its table");
    }
    const std::vector<int> question = tokenizer.question(argv[3]);
    const int count = argc == 5 ? count_in(argv[4]) : 1024;
    Gpu gpu;
    wait_for_turn();
    warn_of_memory(file, share);
    const rowhide::Weights weights(gpu, file, share);
    Model model(weights, static_cast<int>(question.size()) + count + 1);
    ask(model, tokenizer, question, count);
    return 0;
  }
  const std::vector<std::vector<int>> texts = texts_in(argv[3]);
  size_t longest = 0;
  for (const std::vector<int> &text : texts) longest = std::max(longest, text.size());
  const int count = what == "write" ? count_in(argv[4]) : 0;
  Gpu gpu;
  const double start = now_ms();
  wait_for_turn();
  warn_of_memory(file, share);
  const rowhide::Weights weights(gpu, file, share);
  const size_t all = weights.memory.bytes, experts = weights.store ? all - weights.store_start : 0;
  std::fprintf(stderr, "loaded in %.2f s: %zu MiB, %zu of them for a part of the experts\n",
               (now_ms() - start) / 1e3, all >> 20, experts >> 20);
  if (what == "compare") {
    std::vector<rowhide::Contender> contenders{{"now", ""}};
    for (int i = 5; i < argc; i++) {
      std::ifstream in(argv[i]);
      const std::string source((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
      if (source.empty()) throw std::runtime_error(std::string("no kernels in ") + argv[i]);
      contenders.push_back({argv[i], source});
    }
    return rowhide::compare(weights, contenders, texts[0], std::max(1, std::atoi(argv[4]))) ? 0 : 3;
  }
  Model model(weights, static_cast<int>(longest) + count + 1);
  std::ofstream out, trace;
  if (what == "scores" || argc == 7) {
    const int first = what == "scores" ? 4 : 5;
    out.open(argv[first], std::ios::binary), trace.open(argv[first + 1], std::ios::binary);
  }
  if (what == "scores") {
    const auto positions = argc == 7 ? texts_in(argv[6]) : std::vector<std::vector<int>>();
    if (argc == 7 && positions.size() != texts.size()) throw std::runtime_error("other positions");
    for (size_t t = 0; t < texts.size(); t++) {
      scores(model, texts[t], argc == 7 ? positions[t] : std::vector<int>(), single, out, trace);
    }
  } else {
    for (const std::vector<int> &text : texts) {
      write(model, text, single, count);
      if (out.is_open()) put_scores(model, out), put_trace(model, trace);
    }
  }
  if (!out.flush() || !trace.flush()) throw std::runtime_error("cannot write the scores");
  return 0;
}

}  // namespace

int main(int argc, char **argv) try {
  const int code = run(argc, argv);
  if (std::fflush(stdout) != 0 || std::ferror(stdout)) throw std::runtime_error("cannot print");
  return code;
} catch (const std::exception &error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
