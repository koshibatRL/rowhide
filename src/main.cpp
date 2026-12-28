// Rowhide on the command line.
//   rowhide ask MODEL QUESTION [COUNT]        prints the answer while it is written, at most COUNT
//                                            tokens
//   rowhide chat MODEL                        the same for each line of the input, in one text
//   rowhide serve MODEL                       the same for other programs, see server.h
// The others are for tests:
//   rowhide share MODEL BYTES                 prints which share of the experts fits into the memory
//   rowhide tokens MODEL TEXT                 prints the tokens of a file with a text
//   rowhide scores MODEL TOKENS SCORES TRACE [POSITIONS]   reads the tokens, writes the scores of
//                                            all words after each of them as floats, and what else
//                                            is needed to check them (Model::trace). Positions: a
//                                            file like TOKENS, for fewer scores. Then it reads all
//                                            tokens up to the next position at once
//   rowhide write MODEL TOKENS COUNT [SCORES TRACE]   goes on with the most likely tokens, prints
//                                            them and the time, and writes the same as above, but
//                                            only for the last token
//   rowhide shelf MODEL TOKENS FOLDER         keeps the texts in a folder, and goes on with those that
//                                            are there; see from_shelf()
//   rowhide again MODEL TOKENS                goes back a little in each text and reads the end again;
//                                            prints whether the scores are the same as before
//   rowhide compare MODEL TOKENS ROUNDS [KERNELS ...]   which kernels are the fastest? The first are
//                                            those of the program, the others are source files; the
//                                            text is the first one in TOKENS
//   rowhide drop MODEL                       makes macOS forget its copy of the file in memory,
//                                            and prints the share that stays
// Before all that, there can be options, see below. Without --share, the tests keep all experts in
// memory, and the others as many as fit.
// TOKENS is a file with the ids of the tokens, separated by spaces, one text per line.
#include <mach/mach_time.h>

#include <fcntl.h>
#include <sys/file.h>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "compare.h"
#include "gguf.h"
#include "gpu.h"
#include "model.h"
#include "server.h"
#include "shared.h"
#include "shelf.h"
#include "talk.h"
#include "tokenizer.h"
#include "watch.h"

namespace {

using rowhide::Gguf;
using rowhide::Gpu;
using rowhide::kAhead;
using rowhide::Model;
using rowhide::Shelf;

constexpr int kMostTokens = 1 << 20;  // to write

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
    const rowhide::Model::Mark end = model.mark();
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

// Prints the answer while the model writes it, and returns it.
std::string print_answer(rowhide::Talk &talk, const std::vector<int> &tokens, int count) {
  std::string all;
  const rowhide::Answer done = talk.answer(tokens, count, [&](const std::string &piece) {
    all += piece;
    std::fwrite(piece.data(), 1, piece.size(), stdout);
    return std::fflush(stdout) == 0;
  });
  std::printf("\n");
  std::fflush(stdout);
  std::fprintf(stderr, "%s%d tokens known, %d read in %.0f ms; %d written, %.1f ms each\n",
               done.ended ? "" : "stopped at the limit; ", done.kept, done.read, done.read_ms,
               done.written, done.write_ms / std::max(1, done.written));
  talk.keep();
  return all;
}

// Each line of the input is a question. The model remembers those before, and its answers.
void chat(Model &model, const rowhide::Tokenizer &tokenizer, Shelf *shelf) {
  const bool typed = isatty(STDIN_FILENO) != 0;
  rowhide::Talk talk(model, tokenizer, shelf);
  std::vector<rowhide::Message> messages;
  std::string line;
  while (typed && std::fprintf(stderr, "> "), std::getline(std::cin, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    messages.push_back({"user", line});
    const std::vector<int> tokens = tokenizer.conversation(messages);
    const int room = model.context() - static_cast<int>(tokens.size());
    if (room < 1) {
      throw std::runtime_error("the conversation is too long now; --context gives it more tokens");
    }
    messages.push_back({"assistant", print_answer(talk, tokens, room)});
  }
  if (typed) std::fprintf(stderr, "\n");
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

// Bytes that all experts need together, and everything else that belongs to the model and its text.
struct Needs {
  double experts = 0, others = 0;

  Needs(const Gguf &file, int context)
      : others(static_cast<double>(rowhide::memory_for_text(file, context))) {
    for (const rowhide::Tensor &each : file.tensors()) {
      const bool expert = each.name.find("_exps.") != std::string::npos;
      (expert ? experts : others) += static_cast<double>(each.bytes);
    }
  }
};

// The share of the experts that fits into so much memory. With less than a tenth, a token might not
// have all of its experts at once.
constexpr double kLeastShare = 0.1;
double share_that_fits(const Needs &needs, double room) {
  constexpr double kSpare = 1e9;  // for reading many tokens at once, and for other programs
  const double share = needs.experts > 0 ? (room - needs.others - kSpare) / needs.experts : 1;
  return std::clamp(std::floor(100 * share) / 100, kLeastShare, 1.0);
}

// For a share that somebody has chosen, or if not even the smallest one fits. macOS stops a program
// without a word when the memory runs out, or, before that, compresses some of it, which makes
// everything slow.
void warn_of_memory(const Needs &needs, double share) {
  const double needed = needs.others + share * needs.experts;
  const auto there = static_cast<double>(rowhide::take_note().free_bytes);
  if (there <= 0 || needed < there) return;
  std::fprintf(stderr, "only %.1f GB of memory are free now, and this needs %.1f GB; if macOS stops "
                       "it, close other programs or try a smaller --share or --context\n",
               there / 1e9, needed / 1e9);
}

double choose_share(const Needs &needs, const Gpu &gpu) {
  const auto there = static_cast<double>(rowhide::take_note().free_bytes);
  if (there <= 0) return 1;  // nobody knows
  const double share = share_that_fits(needs, std::min(there, static_cast<double>(gpu.most_memory())));
  if (share < 1) {
    std::fprintf(stderr, "%.1f GB of memory are free now, so %.0f%% of the experts stay there and the "
                         "others on the SSD (--share changes that)\n", there / 1e9, 100 * share);
  }
  warn_of_memory(needs, share);
  return share;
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

// What comes before the command. Takes it out of argc and argv.
double number(const char *text) {
  char *end = nullptr;
  const double value = std::strtod(text, &end);
  return end == text || *end != 0 ? std::nan("") : value;
}

struct Options {
  double share = 0;  // 0: as much as fits
  int context = 8192;
  int port = 8080;
  bool single = false, seeded = false;
  uint64_t keep = 0;  // bytes on the SSD for texts
  rowhide::Sampling sampling;

  Options(int &argc, char **&argv) {
    for (; argc > 1 && std::strncmp(argv[1], "--", 2) == 0; argc--, argv++) {
      const std::string name = argv[1];
      if (name == "--single") {
        single = true;
        continue;
      }
      const char *const value = argc > 2 ? argv[2] : "";
      if (name == "--share") {
        share = number(value);
        if (!(share > 0 && share <= 1)) {
          throw std::runtime_error("--share needs a number above 0 and up to 1, for example 0.5");
        }
      } else if (name == "--temperature") {
        sampling.temperature = number(value);
      } else if (name == "--min-p") {
        sampling.min_p = number(value);
      } else if (name == "--context") {
        context = count_in(value);
      } else if (name == "--keep") {
        const double wanted = number(value);
        if (!(wanted > 0 && wanted <= 1e6)) {
          throw std::runtime_error("--keep needs a number of GB, for example 10");
        }
        keep = static_cast<uint64_t>(wanted * 1e9);
      } else if (name == "--port") {
        const double wanted = number(value);
        if (!(wanted >= 0 && wanted <= 65535 && wanted == std::floor(wanted))) {
          throw std::runtime_error("--port needs a number from 1 to 65535, or 0 for any that is free");
        }
        port = static_cast<int>(wanted);
      } else if (name == "--seed") {
        const char *const end = value + std::strlen(value);
        const auto [stop, error] = std::from_chars(value, end, sampling.seed);
        seeded = stop == end && error == std::errc();
        if (!seeded) throw std::runtime_error("--seed needs a whole number from 0");
      } else {
        throw std::runtime_error("no such option: " + name);
      }
      argc--, argv++;
    }
    if (!seeded) sampling.seed = std::random_device()();
    rowhide::check(sampling);
  }
};

int run(int argc, char **argv) {
  const Options options(argc, argv);
  const bool single = options.single;
  const double share = options.share > 0 ? options.share : 1;  // for the tests
  const std::string what = argc > 1 ? argv[1] : "";
  const auto has = [&](std::initializer_list<int> counts) {
    return std::find(counts.begin(), counts.end(), argc) != counts.end();
  };
  if (what == "ask" && argc > 5) throw std::runtime_error("put the question in quotes");
  if (!(what == "ask" && has({4, 5})) && !((what == "chat" || what == "serve") && has({3})) &&
      !((what == "tokens" || what == "share") && has({4})) && !(what == "scores" && has({6, 7})) &&
      !(what == "again" && has({4})) && !(what == "shelf" && has({5})) && !(what == "write" && has({5, 7})) &&
      !(what == "compare" && argc >= 5) && !(what == "drop" && has({3}))) {
    std::fprintf(stderr, "usage: rowhide [OPTIONS] ask MODEL \"QUESTION\" [COUNT]\n"
                         "       rowhide [OPTIONS] chat MODEL\n"
                         "       rowhide [OPTIONS] serve MODEL\n\n"
                         "MODEL is a GGUF file, and COUNT the most tokens of the answer (1024).\n"
                         "chat reads one question per line and remembers those before.\n"
                         "serve answers programs that know the API of OpenAI, only on this Mac.\n\n"
                         "  --share S        share of the experts that stays in memory, up to 1\n"
                         "                   (as many as fit)\n"
                         "  --temperature T  0 always takes the most likely token, 1 draws one by\n"
                         "                   its probability (0)\n"
                         "  --min-p P        leaves out tokens that are less than P times as likely\n"
                         "                   as the best one (0)\n"
                         "  --seed N         the same number gives the same answer again\n"
                         "  --context N      tokens that a conversation can have (8192)\n"
                         "  --keep GB        keeps what the model remembers of long texts in\n"
                         "                   ~/Library/Caches/rowhide, at most so much, and goes on\n"
                         "                   with them after a new start without reading them again\n"
                         "  --port N         for serve (8080)\n\n"
                         "For the tests, see src/main.cpp:\n"
                         "       rowhide [--context N] share MODEL BYTES\n"
                         "       rowhide tokens MODEL TEXT\n"
                         "       rowhide [--share S] scores MODEL TOKENS SCORES TRACE [POSITIONS]\n"
                         "       rowhide [--share S] write MODEL TOKENS COUNT [SCORES TRACE]\n"
                         "       rowhide [--share S] again MODEL TOKENS\n"
                         "       rowhide [--share S] shelf MODEL TOKENS FOLDER\n"
                         "       rowhide compare MODEL TOKENS ROUNDS [KERNELS ...]\n"
                         "       rowhide drop MODEL\n");
    return 2;
  }
  if (what == "drop") {
    std::printf("%.4f\n", rowhide::drop_from_cache(argv[2]));
    return 0;
  }
  const Gguf file(argv[2]);
  if (what == "share") {
    std::printf("%.2f\n", share_that_fits(Needs(file, options.context), number(argv[3])));
    return 0;
  }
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
  if (what == "ask" || what == "chat" || what == "serve") {
    const rowhide::Tokenizer tokenizer(file);
    if (tokenizer.size() < file.tensor("token_embd.weight").shape[1]) {
      throw std::runtime_error("the model has more words than its table");
    }
    std::vector<int> question;
    if (what == "ask") question = tokenizer.conversation(std::vector<rowhide::Message>{{"user", argv[3]}});
    const int count = argc == 5 ? count_in(argv[4]) : 1024;
    Gpu gpu;
    wait_for_turn();
    const int size = what == "ask" ? static_cast<int>(question.size()) + count + 1 : options.context;
    const Needs needs(file, size);
    if (options.share > 0) warn_of_memory(needs, share);
    const rowhide::Weights weights(gpu, file, options.share > 0 ? share : choose_share(needs, gpu));
    Model model(weights, size);
    model.choose_by(options.sampling);
    std::optional<Shelf> room;
    if (options.keep > 0) {
      const char *const home = std::getenv("HOME");
      if (!home || !*home) throw std::runtime_error("--keep needs the variable HOME");
      room.emplace(std::string(home) + "/Library/Caches/rowhide", options.keep,
                   rowhide::mark_of_file(file.path()));
    }
    Shelf *const shelf = room ? &*room : nullptr;
    if (what == "ask") {
      rowhide::Talk talk(model, tokenizer, shelf);
      print_answer(talk, question, count);
    } else if (what == "chat") {
      chat(model, tokenizer, shelf);
    } else {
      const std::string path = argv[2], name = path.substr(path.rfind('/') + 1);
      rowhide::serve(model, tokenizer, {options.port, name, options.sampling, options.seeded, shelf});
    }
    return 0;
  }
  const std::vector<std::vector<int>> texts = texts_in(argv[3]);
  size_t longest = 0;
  for (const std::vector<int> &text : texts) longest = std::max(longest, text.size());
  const int count = what == "write" ? count_in(argv[4]) : 0;
  Gpu gpu;
  const double start = now_ms();
  wait_for_turn();
  warn_of_memory(Needs(file, static_cast<int>(longest) + count + 1), share);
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
  if (what == "shelf") {
    Model model(weights, static_cast<int>(longest) + 64);
    Shelf shelf(argv[4], 1 << 30, rowhide::mark_of_file(file.path()));
    for (const std::vector<int> &text : texts) from_shelf(model, shelf, text, single);
    return 0;
  }
  if (what == "again") {
    Model model(weights, static_cast<int>(longest) + 64);
    for (size_t t = 0; t < texts.size(); t++) {
      std::printf("%s\n", again(model, texts[t], single) ? "same" : "other");
    }
    return 0;
  }
  Model model(weights, static_cast<int>(longest) + count + 1);
  model.choose_by(options.sampling);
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
