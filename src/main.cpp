// Rowhide on the command line.
//   rowhide ask MODEL QUESTION [COUNT]        prints the answer while it is written, at most COUNT
//                                            tokens
//   rowhide chat MODEL                        the same for each line of the input, in one text
//   rowhide serve MODEL                       the same for other programs, see server.h
//   rowhide tidy MODEL                        puts the pieces of the file together, see pieces.h
//   rowhide copy MODEL FILE [SHARE]           writes a copy for a second SSD, see copy.h
// The others are for tests, see trials.h. Before all that, there can be options, see below. Without
// --share, the tests keep all experts in memory, and the others as many as fit.
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "copy.h"
#include "gguf.h"
#include "gpu.h"
#include "model.h"
#include "pieces.h"
#include "server.h"
#include "shelf.h"
#include "talk.h"
#include "tokenizer.h"
#include "trials.h"
#include "watch.h"

namespace {

using rowhide::Gguf;
using rowhide::count_in;
using rowhide::Gpu;
using rowhide::Model;
using rowhide::Shelf;

double now_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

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
  std::fprintf(stderr, "%s%d tokens known, %d read in %.0f ms; %d written, %.1f ms each (%.1f per second)\n",
               done.ended ? "" : "stopped at the limit; ", done.kept, done.read, done.read_ms, done.written,
               done.write_ms / std::max(1, done.written), 1e3 * done.written / std::max(1e-3, done.write_ms));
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

// All bytes of this program and its kernels. After a change, it may find other numbers than before.
std::string all_of_program() {
  std::string path(PATH_MAX, '\0');
  auto size = static_cast<uint32_t>(path.size());
  if (_NSGetExecutablePath(path.data(), &size) != 0) throw std::runtime_error("where is the program?");
  std::ifstream file(path.c_str(), std::ios::binary);
  const std::string all((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (all.empty()) throw std::runtime_error("cannot read the program");
  return all + rowhide::source_of_kernels();
}

// Two models at once do not fit into the memory: then the GPU stands still, sometimes for minutes.
// So each program that loads one waits here for the others. Only small ones, as in the tests, may run
// together, and as long as one of them runs, a large one has to wait. The lock ends with the program.
// Whoever waits holds the other lock, so that no new program gets ahead: otherwise a large model could
// wait forever while small ones come and go.
void wait_for_turn(const Gguf &model) {
  uint64_t bytes = 0;
  for (const rowhide::Tensor &each : model.tensors()) bytes += each.bytes;
  const int kind = bytes < 200'000'000 ? LOCK_SH : LOCK_EX;
  // only to read, because it may belong to another user
  const auto lock = [](const char *path) { return open(path, O_RDONLY | O_CREAT | O_CLOEXEC, 0644); };
  const int file = lock("/tmp/one-model-at-a-time.lock"), next = lock("/tmp/one-model-at-a-time.next");
  if (file < 0 || next < 0) throw std::runtime_error("cannot get the lock");
  if (flock(next, LOCK_EX | LOCK_NB) != 0 || flock(file, kind | LOCK_NB) != 0) {
    std::fprintf(stderr, "waiting until another program has finished with its model\n");
    if (flock(next, LOCK_EX) != 0 || flock(file, kind) != 0) throw std::runtime_error("cannot get the lock");
  }
  close(next);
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

// What a model may use, so that enough is left for macOS and the other programs. On a Mac with 16 GB,
// a token took as long as ever while 7.6 GB were left. On December 30, 2026 it took twice as long with
// 7.3 GB, and a day later only with about 7.0. How it is with more or less memory is only a guess.
double most_for_model() {
  uint64_t all = 0;
  size_t size = sizeof(all);
  if (sysctlbyname("hw.memsize", &all, &size, nullptr, 0) != 0 || all == 0) return INFINITY;
  return std::max(static_cast<double>(all) - 7.6e9, 0.55 * static_cast<double>(all));
}

// The share of the experts that fits into so much memory. With less than a tenth, a token might not
// have all of its experts at once.
constexpr double kLeastShare = 0.1;
constexpr double kSpare = 1e9;  // for reading many tokens at once, and for other programs
double share_that_fits(const Needs &needs, double room) {
  const double share = needs.experts > 0 ? (room - needs.others - kSpare) / needs.experts : 1;
  return std::clamp(std::floor(100 * share) / 100, kLeastShare, 1.0);
}

// For a share that somebody has chosen, or if not even the smallest one fits. macOS stops a program
// without a word when the memory runs out, or, before that, compresses some of it, which makes
// everything slow.
void warn_of_memory(const Needs &needs, double share) {
  const double needed = needs.others + share * needs.experts, most = most_for_model();
  const auto there = static_cast<double>(rowhide::take_note().free_bytes);
  if (there > 0 && needed >= there) {
    std::fprintf(stderr, "only %.1f GB of memory are free now, and this needs %.1f GB; if macOS stops "
                         "it, close other programs or try a smaller --share or --context\n",
                 there / 1e9, needed / 1e9);
  } else if (needed > most) {
    std::fprintf(stderr, "this needs %.1f GB of memory; with more than %.1f GB, this Mac may become "
                         "slow, and a smaller --share may be faster\n", needed / 1e9, most / 1e9);
  }
}

// With so much free memory; 0 if nobody knows.
double choose_share(const Needs &needs, double there, double most) {
  const double share = there > 0 ? share_that_fits(needs, std::min(there, most)) : 1;
  if (share < 1) {
    std::fprintf(stderr, "a model may use %.1f GB of memory now, so %.0f%% of the experts stay there and "
                         "the others on the SSD (--share changes that)\n",
                 std::min(there, most) / 1e9, 100 * share);
  }
  return share;
}

double number(const char *text) {
  char *end = nullptr;
  const double value = std::strtod(text, &end);
  return end == text || *end != 0 ? std::nan("") : value;
}

// What comes before the command. Takes it out of argc and argv.
struct Options {
  double share = 0;  // 0: as much as fits
  double cpu = -1;   // see Weights
  int context = 0;   // tokens; 0: as many as usual
  int port = 8080;
  bool single = false, seeded = false;
  uint64_t keep = 0;  // bytes on the SSD for texts
  std::string copy;   // of the model, on a second SSD
  rowhide::Sampling sampling;

  int context_of_talk() const { return context > 0 ? context : 8192; }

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
      } else if (name == "--cpu") {
        cpu = number(value);
        if (!(cpu >= 0 && cpu <= 1)) throw std::runtime_error("--cpu needs a number from 0 to 1");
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
      } else if (name == "--copy") {
        copy = value;
        if (copy.empty()) throw std::runtime_error("--copy needs a file that rowhide copy has made");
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

// Says so if the experts take longer to read because of where macOS has put the file.
void warn_of_pieces(const Gguf &file, double share) {
  const double scattered = share < 1 ? rowhide::scattered(file.path()) : 0;
  if (scattered < 0.05) return;
  std::fprintf(stderr, "about %.0f%% of the file lies in many small pieces on the SSD, which makes the model slower. "
                       "This puts them together: rowhide tidy \"%s\"\n",
               scattered * 100, file.path().c_str());
}

volatile std::sig_atomic_t stopped = 0;
void stop_on(std::initializer_list<int> signals) {
  for (const int each : signals) {  // but not on those that nohup, for example, has turned off
    if (std::signal(each, SIG_IGN) != SIG_IGN) std::signal(each, [](int) { stopped = 1; });
  }
}

void put_together(const std::string &path) {
  const bool seen = isatty(STDERR_FILENO) != 0;
  // Ctrl-C ends it when the part that it is at is done.
  stop_on({SIGINT});
  const rowhide::Tidied done = rowhide::tidy(path, [&](double part) {
    if (seen && stopped == 0) std::fprintf(stderr, "\r%3.0f%%", part * 100);
    return stopped == 0;
  });
  if (seen) std::fprintf(stderr, "\r    \r");
  std::printf("%zu pieces, before %zu\n", done.after, done.before);
  if (stopped != 0) {
    std::printf("Stopped. The file is complete. To go on with the rest, start it again.\n");
  } else if (!done.over) {
    std::printf("macOS finds no larger places for the rest. With more free space on the SSD, try again.\n");
  }
}

// Whether macOS gives both files the same disk, such as disk3 for /dev/disk3s5. Two of its disks may still be
// parts of one SSD, if somebody has divided it that way.
bool on_same_disk(const std::string &one, const std::string &two) {
  const auto disk_of = [](const std::string &path) {
    struct statfs about {};
    if (statfs(path.c_str(), &about) != 0) return path;
    const std::string name = about.f_mntfromname;
    const size_t number = name.rfind("disk");
    return number == std::string::npos ? name : name.substr(0, name.find('s', number + 4));
  };
  return disk_of(one) == disk_of(two);
}

void say_what_copy_brought(const rowhide::Weights &weights) {
  const uint64_t all = weights.reader->bytes_read(), its = weights.reader->bytes_of_copy();
  std::fprintf(stderr, "%.0f%% of what was loaded came from the copy\n",
               100 * static_cast<double>(its) / static_cast<double>(std::max<uint64_t>(all, 1)));
}

// Returns whether the copy is complete.
bool copy_model(const Gguf &file, std::string path, double share) {
  struct stat about {};
  if (stat(path.c_str(), &about) == 0 && S_ISDIR(about.st_mode)) {  // for example /Volumes/Fast
    path += "/" + file.path().substr(file.path().rfind('/') + 1) + ".copy";
  }
  const size_t slash = path.rfind('/');
  const std::string folder = slash == std::string::npos ? "." : path.substr(0, slash + 1);
  const bool seen = isatty(STDERR_FILENO) != 0;
  if (on_same_disk(file.path(), folder)) {
    std::fprintf(stderr, "This lies on the same SSD as the model, and only a second SSD can help.\n");
  }
  stop_on({SIGINT, SIGTERM, SIGHUP});
  const bool done = rowhide::write_copy(file, path, share, [&](double part) {
    if (seen && stopped == 0) std::fprintf(stderr, "\r%3.0f%%", part * 100);
    return stopped == 0;
  });
  if (seen) std::fprintf(stderr, "\r    \r");
  if (!done) {
    std::fprintf(stderr, "Stopped. There is no copy.\n");
    return false;
  }
  std::printf("%s is complete. This uses it: rowhide --copy \"%s\" chat \"%s\"\n", path.c_str(), path.c_str(),
              file.path().c_str());
  return true;
}

int run(int argc, char **argv) {
  const Options options(argc, argv);
  double share = options.share > 0 ? options.share : 1;  // for the tests
  const std::string what = argc > 1 ? argv[1] : "";
  const auto has = [&](std::initializer_list<int> counts) {
    return std::find(counts.begin(), counts.end(), argc) != counts.end();
  };
  if (what == "ask" && argc > 5) throw std::runtime_error("put the question in quotes");
  const bool trial = argc > 3 && rowhide::is_trial(what, static_cast<size_t>(argc) - 4);
  const bool alone = what == "chat" || what == "serve" || what == "tidy" || what == "drop";
  if (!(what == "ask" && has({4, 5})) && !(alone && has({3})) &&
      !((what == "tokens" || what == "share") && has({4})) && !(what == "copy" && has({4, 5})) && !trial) {
    std::fprintf(stderr, "usage: rowhide [OPTIONS] ask MODEL \"QUESTION\" [COUNT]\n"
                         "       rowhide [OPTIONS] chat MODEL\n"
                         "       rowhide [OPTIONS] serve MODEL\n"
                         "       rowhide tidy MODEL\n"
                         "       rowhide copy MODEL FILE [SHARE]\n\n"
                         "MODEL is a GGUF file, and COUNT the most tokens of the answer (1024).\n"
                         "chat reads one question per line and remembers those before.\n"
                         "serve answers programs that know the API of OpenAI, only on this Mac.\n"
                         "tidy writes the parts of the file again that lie in many small pieces on the\n"
                         "SSD. No program may use the file meanwhile.\n"
                         "copy writes the model to a second SSD, or only this share of it, so that both\n"
                         "bring the experts at once.\n\n"
                         "  --share S        share of the experts that stays in memory, up to 1\n"
                         "                   (as many as fit)\n"
                         "  --cpu S          share of the experts that the CPU calculates while the\n"
                         "                   model reads a text (up to 0.3, more for a long text)\n"
                         "  --temperature T  0 always takes the most likely token, 1 draws one by\n"
                         "                   its probability (0)\n"
                         "  --min-p P        leaves out tokens that are less than P times as likely\n"
                         "                   as the best one (0)\n"
                         "  --seed N         the same number gives the same answer again\n"
                         "  --context N      tokens that a conversation can have (8192)\n"
                         "  --keep GB        keeps what the model remembers of long texts in\n"
                         "                   ~/Library/Caches/rowhide, at most so much, and goes on\n"
                         "                   with them after a new start without reading them again\n"
                         "  --copy FILE      the copy on the second SSD\n"
                         "  --port N         for serve (8080)\n\n"
                         "The tests use some more, see src/trials.h.\n");
    return 2;
  }
  if (what == "drop") {
    std::printf("%.4f\n", rowhide::drop_from_cache(argv[2]));
    return 0;
  }
  if (what == "tidy") {
    put_together(argv[2]);
    return 0;
  }
  const auto check_pieces = [&] {
    if (!rowhide::is_half_tidy(argv[2])) return;
    throw std::runtime_error(std::string("rowhide tidy is not done with this file, or was stopped. ") +
                             "If it does not run any more, start it again: rowhide tidy \"" + argv[2] + "\"");
  };
  check_pieces();
  const Gguf file(argv[2]);
  check_pieces();  // it may have begun just now, see tidy()
  if (what == "share") {
    std::printf("%.2f\n", choose_share(Needs(file, options.context_of_talk()), number(argv[3]), INFINITY));
    return 0;
  }
  if (what == "copy") {
    const double wanted = argc == 5 ? number(argv[4]) : 1;
    if (!(wanted > 0 && wanted <= 1)) throw std::runtime_error("SHARE is a number above 0 and up to 1");
    if (options.share > 0) throw std::runtime_error("the share of a copy comes last: copy MODEL FILE SHARE");
    if (!options.copy.empty()) throw std::runtime_error("--copy uses a copy, and copy makes one: not both at once");
    return copy_model(file, argv[3], wanted) ? 0 : 1;
  }
  std::optional<rowhide::Copy> second;
  if (!options.copy.empty()) second = rowhide::find_copy(file, options.copy);
  const rowhide::Copy *const copy = second ? &*second : nullptr;
  if (copy != nullptr && on_same_disk(file.path(), copy->path)) {
    std::fprintf(stderr, "the copy lies on the same SSD as the model, so it does not help\n");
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
    std::vector<int> question = tokenizer.conversation({});  // or an error, before it takes long
    if (tokenizer.guesses_form()) {
      std::fprintf(stderr, "Rowhide does not know the chat template of this model, so it may answer badly\n");
    }
    if (what == "ask") question = tokenizer.conversation(std::vector<rowhide::Message>{{"user", argv[3]}});
    const int count = argc == 5 ? count_in(argv[4]) : 1024;
    Gpu gpu;
    wait_for_turn(file);
    const int size = what == "ask" ? static_cast<int>(question.size()) + count + 1 : options.context_of_talk();
    const Needs needs(file, size);
    if (options.share == 0) {
      share = choose_share(needs, static_cast<double>(rowhide::take_note().free_bytes),
                           std::min(static_cast<double>(gpu.most_memory()), most_for_model() + kSpare));
    }
    warn_of_memory(needs, share);
    warn_of_pieces(file, share);
    rowhide::Weights weights(gpu, file, share, size, copy);
    // The settings come from the start of the program, and the weights from now. With a copy, they come from a
    // file that is open since then, even if its name belongs to another one now.
    const std::string mark = rowhide::mark_of(file.about());
    if (rowhide::mark_of_file(file.path()) != mark) {
      throw std::runtime_error(file.path() + " has changed while it was loaded");
    }
    if (copy != nullptr) say_what_copy_brought(weights);
    weights.cpu = options.cpu;
    Model model(weights, size);
    model.choose_by(options.sampling);
    std::optional<Shelf> room;
    if (options.keep > 0) {
      const char *const home = std::getenv("HOME");
      if (!home || !*home) throw std::runtime_error("--keep needs the variable HOME");
      room.emplace(std::string(home) + "/Library/Caches/rowhide", options.keep,
                   mark + all_of_program());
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
  const std::vector<std::vector<int>> texts = rowhide::texts_in(argv[3]);
  const std::vector<std::string> others(argv + 4, argv + argc);
  Gpu gpu;
  const double start = now_ms();
  wait_for_turn(file);
  const int context = rowhide::context_for(what, texts, others, options.context);
  warn_of_memory(Needs(file, context), share);
  rowhide::Weights weights(gpu, file, share, context, copy);
  weights.cpu = options.cpu;
  const size_t all = weights.text_start > 0 ? weights.text_start : weights.memory.bytes;
  const size_t experts = weights.store ? all - weights.store_start : 0;
  std::fprintf(stderr, "loaded in %.2f s: %zu MiB, %zu of them for a part of the experts\n",
               (now_ms() - start) / 1e3, all >> 20, experts >> 20);
  return rowhide::try_out(weights, file, what, texts, others, options.sampling, options.single, context);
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
