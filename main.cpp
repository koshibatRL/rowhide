// The engine on the command line.
//   engine tokens MODEL TEXT                 prints the tokens of a file with a text
//   engine scores MODEL TOKENS OUT EXPERTS   reads the tokens one at a time, writes the scores of
//                                            all words after each of them as floats, and the experts
//                                            that each layer chose
//   engine write MODEL TOKENS COUNT          goes on with the most likely tokens, prints them and
//                                            the time
//   engine compare MODEL TOKENS ROUNDS [KERNELS ...]   which kernels are the fastest? The first are
//                                            those of the program, the others are source files; the
//                                            text is the first one in TOKENS
// TOKENS is a file with the ids of the tokens, separated by spaces, one text per line.
#include <mach/mach_time.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "compare.h"
#include "gguf.h"
#include "gpu.h"
#include "model.h"
#include "tokenizer.h"

namespace {

using engine::Gguf;
using engine::Gpu;
using engine::Model;

constexpr int kAhead = 2;  // tokens that the GPU gets before it has finished the last one

double now_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

std::vector<std::vector<int>> texts_in(const std::string &path) {
  std::ifstream file(path);
  std::vector<std::vector<int>> texts;
  for (std::string line; std::getline(file, line);) {
    std::istringstream ids(line);
    texts.emplace_back(std::istream_iterator<int>(ids), std::istream_iterator<int>());
    if (texts.back().empty() || !ids.eof()) throw std::runtime_error(path + ": not a list of ids");
  }
  if (texts.empty()) throw std::runtime_error("no texts in " + path);
  return texts;
}

void scores(Model &model, const std::vector<int> &tokens, std::ofstream &out,
            std::ofstream &chosen) {
  model.forget();
  for (const int token : tokens) {
    model.read(token);
    model.wait();
    out.write(reinterpret_cast<const char *>(model.scores()),
              static_cast<std::streamsize>(sizeof(float)) * model.words());
    for (int layer = 0; layer < model.layers(); layer++) {
      for (const int expert : model.experts(layer)) chosen << expert << ' ';
      chosen << '\n';
    }
  }
}

void write(Model &model, const std::vector<int> &tokens, int count) {
  model.forget();
  const double start = now_ms();
  for (const int token : tokens) model.read(token), model.wait();
  const double read = now_ms();
  const int from = model.length();
  for (int i = 0; i < count; i++) {
    model.write();
    model.wait(kAhead);
  }
  model.wait();
  const double end = now_ms();
  std::printf("{\"read_ms\": %.3f, \"write_ms\": %.3f, \"gpu_ms\": %.3f, \"tokens\": [",
              (read - start) / static_cast<double>(tokens.size()), (end - read) / count,
              model.gpu_seconds() * 1e3);
  for (int i = 0; i < count; i++) std::printf(i ? ", %d" : "%d", model.written(from + i));
  std::printf("]}\n");
}

}  // namespace

int main(int argc, char **argv) try {
  const std::string what = argc > 1 ? argv[1] : "";
  const int wanted = what == "tokens" ? 4 : what == "write" ? 5 : what == "scores" ? 6 : 0;
  if (what == "compare" ? argc < 5 : argc != wanted) {
    std::fprintf(stderr, "usage: engine tokens MODEL TEXT\n"
                         "       engine scores MODEL TOKENS OUT EXPERTS\n"
                         "       engine write MODEL TOKENS COUNT\n"
                         "       engine compare MODEL TOKENS ROUNDS [KERNELS ...]\n");
    return 2;
  }
  const Gguf file(argv[2]);
  if (what == "tokens") {
    std::ifstream in(argv[3], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.empty()) throw std::runtime_error(std::string("nothing in ") + argv[3]);
    for (const int token : engine::Tokenizer(file).encode(text, true, true)) {
      std::printf("%d ", token);
    }
    std::printf("\n");
    return 0;
  }
  const std::vector<std::vector<int>> texts = texts_in(argv[3]);
  size_t longest = 0;
  for (const std::vector<int> &text : texts) longest = std::max(longest, text.size());
  const int count = what == "write" ? std::atoi(argv[4]) : 0;
  if (what == "write" && count < 1) throw std::runtime_error("nothing to write");
  Gpu gpu;
  const double start = now_ms();
  const engine::Weights weights(gpu, file);
  std::fprintf(stderr, "loaded in %.2f s\n", (now_ms() - start) / 1e3);
  if (what == "compare") {
    std::vector<engine::Contender> contenders{{"now", ""}};
    for (int i = 5; i < argc; i++) {
      std::ifstream in(argv[i]);
      const std::string source((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
      if (source.empty()) throw std::runtime_error(std::string("no kernels in ") + argv[i]);
      contenders.push_back({argv[i], source});
    }
    return engine::compare(weights, contenders, texts[0], std::max(1, std::atoi(argv[4]))) ? 0 : 3;
  }
  Model model(weights, static_cast<int>(longest) + count + 1);
  if (what == "scores") {
    std::ofstream out(argv[4], std::ios::binary), chosen(argv[5]);
    for (const std::vector<int> &text : texts) scores(model, text, out, chosen);
    if (!out.flush() || !chosen.flush()) throw std::runtime_error("cannot write the scores");
  } else {
    for (const std::vector<int> &text : texts) write(model, text, count);
  }
  return 0;
} catch (const std::exception &error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
