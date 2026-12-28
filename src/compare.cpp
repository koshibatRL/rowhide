#include "compare.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <memory>
#include <numeric>
#include <random>

#include "watch.h"

namespace rowhide {
namespace {

constexpr int kWritten = 72, kCounted = 60;  // tokens in a round; the first ones warm the GPU up
constexpr int kAhead = 2;  // tokens that the GPU gets before it has finished the last one
constexpr int kDraws = 4000;
constexpr double kEnough = 0.7;  // share of the rounds that have to be good
constexpr size_t kLeast = 8;     // rounds; with fewer, the interval is too narrow

double now_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

double median(std::vector<double> of) {
  const auto middle = of.begin() + static_cast<std::ptrdiff_t>(of.size() / 2);
  std::nth_element(of.begin(), middle, of.end());
  if (of.size() % 2 == 1) return *middle;
  return (*middle + *std::max_element(of.begin(), middle)) / 2;
}

struct Range {
  double value, low, high;
};

// The median and its 95% interval, from drawing the rounds again and again.
Range judged(const std::vector<double> &ratios) {
  std::mt19937 draw(0);
  std::uniform_int_distribution<size_t> pick(0, ratios.size() - 1);
  std::vector<double> medians(kDraws), some(ratios.size());
  for (double &each : medians) {
    for (double &one : some) one = ratios[pick(draw)];
    each = median(some);
  }
  std::sort(medians.begin(), medians.end());
  return {median(ratios), medians[kDraws / 40], medians[kDraws - 1 - kDraws / 40]};
}

}  // namespace

bool compare(const Weights &weights, const std::vector<Contender> &contenders,
             const std::vector<int> &text, int rounds) {
  const int context = static_cast<int>(text.size()) + kWritten;
  std::vector<std::string> names;
  std::vector<std::unique_ptr<Model>> models;
  const auto add = [&](const std::string &name, const std::string &source) {
    const int library = source.empty() ? 0 : weights.gpu.add_library(source);
    names.push_back(name);
    models.push_back(std::make_unique<Model>(weights, context, library,
                                             models.empty() ? nullptr : models[0].get()));
  };
  for (const Contender &each : contenders) add(each.name, each.source);
  add(contenders[0].name + ", again", contenders[0].source);

  std::vector<std::vector<double>> ms(models.size());
  std::vector<bool> same(models.size(), true);
  std::vector<std::string> spoiled;
  std::vector<size_t> order(models.size());
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 shuffle(1);
  for (int round = -1; round < rounds; round++) {  // the first one does not count
    std::shuffle(order.begin(), order.end(), shuffle);
    std::vector<double> took(models.size());
    std::vector<std::vector<int>> wrote(models.size());
    const Note before = take_note();
    for (const size_t i : order) {
      Model &model = *models[i];
      model.forget();
      for (const int token : text) model.read(token), model.wait(kAhead);
      double start = 0;
      for (int t = 0; t < kWritten; t++) {
        if (t == kWritten - kCounted) model.wait(), start = now_ms();
        model.write();
        model.wait(kAhead);
      }
      model.wait();
      took[i] = (now_ms() - start) / kCounted;
      model.finish();
      for (int t = 0; t < kWritten; t++) {
        wrote[i].push_back(model.written(static_cast<int>(text.size()) + t));
      }
    }
    for (size_t i = 0; i < models.size(); i++) same[i] = same[i] && wrote[i] == wrote[0];
    if (round < 0) continue;
    const std::vector<std::string> wrong = problems(before, take_note(), Limits{});
    if (!wrong.empty()) {
      spoiled.push_back(wrong[0]);
      continue;
    }
    for (size_t i = 0; i < took.size(); i++) ms[i].push_back(took[i]);
  }

  const size_t good = ms[0].size();
  const bool enough = static_cast<double>(good) >= kEnough * rounds && good >= kLeast;
  const bool alike = std::all_of(same.begin(), same.end(), [](bool each) { return each; });
  bool level = false;  // the first one is as fast as itself
  std::printf("{\"rounds\": %d, \"good\": %zu, \"enough\": %s", rounds, good,
              enough ? "true" : "false");
  for (size_t i = 0; i < models.size() && good > 0; i++) {
    std::vector<double> ratios(good);
    for (size_t r = 0; r < good; r++) ratios[r] = ms[i][r] / ms[0][r];
    const Range range = judged(ratios);
    if (i + 1 == models.size()) level = range.low <= 1 && range.high >= 1;
    std::printf(",\n \"%s\": {\"ms\": %.4f, \"ratio\": %.4f, \"low\": %.4f, \"high\": %.4f, "
                "\"same_tokens\": %s}",
                names[i].c_str(), median(ms[i]), range.value, range.low, range.high,
                same[i] ? "true" : "false");
  }
  std::printf(",\n \"spoiled\": [");
  for (size_t i = 0; i < spoiled.size(); i++) {
    std::printf("%s\"%s\"", i ? ", " : "", spoiled[i].c_str());
  }
  const bool valid = enough && alike && level;
  std::printf("],\n \"valid\": %s}\n", valid ? "true" : "false");
  return valid;
}

}  // namespace rowhide
