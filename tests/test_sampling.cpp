// Does the GPU draw the tokens with the right probabilities? A second calculation of the same in
// double precision has to find the same tokens, and many draws have to follow the probabilities.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "gpu.h"
#include "shared.h"

using rowhide::Gpu;
using rowhide::Memory;
using rowhide::Place;
using rowhide::Step;

namespace {

constexpr int kPart = 4096;  // PART in the kernels

// Philox 4x32 with 10 rounds
std::array<uint32_t, 4> random_bits(std::array<uint32_t, 4> c, std::array<uint32_t, 2> key) {
  for (int i = 0; i < 10; i++) {
    const uint64_t a = uint64_t{0xD2511F53} * c[0], b = uint64_t{0xCD9E8D57} * c[2];
    c = {static_cast<uint32_t>(b >> 32) ^ c[1] ^ key[0], static_cast<uint32_t>(b),
         static_cast<uint32_t>(a >> 32) ^ c[3] ^ key[1], static_cast<uint32_t>(a)};
    key[0] += 0x9E3779B9, key[1] += 0xBB67AE85;
  }
  return c;
}

// The examples that come with Random123, the library of its authors
void test_random_bits() {
  using Four = std::array<uint32_t, 4>;
  constexpr uint32_t kAll = 0xffffffff;
  assert((random_bits({0, 0, 0, 0}, {0, 0}) ==
          Four{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}));
  assert((random_bits({kAll, kAll, kAll, kAll}, {kAll, kAll}) ==
          Four{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}));
  assert((random_bits({0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344}, {0xa4093822, 0x299f31d0}) ==
          Four{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}));
}

struct Setting {
  double temperature, min_p;
  uint64_t seed;
};

// Draws a token for each position from 0 to count - 1.
std::vector<int> draw(Gpu &gpu, const std::vector<float> &scores, int words, const Setting &setting,
                      int count) {
  const int parts = (words + kPart - 1) / kPart;
  const Memory memory = gpu.allocate(scores.size() * sizeof(float));
  const Memory best = gpu.allocate(static_cast<size_t>(parts) * sizeof(Best));
  const Memory tokens = gpu.allocate(static_cast<size_t>(count) * sizeof(int));
  std::memcpy(memory.data, scores.data(), scores.size() * sizeof(float));
  const auto step = [&](const char *name, std::initializer_list<Place> places, int groups) {
    Step made;
    made.kernel = gpu.kernel(name, {});
    for (const Place &place : places) made.places[made.n_places++] = place;
    made.groups_x = static_cast<uint32_t>(groups);
    return made;
  };
  for (int at = 0; at < count; at++) {
    const Place here{tokens.id, static_cast<size_t>(at) * sizeof(int)};
    Step first = step("best_of_part", {{memory.id, 0}, {best.id, 0}}, parts);
    first.set_numbers(words);
    Step second = step("best_of_all", {{best.id, 0}, here}, 1);
    second.set_numbers(parts);
    Step third = step("draw_of_part", {{memory.id, 0}, here, {best.id, 0}}, parts);
    third.set_numbers(Draw{words, static_cast<float>(setting.temperature),
                           static_cast<float>(setting.min_p > 0 ? -std::log(setting.min_p) : 1e30),
                           at,
                           {static_cast<uint32_t>(setting.seed),
                            static_cast<uint32_t>(setting.seed >> 32)}});
    gpu.submit(std::vector{first, second, third, second});
  }
  gpu.finish();
  const auto *from = reinterpret_cast<const int *>(tokens.data);
  return {from, from + count};
}

// The token that the GPU should find, and how much better it is than the next one
std::pair<int, double> expected(const std::vector<float> &scores, int words, const Setting &setting,
                                int at) {
  double top = -INFINITY, best = -INFINITY, second = -INFINITY;
  for (int i = 0; i < words; i++) top = std::max(top, double{scores[static_cast<size_t>(i)]});
  int token = -1;
  std::array<uint32_t, 4> bits{};
  for (int i = 0; i < words; i++) {
    if (i % 4 == 0) {
      bits = random_bits({static_cast<uint32_t>(i / 4), static_cast<uint32_t>(at), 0, 0},
                         {static_cast<uint32_t>(setting.seed),
                          static_cast<uint32_t>(setting.seed >> 32)});
    }
    const double below = double{scores[static_cast<size_t>(i)]} - top;
    if (below < std::log(setting.min_p)) continue;  // of 0: minus infinity
    const double u = (static_cast<double>(bits[static_cast<size_t>(i % 4)]) + 0.5) / 4294967296.0;
    const double score = below / setting.temperature - std::log(-std::log1p(-u));
    if (score > best) {
      second = best, best = score, token = i;
    } else {
      second = std::max(second, score);
    }
  }
  return {token, best - second};
}

// 1 in 2^25 random numbers is so close to 1 that it rounds to it, and its logarithm is infinite. It
// must not take the chance from the only good token.
void test_rounding() {
  Gpu gpu;
  for (const auto &[seed, token] : {std::pair{4696u, 376}, {13045u, 138}, {22905u, 1611}}) {
    const auto at = static_cast<size_t>(token);
    assert(random_bits({static_cast<uint32_t>(at / 4), 0, 0, 0}, {seed, 0})[at % 4] >= 0xFFFFFF80);
    std::vector<float> scores(2000, 0);
    scores[at] = 100;
    assert(draw(gpu, scores, 2000, {1, 0.5, seed}, 1)[0] == token);
  }
}

void test_same_tokens() {
  Gpu gpu;
  std::mt19937 random(1);
  std::normal_distribution<float> normal(0, 3);
  int close = 0, all = 0;
  for (const int words : {1, 5, 4096, 5001, 128000, 130560}) {
    // what lies behind the last word would win if the GPU looked at it
    std::vector<float> scores(static_cast<size_t>(words) + 200, 1000.0F);
    for (int i = 0; i < words; i++) scores[static_cast<size_t>(i)] = normal(random);
    for (const Setting &setting : {Setting{1, 0, 7}, Setting{0.3, 0, uint64_t{5} << 40},
                                   Setting{1.7, 0.05, 123456789012345}, Setting{1, 1, 3}}) {
      constexpr int kDraws = 12;
      const std::vector<int> found = draw(gpu, scores, words, setting, kDraws);
      for (int at = 0; at < kDraws; at++, all++) {
        const auto [token, ahead] = expected(scores, words, setting, at);
        // two that are as good as the same may change places, because the GPU has only 32 bits
        if (ahead < 1e-4) close++;
        assert(found[static_cast<size_t>(at)] == token || ahead < 1e-4);
        if (setting.min_p == 1) {
          assert(scores[static_cast<size_t>(token)] ==
                 *std::max_element(scores.begin(), scores.begin() + words));
        }
      }
    }
  }
  assert(close * 20 < all);
}

// 20,000 draws from ten words: the counts follow the probabilities.
void test_probabilities() {
  Gpu gpu;
  std::vector<float> scores;
  for (int i = 0; i < 10; i++) scores.push_back(static_cast<float>(-0.4 * i) + 11.0F);
  for (const Setting &setting : {Setting{1, 0, 1}, Setting{0.6, 0, 2}, Setting{1, 0.25, 3}}) {
    std::vector<double> chance;
    double sum = 0;
    for (const float score : scores) {
      const double below = double{score} - 11;
      chance.push_back(std::exp(below) < setting.min_p ? 0 : std::exp(below / setting.temperature));
      sum += chance.back();
    }
    constexpr int kDraws = 20000;
    std::vector<int> count(scores.size());
    for (const int token : draw(gpu, scores, 10, setting, kDraws)) {
      count.at(static_cast<size_t>(token))++;
    }
    double apart = 0;  // chi-squared
    for (size_t i = 0; i < chance.size(); i++) {
      const double mean = kDraws * chance[i] / sum;
      if (chance[i] == 0) {
        assert(count[i] == 0);
      } else {
        apart += (count[i] - mean) * (count[i] - mean) / mean;
      }
    }
    assert(apart < 33.7);  // with 9 degrees of freedom, only 1 of 10,000 right ones is above
  }
}

}  // namespace

int main() {
  test_random_bits();
  test_rounding();
  test_same_tokens();
  test_probabilities();
  std::printf("sampling: ok\n");
}
