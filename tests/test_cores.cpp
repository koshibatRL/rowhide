// Compares the experts of the CPU with a slow calculation in double precision, and looks whether a
// token gets the same bits with other tokens around it, with more threads, and in every round.
#include "cores.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace {

using rowhide::Cores;
using rowhide::Format;

constexpr int kTokens = 600, kExperts = 12;

std::mt19937 rng(1);

// A matrix with random bits in its blocks, and the same weights in double precision
struct Matrix {
  std::vector<char> bytes;
  std::vector<double> weights;
};

double small_number() { return std::uniform_real_distribution<double>(0.0005, 0.002)(rng); }

void put_half(std::vector<char> &to, size_t at, float value) {
  const __fp16 half = static_cast<__fp16>(value);
  std::memcpy(&to[at], &half, 2);
}

double half_at(const std::vector<char> &from, size_t at) {
  __fp16 half;
  std::memcpy(&half, &from[at], 2);
  return static_cast<double>(half);
}

Matrix matrix(Format format, int width, int rows) {
  Matrix m;
  const auto count = static_cast<size_t>(width) * static_cast<size_t>(rows);
  m.weights.resize(count);
  if (format == Format::kF32) {
    m.bytes.resize(count * 4);
    for (size_t i = 0; i < count; i++) {
      const auto value = static_cast<float>(std::normal_distribution<double>(0, 0.03)(rng));
      std::memcpy(&m.bytes[4 * i], &value, 4), m.weights[i] = static_cast<double>(value);
    }
    return m;
  }
  const bool four = format == Format::kQ4K;
  const size_t size = four ? 144 : 210;
  m.bytes.resize(count / 256 * size);
  for (char &each : m.bytes) each = static_cast<char>(rng());
  for (size_t b = 0; b < count / 256; b++) {
    const size_t at = b * size;
    const auto byte = [&](size_t i) { return static_cast<int>(static_cast<uint8_t>(m.bytes[at + i])); };
    double *to = &m.weights[b * 256];
    if (four) {  // d, dmin, 8 scales and 8 minima of 6 bits, 256 numbers of 4 bits
      put_half(m.bytes, at, static_cast<float>(small_number() / 8));
      put_half(m.bytes, at + 2, static_cast<float>(small_number() / 8));
      for (size_t i = 0; i < 256; i++) {
        const size_t part = i / 32, j = part % 4;
        const int s = part < 4 ? byte(4 + j) % 64 : byte(12 + j) % 16 + byte(4 + j) / 64 * 16;
        const int l = part < 4 ? byte(8 + j) % 64 : byte(12 + j) / 16 + byte(8 + j) / 64 * 16;
        const int both = byte(16 + i / 64 * 32 + i % 32), q = i % 64 < 32 ? both % 16 : both / 16;
        to[i] = half_at(m.bytes, at) * s * q - half_at(m.bytes, at + 2) * l;
      }
    } else {  // 256 numbers of 4 bits, 256 of 2 bits, 16 scales, d
      put_half(m.bytes, at + 208, static_cast<float>(small_number() / 64));
      for (size_t i = 0; i < 256; i++) {
        const size_t half = i / 128, j = i % 128;
        const int both = byte(half * 64 + j % 64), low = j < 64 ? both % 16 : both / 16;
        const int high = byte(128 + half * 32 + j % 32) >> (j / 32 * 2) & 3;
        const auto scale = static_cast<int8_t>(byte(192 + i / 16));
        to[i] = half_at(m.bytes, at + 208) * scale * (low + 16 * high - 32);
      }
    }
  }
  return m;
}

struct Model {
  Cores::Sizes sizes;
  std::vector<Matrix> gate, up, down;
  std::vector<float> x;                        // of all tokens
  std::vector<std::vector<Cores::Use>> uses;   // of each expert

  Model(Format in, Format out, int width, int hidden) : sizes{in, out, width, hidden} {
    for (int e = 0; e < kExperts; e++) {
      gate.push_back(matrix(in, width, hidden)), up.push_back(matrix(in, width, hidden));
      down.push_back(matrix(out, hidden, width));
    }
    for (int i = 0; i < kTokens * width; i++) {
      x.push_back(static_cast<float>(std::normal_distribution<double>(0, 1)(rng)));
    }
    // expert 3 gets one token, expert 5 all, and token 7 no expert but that
    uses.resize(kExperts);
    for (int t = 0; t < kTokens; t++) {
      for (int e = 0; e < kExperts; e++) {
        const bool wanted = e == 3 ? t == 100 : e == 5 ? t != 8 : t != 7 && t != 8 && rng() % 8 == 0;
        if (wanted) uses[static_cast<size_t>(e)].push_back({t, static_cast<float>(small_number() * 100)});
      }
    }
  }

  std::vector<float> run(Cores &cores, const std::vector<int> &tokens, bool slowly) const {
    const auto width = static_cast<size_t>(sizes.width);
    std::vector<float> rows, sum(tokens.size() * width, std::numeric_limits<float>::quiet_NaN());
    for (const int t : tokens) {
      const float *from = &x[static_cast<size_t>(t) * width];
      rows.insert(rows.end(), from, from + width);
    }
    cores.begin(sizes, rows.data(), sum.data(), static_cast<int>(tokens.size()));
    std::vector<int> given, finished;
    for (int e = 0; e < kExperts; e++) {
      const auto i = static_cast<size_t>(e);
      Cores::Expert expert{e, gate[i].bytes.data(), up[i].bytes.data(), down[i].bytes.data(), {}};
      for (const Cores::Use &use : uses[i]) {
        const auto at = std::lower_bound(tokens.begin(), tokens.end(), use.token);
        if (at == tokens.end() || *at != use.token) continue;
        expert.uses.push_back({static_cast<int>(at - tokens.begin()), use.weight});
      }
      if (expert.uses.empty()) continue;
      given.push_back(e);
      cores.give(std::move(expert));
      if (slowly) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 2000));
      for (const int name : cores.finished()) finished.push_back(name);
    }
    while (!cores.wait(50)) {
      for (const int name : cores.finished()) finished.push_back(name);
    }
    for (const int name : cores.finished()) finished.push_back(name);
    std::sort(finished.begin(), finished.end());
    assert(finished == given && cores.finished().empty());
    return sum;
  }
};

// The largest error of a row, as a share of the size of its numbers
double error_of(const Model &m, const std::vector<float> &sum) {
  const auto width = static_cast<size_t>(m.sizes.width), hidden = static_cast<size_t>(m.sizes.hidden);
  std::vector<double> right(static_cast<size_t>(kTokens) * width, 0.0);
  for (size_t e = 0; e < m.uses.size(); e++) {
    for (const Cores::Use &use : m.uses[e]) {
      const float *x = &m.x[static_cast<size_t>(use.token) * width];
      std::vector<double> half(hidden);
      for (size_t i = 0; i < hidden; i++) {
        double g = 0, u = 0;
        for (size_t j = 0; j < width; j++) {
          g += m.gate[e].weights[i * width + j] * static_cast<double>(x[j]);
          u += m.up[e].weights[i * width + j] * static_cast<double>(x[j]);
        }
        half[i] = g / (1 + std::exp(-g)) * u;
      }
      for (size_t i = 0; i < width; i++) {
        double y = 0;
        for (size_t j = 0; j < hidden; j++) y += m.down[e].weights[i * hidden + j] * half[j];
        right[static_cast<size_t>(use.token) * width + i] += static_cast<double>(use.weight) * y;
      }
    }
  }
  double worst = 0;
  for (size_t t = 0; t < kTokens; t++) {
    double square = 0, wrong = 0;
    for (size_t i = t * width; i < (t + 1) * width; i++) {
      assert(!std::isnan(sum[i]));
      square += right[i] * right[i];
      wrong = std::max(wrong, std::abs(static_cast<double>(sum[i]) - right[i]));
    }
    if (square == 0) assert(wrong == 0);  // no expert: exactly nothing
    if (square > 0) worst = std::max(worst, wrong / std::sqrt(square / static_cast<double>(width)));
  }
  return worst;
}

}  // namespace

int main() {
  assert(rowhide::best_share({6, 3, 16}, 2048) == 0.3 && rowhide::best_share({6, 3, 16}, 100) == 0.2);
  assert(rowhide::best_share({6, 3, 16}, 512) == 0.25);
  assert(rowhide::best_share({8, 4, 32}, 2048) == 0.15 && rowhide::best_share({4, 4, 7}, 8) == 0.1);
  const rowhide::Chip here = rowhide::chip();
  assert(here.fast_cores > 0 && here.for_each_unit > 0 && here.gpu_cores > 0);
  Cores one(1), five(5);
  std::vector<int> all(kTokens);
  for (int t = 0; t < kTokens; t++) all[static_cast<size_t>(t)] = t;
  double worst = 0;
  const Model models[] = {{Format::kQ4K, Format::kQ4K, 512, 768}, {Format::kQ4K, Format::kQ6K, 256, 512},
                          {Format::kQ6K, Format::kF32, 768, 288}, {Format::kF32, Format::kF32, 32, 32}};
  for (const Model &m : models) {
    const std::vector<float> sum = m.run(five, all, false);
    const double error = error_of(m, sum);
    assert(error < 1.5e-5);  // so far up to 5.9e-6
    worst = std::max(worst, error);
    const auto width = static_cast<size_t>(m.sizes.width);
    for (int round = 0; round < 12; round++) {  // some of the tokens, down to a single one
      std::vector<int> some;
      for (const int t : all) {
        const bool wanted = round == 0   ? t == 100
                            : round == 1 ? t == 7 || t == 8
                                         : rng() % 12 <= static_cast<unsigned>(round);
        if (wanted) some.push_back(t);
      }
      const std::vector<float> part = m.run(round % 2 == 0 ? one : five, some, round % 3 == 0);
      for (size_t i = 0; i < some.size(); i++) {
        assert(std::memcmp(&part[i * width], &sum[static_cast<size_t>(some[i]) * width], width * 4) == 0);
      }
    }
  }
  std::printf("cores: ok, the largest error is %.1e\n", worst);
}
