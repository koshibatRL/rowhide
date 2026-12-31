// The slow way to run a model, as an answer that nobody has to trust blindly: every number in
// double precision, every weight decoded one by one, no tricks.
//
// It checks single tokens of a text that the engine has read, each on its own, and takes from the
// trace of the engine what the tokens before have left behind: keys and values, and the state of
// the convolutions. For its own token, it compares them. This has two reasons. The engine keeps
// keys and values as halves, and a tiny error before that may round a number to the other side,
// a thousand times further away. And the router may find two experts almost equally good, so that
// a tiny error changes the choice. After either, all later numbers differ, although nobody made a
// mistake. So the reference goes on with the numbers and the choices of the engine, and says how
// wrong they are.
//
// Arguments: the model, a file with one text (ids of tokens), the scores and the trace that the
// engine had for it ("rowhide scores"), and the positions to check, for which there are scores in
// the same order. For each it prints
//   error   of the scores: the sum of the squared differences over the sum of the squares
//   choice  by how much an expert that was left out was better than one that was chosen, at most
//   state   the largest error of what a layer has kept, like that of the scores; for halves, only
//           what is more than rounding
// A few tokens make every tiny error grow from layer to layer, in any calculation. To see how much,
// it calculates a token again if one of its errors is above USUAL, kShakes times, and changes each
// result at random, by kEngine times as much as rounding it to 32 bits would. Then the errors of
// ordinary tokens are as large as those of the engine, see docs/log.md. Smaller changes would not do,
// even if scaled up: what is left of the state without its rounding does not grow in proportion. It prints
//   shaken_error, shaken_state   the errors of these, on average; 0 if there was no need
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "gguf.h"

#ifndef USUAL
#define USUAL 5e-11
#endif

namespace {

constexpr size_t kShakes = 64;
const double kEngine = std::sqrt(41);

using rowhide::Format;
using rowhide::Gguf;
using rowhide::Tensor;
using Vector = std::vector<double>;

double half_at(const uint8_t *p) {
  __fp16 value;
  std::memcpy(&value, p, 2);
  return static_cast<double>(value);
}

// The distance from x to the numbers that round to the half h.
double beyond_rounding(double x, __fp16 h) {
  int exponent = 0;
  std::frexp(static_cast<double>(h), &exponent);
  const double step = std::ldexp(1, std::max(exponent - 11, -24));
  return std::max(0.0, std::abs(x - static_cast<double>(h)) - step / 2);
}

// Decodes a row as the comments of ggml-common.h describe the formats.
void decode(Format format, const uint8_t *p, size_t n, double *to) {
  if (format == Format::kF32) {
    for (size_t i = 0; i < n; i++) {
      float value;
      std::memcpy(&value, p + 4 * i, 4);
      to[i] = static_cast<double>(value);
    }
    return;
  }
  for (size_t b = 0; b < n / 256; b++, to += 256) {
    if (format == Format::kQ4K) {  // 2 halves, 8 scales and 8 minima of 6 bits, 256 times 4 bits
      const uint8_t *block = p + 144 * b, *s = block + 4, *q = block + 16;
      for (size_t k = 0; k < 8; k++) {
        const int scale = k < 4 ? s[k] & 63 : (s[k + 4] & 15) | (s[k - 4] >> 6) << 4;
        const int least = k < 4 ? s[k + 4] & 63 : (s[k + 4] >> 4) | (s[k] >> 6) << 4;
        for (size_t i = 0; i < 32; i++) {
          const int both = q[32 * (k / 2) + i], w = k % 2 ? both >> 4 : both & 15;
          to[32 * k + i] = half_at(block) * scale * w - half_at(block + 2) * least;
        }
      }
    } else if (format == Format::kQ6K) {  // 256 times 4 bits, 2 bits, 16 scales, 1 half
      const uint8_t *block = p + 210 * b;
      for (size_t i = 0; i < 256; i++) {
        const size_t g = i / 128, part = i % 128 / 32, k = i % 32;
        const int low = block[64 * g + 32 * (part % 2) + k] >> (part < 2 ? 0 : 4) & 15;
        const int high = block[128 + 32 * g + k] >> (2 * part) & 3;
        const int scale = static_cast<int8_t>(block[192 + i / 16]);
        to[i] = half_at(block + 208) * scale * ((low | high << 4) - 32);
      }
    } else {
      throw std::runtime_error("the reference does not know this format");
    }
  }
}

class Reference {
 public:
  explicit Reference(const std::string &path) : file_(path) {
    const int fd = open(path.c_str(), O_RDONLY);
    for (const Tensor &t : file_.tensors()) size_ = std::max(size_, t.offset + t.bytes);
    data_ = static_cast<const uint8_t *>(mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (data_ == MAP_FAILED) throw std::runtime_error("cannot map the file");
    kind_ = std::string(file_.text("general.architecture"));
    layers_ = number("block_count");
    heads_ = number("attention.head_count");
    const bool experts = file_.has(kind_ + ".expert_count");
    softmax_ = kind_ == "qwen3moe";
    used_ = experts ? number("expert_used_count") : 0;
    dense_ = !experts ? layers_ : softmax_ ? 0 : number("leading_dense_block_count");
    eps_ = static_cast<double>(static_cast<float>(real("attention.layer_norm_rms_epsilon")));
    base_ = real("rope.freq_base");
    scale_ = file_.has(kind_ + ".expert_weights_scale") ? real("expert_weights_scale") : 1;
    for (size_t l = 0; l < layers_; l++) {
      const std::string layer = "blk." + std::to_string(l) + ".";
      starts_.push_back(per_token_);
      if (l >= dense_) per_token_ += used_ * sizeof(int);
      const Tensor *k = file_.find(layer + "attn_k.weight");
      per_token_ += k ? 2 * static_cast<size_t>(k->shape[1]) * sizeof(__fp16)
                      : static_cast<size_t>(file_.integer(kind_ + ".embedding_length")) *
                            sizeof(float);
    }
  }

  void set_trace(std::vector<char> trace) { trace_ = std::move(trace); }
  size_t trace_bytes_per_token() const { return per_token_; }

  struct Verdict {
    double choice = 0, state = 0;
    std::vector<Vector> kept;  // what each layer should have kept
  };

  // The scores after the token at a position. If there is an exact verdict already, it shakes all
  // results, and the state is how wrong that would be for an engine, compared with the exact one.
  Vector scores(size_t token, size_t at, Verdict &verdict, const Verdict *exact = nullptr, size_t shake = 0) const {
    exact_ = exact;
    random_.seed(at * kShakes + shake), normal_.reset();  // so that each shake is always the same
    Vector x = row(file_.tensor("token_embd.weight"), token);
    for (size_t l = 0; l < layers_; l++) {
      const std::string layer = "blk." + std::to_string(l) + ".";
      const Vector before = norm(x, layer + "attn_norm.weight");
      add(x, file_.find(layer + "attn_q.weight") ? attention(l, layer, before, at, verdict)
                                                : convolution(l, layer, before, at, verdict));
      add(x, feed_forward(l, layer, norm(x, layer + "ffn_norm.weight"), at, verdict));
    }
    const Tensor *own = file_.find("output.weight");
    const bool usual = file_.find("output_norm.weight") != nullptr;
    return times(own ? *own : file_.tensor("token_embd.weight"),
                 norm(x, usual ? "output_norm.weight" : "token_embd_norm.weight"));
  }

 private:
  // What the engine noted for a token and a layer: the chosen experts, then what it has kept.
  template <typename T>
  std::vector<T> traced(size_t at, size_t l, size_t first, size_t count) const {
    std::vector<T> out(count);
    const size_t from = at * per_token_ + starts_[l] + first * sizeof(T);
    if (from + count * sizeof(T) > trace_.size()) throw std::runtime_error("the trace is short");
    std::memcpy(out.data(), trace_.data() + from, count * sizeof(T));
    return out;
  }
  size_t experts_bytes(size_t l) const { return l >= dense_ ? used_ * sizeof(int) : 0; }

  size_t number(const char *what) { return static_cast<size_t>(file_.integer(kind_ + "." + what)); }
  double real(const char *what) { return file_.real(kind_ + "." + what); }

  Vector row(const Tensor &w, size_t r) const {
    const auto n = static_cast<size_t>(w.shape[0]);
    Vector out(n);
    decode(w.format, data_ + w.offset + r * rowhide::row_bytes(w.format, w.shape[0]), n, out.data());
    return out;
  }

  // w*x for a matrix, or for one of several matrices of the same size
  Vector times(const Tensor &w, const Vector &x, size_t which = 0) const {
    const auto rows = static_cast<size_t>(w.shape[1]);
    if (x.size() != static_cast<size_t>(w.shape[0])) throw std::runtime_error(w.name + ": size");
    Vector out(rows);
    for (size_t r = 0; r < rows; r++) {
      const Vector weights = row(w, which * rows + r);
      out[r] = std::inner_product(x.begin(), x.end(), weights.begin(), 0.0);
      if (!exact_) continue;
      double squares = 0;
      for (size_t i = 0; i < x.size(); i++) squares += x[i] * x[i] * weights[i] * weights[i];
      out[r] += rounding() * std::sqrt(squares);  // of all products, each on its own
    }
    return out;
  }

  // The relative error of a number that is rounded to 32 bits, as if it were random. It is at most
  // 2^-24 and evenly spread, and the sum of many of them follows the normal distribution.
  static double rounding() {
    return kEngine * std::ldexp(1, -24) / std::sqrt(3) * normal_(random_);
  }
  static double rounded(double x) { return exact_ ? x * (1 + rounding()) : x; }

  static void add(Vector &x, const Vector &y) {
    for (size_t i = 0; i < x.size(); i++) x[i] = rounded(x[i] + y[i]);
  }

  Vector norm(const Vector &x, const std::string &weights) const {
    const Vector g = row(file_.tensor(weights), 0);
    double squares = 0;
    for (const double v : x) squares += v * v;
    const double by = 1 / std::sqrt(squares / static_cast<double>(x.size()) + eps_);
    Vector out(x.size());
    for (size_t i = 0; i < x.size(); i++) out[i] = rounded(x[i] * by * g[i]);
    return out;
  }

  static double sigmoid(double v) { return 1 / (1 + std::exp(-v)); }

  // Turns the pairs (i, i + half the head) by an angle that depends on the position. In the files of
  // Llama, the pairs are neighbors. From 3.1 on, they also have a factor for each.
  Vector turned(const Vector &x, size_t at) const {
    const size_t half = x.size() / 2;
    const Tensor *slower = file_.find("rope_freqs.weight");
    const Vector by = slower ? row(*slower, 0) : Vector(half, 1.0);
    Vector out(x.size());
    for (size_t i = 0; i < half; i++) {
      const double angle = static_cast<double>(at) / by[i] *
                           std::pow(base_, -static_cast<double>(i) / static_cast<double>(half));
      const size_t a = kind_ == "llama" ? 2 * i : i, b = kind_ == "llama" ? 2 * i + 1 : i + half;
      out[a] = rounded(x[a] * std::cos(angle)) - rounded(x[b] * std::sin(angle));
      out[b] = rounded(x[a] * std::sin(angle)) + rounded(x[b] * std::cos(angle));
    }
    return out;
  }

  Vector attention(size_t l, const std::string &layer, const Vector &x, size_t at,
                   Verdict &verdict) const {
    const Vector q = times(file_.tensor(layer + "attn_q.weight"), x);
    const Vector k = times(file_.tensor(layer + "attn_k.weight"), x);
    const Vector v = times(file_.tensor(layer + "attn_v.weight"), x);
    const size_t width = q.size() / heads_, heads_kv = k.size() / width;
    const auto part = [&](const Vector &all, size_t h) {
      return Vector(all.begin() + static_cast<std::ptrdiff_t>(h * width),
                    all.begin() + static_cast<std::ptrdiff_t>((h + 1) * width));
    };
    const bool norms = file_.find(layer + "attn_q_norm.weight") != nullptr;
    Vector own;  // the keys and values that the engine should have kept
    for (size_t h = 0; h < heads_kv; h++) {
      const Vector key =
          turned(norms ? norm(part(k, h), layer + "attn_k_norm.weight") : part(k, h), at);
      own.insert(own.end(), key.begin(), key.end());
    }
    own.insert(own.end(), v.begin(), v.end());
    std::vector<std::vector<__fp16>> kept;  // of all tokens
    for (size_t t = 0; t <= at; t++) {
      kept.push_back(traced<__fp16>(t, l, experts_bytes(l) / sizeof(__fp16), own.size()));
    }
    // Only the numbers of the engine go on from here, also if we shake: otherwise some of ours would
    // round to the other side, and the exact calculation did not have that error either.
    const std::vector<__fp16> its = exact_ ? std::vector<__fp16>(own.begin(), own.end()) : kept[at];
    const Vector &right = exact_ ? exact_->kept[l] : own;
    for (const size_t first : {size_t{0}, k.size()}) {
      double apart = 0, squares = 0;
      for (size_t i = first; i < first + k.size(); i++) {
        apart += std::pow(beyond_rounding(right[i], its[i]), 2);
        squares += right[i] * right[i];
      }
      note(verdict.state, apart / squares);
    }
    verdict.kept.push_back(own);
    Vector out(q.size());
    for (size_t h = 0; h < heads_; h++) {
      const size_t from = h / (heads_ / heads_kv) * width;
      const Vector query =
          turned(norms ? norm(part(q, h), layer + "attn_q_norm.weight") : part(q, h), at);
      Vector score(at + 1);
      for (size_t t = 0; t <= at; t++) {
        double squares = 0;
        for (size_t i = 0; i < width; i++) {
          const double product = query[i] * static_cast<double>(kept[t][from + i]);
          score[t] += product, squares += product * product;
        }
        score[t] = rounded(score[t] + (exact_ ? rounding() * std::sqrt(squares) : 0));
        score[t] = rounded(score[t] / std::sqrt(static_cast<double>(width)));
      }
      const double top = *std::max_element(score.begin(), score.end());
      double sum = 0;
      for (double &each : score) sum += each = rounded(std::exp(each - top));
      for (size_t t = 0; t <= at; t++) {
        for (size_t i = 0; i < width; i++) {
          out[h * width + i] += rounded(score[t] / sum * static_cast<double>(kept[t][k.size() + from + i]));
        }
      }
    }
    if (const Tensor *gate = file_.find(layer + "attn_gate.weight")) {
      const Vector g = times(*gate, x);
      for (size_t i = 0; i < out.size(); i++) out[i] *= rounded(sigmoid(g[i]));
    }
    return times(file_.tensor(layer + "attn_output.weight"), out);
  }

  Vector convolution(size_t l, const std::string &layer, const Vector &x, size_t at,
                     Verdict &verdict) const {
    const Vector bcx = times(file_.tensor(layer + "shortconv.in_proj.weight"), x);
    const size_t n = x.size();
    const auto kept = [&](size_t back) {
      return back > at ? std::vector<float>(n)
                       : traced<float>(at - back, l, experts_bytes(l) / sizeof(float), n);
    };
    const std::vector<float> older = kept(2), newer = kept(1), newest = kept(0);
    Vector out(n), own(n);
    double apart = 0, squares = 0;
    for (size_t i = 0; i < n; i++) {
      const Vector taps = row(file_.tensor(layer + "shortconv.conv.weight"), i);
      const double now = bcx[i] * bcx[2 * n + i];
      out[i] = bcx[n + i] * (static_cast<double>(older[i]) * taps[0] +
                             static_cast<double>(newer[i]) * taps[1] + now * taps[2]);
      apart += std::pow((exact_ ? exact_->kept[l][i] : static_cast<double>(newest[i])) - now, 2);
      squares += now * now, own[i] = now;
    }
    note(verdict.state, apart / squares);
    verdict.kept.push_back(own);
    return times(file_.tensor(layer + "shortconv.out_proj.weight"), out);
  }

  Vector expert(const std::string &layer, const std::string &end, size_t which,
                const Vector &x) const {
    Vector gate = times(file_.tensor(layer + "ffn_gate" + end), x, which);
    const Vector up = times(file_.tensor(layer + "ffn_up" + end), x, which);
    for (size_t i = 0; i < gate.size(); i++) gate[i] = rounded(gate[i] * sigmoid(gate[i]) * up[i]);
    return times(file_.tensor(layer + "ffn_down" + end), gate, which);
  }

  Vector feed_forward(size_t l, const std::string &layer, const Vector &x, size_t at,
                      Verdict &verdict) const {
    if (l < dense_) return expert(layer, ".weight", 0, x);
    Vector p = times(file_.tensor(layer + "ffn_gate_inp.weight"), x);
    const Vector bias = softmax_ ? Vector(p.size()) : row(file_.tensor(layer + "exp_probs_b.bias"), 0);
    if (softmax_) {
      const double top = *std::max_element(p.begin(), p.end());
      double all = 0;
      for (double &each : p) all += each = std::exp(each - top);
      for (double &each : p) each /= all;
    } else {
      for (double &each : p) each = sigmoid(each);
    }
    const std::vector<int> ids = traced<int>(at, l, 0, used_);
    const std::vector<size_t> order(ids.begin(), ids.end());
    std::vector<bool> in(p.size());
    for (const size_t e : order) {
      if (e >= p.size() || in[e]) throw std::runtime_error("the chosen experts make no sense");
      in[e] = true;
    }
    // The sums need 64 bits. With 32, near experts would become equal, and any order of them right.
    double least = 1e9, best = -1e9;  // of those chosen, and of the others
    for (size_t e = 0; e < p.size(); e++) {
      if (in[e]) least = std::min(least, p[e] + bias[e]);
      else best = std::max(best, p[e] + bias[e]);
    }
    note(verdict.choice, best - least);
    double sum = 0;
    for (const size_t e : order) sum += p[e];
    sum = std::max(sum, 6.103515625e-5);  // as in llama.cpp
    Vector out(x.size());
    for (const size_t e : order) {
      Vector part = expert(layer, "_exps.weight", e, x);
      for (double &each : part) each *= p[e] / sum * scale_;
      add(out, part);
    }
    if (file_.find(layer + "ffn_gate_shexp.weight")) add(out, expert(layer, "_shexp.weight", 0, x));
    return out;
  }

  // The largest value so far. A number that is none stays.
  static void note(double &most, double value) {
    if (!(value <= most)) most = std::isfinite(value) ? value : 1e99;
  }

  Gguf file_;
  std::string kind_;
  const uint8_t *data_ = nullptr;
  uint64_t size_ = 0;
  size_t layers_ = 0, heads_ = 0, used_ = 0, dense_ = 0;
  double eps_ = 0, base_ = 0, scale_ = 1;
  bool softmax_ = false;  // of the scores of the experts
  std::vector<char> trace_;
  size_t per_token_ = 0;         // bytes of the trace
  std::vector<size_t> starts_;  // of the layers in them
  static inline thread_local std::mt19937_64 random_;
  static inline thread_local std::normal_distribution<double> normal_;
  static inline thread_local const Verdict *exact_ = nullptr;  // see scores(), which always sets it
};

// The sum of the squared differences over the sum of the squares
template <typename Number>
double error_of(const Number *theirs, const Vector &right) {
  double apart = 0, squares = 0;
  for (size_t i = 0; i < right.size(); i++) {
    apart += std::pow(static_cast<double>(theirs[i]) - right[i], 2), squares += right[i] * right[i];
  }
  return std::isfinite(apart / squares) ? apart / squares : 1e99;
}

template <typename T>
std::vector<T> all_of(const char *path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::vector<T> out(bytes.size() / sizeof(T));
  std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
  return out;
}

}  // namespace

int main(int argc, char **argv) try {
  if (argc < 6) throw std::runtime_error("usage: reference MODEL TEXT SCORES TRACE POSITION ...");
  Reference reference(argv[1]);
  std::ifstream in(argv[2]);
  const std::vector<size_t> tokens((std::istream_iterator<size_t>(in)),
                                   std::istream_iterator<size_t>());
  const std::vector<float> theirs = all_of<float>(argv[3]);
  std::vector<char> trace = all_of<char>(argv[4]);
  if (tokens.empty() || trace.size() != tokens.size() * reference.trace_bytes_per_token()) {
    throw std::runtime_error("the trace has another length than the text");
  }
  reference.set_trace(std::move(trace));
  const size_t words = theirs.size() / static_cast<size_t>(argc - 5);

  std::atomic<int> next{5}, failed{0};
  std::mutex printing, shaking;
  const auto work = [&] {
    for (int i = next++; i < argc; i = next++) try {
      const size_t at = std::stoul(argv[i]);
      Reference::Verdict verdict;
      const Vector ours = reference.scores(tokens.at(at), at, verdict);
      if (ours.size() != words) throw std::runtime_error("the scores have another length");
      const double error = error_of(theirs.data() + static_cast<size_t>(i - 5) * words, ours);
      double shaken_error = 0, shaken_state = 0;
      if (!(error <= USUAL && verdict.state <= USUAL)) {
        const std::lock_guard one_at_a_time(shaking);
        std::atomic<size_t> shakes{0};
        std::mutex adding;
        const auto shake = [&] {
          for (size_t s = shakes++; s < kShakes; s = shakes++) {
            Reference::Verdict shaken;
            const Vector its = reference.scores(tokens[at], at, shaken, &verdict, s);
            const std::lock_guard lock(adding);
            shaken_error += error_of(its.data(), ours) / kShakes, shaken_state += shaken.state / kShakes;
          }
        };
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; t++) threads.emplace_back(shake);
        for (std::thread &thread : threads) thread.join();
      }
      const std::lock_guard lock(printing);
      std::printf("{\"at\": %zu, \"error\": %.3g, \"choice\": %.3g, \"state\": %.3g, "
                  "\"shaken_error\": %.3g, \"shaken_state\": %.3g}\n",
                  at, error, verdict.choice, verdict.state, shaken_error, shaken_state);
      std::fflush(stdout);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "%s\n", error.what());
      failed = 1;
    }
  };
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; t++) threads.emplace_back(work);
  for (std::thread &thread : threads) thread.join();
  return failed;
} catch (const std::exception &error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
