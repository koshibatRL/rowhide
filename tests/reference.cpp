// The slow way to run a model, as an answer that nobody has to trust blindly: every number in
// double precision, every weight decoded one by one, no tricks. Only the cache rounds keys and
// values to halves, because the engine and llama.cpp do so, too.
//
// The router of a model may find two experts almost equally good. Then the smallest rounding error
// changes the choice, and all numbers after it, although nobody made a mistake. So the reference
// can take the choices of the engine, and says how wrong the worst of them is: by how much an
// expert that was left out has a better score than one that was chosen.
//
// Arguments: the model, a file with one text (ids of tokens), the scores and the experts that the
// engine had for it ("engine scores"), a file for the scores of the reference, and the largest
// error and the worst choice that are still good. The error is the sum of the squared differences
// over the sum of the squares. Prints the errors for each token, the worst choice, and the closest
// one: the smallest distance between the last expert that was chosen and the next. Stops after a
// token that is not good.
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "gguf.h"

namespace {

using engine::Format;
using engine::Gguf;
using engine::Tensor;
using Vector = std::vector<double>;

double half_at(const uint8_t *p) {
  __fp16 value;
  std::memcpy(&value, p, 2);
  return static_cast<double>(value);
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
    used_ = number("expert_used_count");
    dense_ = number("leading_dense_block_count");
    eps_ = static_cast<double>(static_cast<float>(real("attention.layer_norm_rms_epsilon")));
    base_ = real("rope.freq_base");
    scale_ = file_.has(kind_ + ".expert_weights_scale") ? real("expert_weights_scale") : 1;
    keys_.resize(layers_), values_.resize(layers_), state_.resize(layers_);
  }

  size_t layers() const { return layers_; }
  double worst = 0, closest = 1;

  Vector read(size_t token, const std::vector<std::vector<size_t>> &chosen) {
    chosen_ = chosen;
    Vector x = row(file_.tensor("token_embd.weight"), token);
    for (size_t l = 0; l < layers_; l++) {
      const std::string layer = "blk." + std::to_string(l) + ".";
      const Vector before = norm(x, layer + "attn_norm.weight");
      add(x, file_.find(layer + "attn_q.weight") ? attention(l, layer, before)
                                                : convolution(l, layer, before));
      add(x, feed_forward(l, layer, norm(x, layer + "ffn_norm.weight")));
    }
    at_++;
    const bool own = file_.find("output.weight") != nullptr;
    return times(file_.tensor(own ? "output.weight" : "token_embd.weight"),
                 norm(x, own ? "output_norm.weight" : "token_embd_norm.weight"));
  }

 private:
  size_t number(const char *what) { return static_cast<size_t>(file_.integer(kind_ + "." + what)); }
  double real(const char *what) { return file_.real(kind_ + "." + what); }

  Vector row(const Tensor &w, size_t r) const {
    const auto n = static_cast<size_t>(w.shape[0]);
    Vector out(n);
    decode(w.format, data_ + w.offset + r * engine::row_bytes(w.format, w.shape[0]), n, out.data());
    return out;
  }

  // w*x for a matrix, or for one of several matrices of the same size
  Vector times(const Tensor &w, const Vector &x, size_t which = 0) const {
    const auto rows = static_cast<size_t>(w.shape[1]);
    if (x.size() != static_cast<size_t>(w.shape[0])) throw std::runtime_error(w.name + ": size");
    Vector out(rows);
    const size_t workers = 8;
    std::vector<std::thread> threads;
    for (size_t t = 0; t < workers; t++) {
      threads.emplace_back([&, t] {
        for (size_t r = rows * t / workers; r < rows * (t + 1) / workers; r++) {
          const Vector weights = row(w, which * rows + r);
          out[r] = std::inner_product(x.begin(), x.end(), weights.begin(), 0.0);
        }
      });
    }
    for (std::thread &thread : threads) thread.join();
    return out;
  }

  static void add(Vector &x, const Vector &y) {
    for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
  }

  Vector norm(const Vector &x, const std::string &weights) const {
    const Vector g = row(file_.tensor(weights), 0);
    double squares = 0;
    for (const double v : x) squares += v * v;
    const double by = 1 / std::sqrt(squares / static_cast<double>(x.size()) + eps_);
    Vector out(x.size());
    for (size_t i = 0; i < x.size(); i++) out[i] = x[i] * by * g[i];
    return out;
  }

  static double sigmoid(double v) { return 1 / (1 + std::exp(-v)); }

  // Turns the pairs (i, i + half the head) by an angle that depends on the position.
  Vector turned(const Vector &x) const {
    const size_t half = x.size() / 2;
    Vector out(x.size());
    for (size_t i = 0; i < half; i++) {
      const double angle = static_cast<double>(at_) *
                           std::pow(base_, -static_cast<double>(i) / static_cast<double>(half));
      out[i] = x[i] * std::cos(angle) - x[i + half] * std::sin(angle);
      out[i + half] = x[i] * std::sin(angle) + x[i + half] * std::cos(angle);
    }
    return out;
  }

  Vector attention(size_t l, const std::string &layer, const Vector &x) {
    const Vector q = times(file_.tensor(layer + "attn_q.weight"), x);
    const Vector k = times(file_.tensor(layer + "attn_k.weight"), x);
    const Vector v = times(file_.tensor(layer + "attn_v.weight"), x);
    const size_t width = q.size() / heads_, heads_kv = k.size() / width;
    const auto part = [&](const Vector &all, size_t h) {
      return Vector(all.begin() + static_cast<std::ptrdiff_t>(h * width),
                    all.begin() + static_cast<std::ptrdiff_t>((h + 1) * width));
    };
    const bool norms = file_.find(layer + "attn_q_norm.weight") != nullptr;
    keys_[l].emplace_back(), values_[l].emplace_back();
    for (size_t h = 0; h < heads_kv; h++) {
      const Vector key = turned(norms ? norm(part(k, h), layer + "attn_k_norm.weight") : part(k, h));
      for (const double each : key) keys_[l].back().push_back(static_cast<__fp16>(each));
      for (const double each : part(v, h)) values_[l].back().push_back(static_cast<__fp16>(each));
    }
    Vector out(q.size());
    for (size_t h = 0; h < heads_; h++) {
      const size_t from = h / (heads_ / heads_kv) * width;
      const Vector query =
          turned(norms ? norm(part(q, h), layer + "attn_q_norm.weight") : part(q, h));
      Vector score(at_ + 1);
      for (size_t t = 0; t <= at_; t++) {
        for (size_t i = 0; i < width; i++) {
          score[t] += query[i] * static_cast<double>(keys_[l][t][from + i]);
        }
        score[t] /= std::sqrt(static_cast<double>(width));
      }
      const double top = *std::max_element(score.begin(), score.end());
      double sum = 0;
      for (double &each : score) sum += each = std::exp(each - top);
      for (size_t t = 0; t <= at_; t++) {
        for (size_t i = 0; i < width; i++) {
          out[h * width + i] += score[t] / sum * static_cast<double>(values_[l][t][from + i]);
        }
      }
    }
    if (const Tensor *gate = file_.find(layer + "attn_gate.weight")) {
      const Vector g = times(*gate, x);
      for (size_t i = 0; i < out.size(); i++) out[i] *= sigmoid(g[i]);
    }
    return times(file_.tensor(layer + "attn_output.weight"), out);
  }

  Vector convolution(size_t l, const std::string &layer, const Vector &x) {
    const Vector bcx = times(file_.tensor(layer + "shortconv.in_proj.weight"), x);
    const size_t n = x.size();
    std::vector<Vector> &state = state_[l];
    if (state.empty()) state.assign(2, Vector(n));
    Vector now(n), out(n);
    for (size_t i = 0; i < n; i++) {
      const Vector taps = row(file_.tensor(layer + "shortconv.conv.weight"), i);
      now[i] = bcx[i] * bcx[2 * n + i];
      out[i] = bcx[n + i] * (state[0][i] * taps[0] + state[1][i] * taps[1] + now[i] * taps[2]);
    }
    state = {state[1], now};
    return times(file_.tensor(layer + "shortconv.out_proj.weight"), out);
  }

  Vector expert(const std::string &layer, const std::string &end, size_t which,
                const Vector &x) const {
    Vector gate = times(file_.tensor(layer + "ffn_gate" + end), x, which);
    const Vector up = times(file_.tensor(layer + "ffn_up" + end), x, which);
    for (size_t i = 0; i < gate.size(); i++) gate[i] *= sigmoid(gate[i]) * up[i];
    return times(file_.tensor(layer + "ffn_down" + end), gate, which);
  }

  Vector feed_forward(size_t l, const std::string &layer, const Vector &x) {
    if (l < dense_) return expert(layer, ".weight", 0, x);
    Vector p = times(file_.tensor(layer + "ffn_gate_inp.weight"), x);
    const Vector bias = row(file_.tensor(layer + "exp_probs_b.bias"), 0);
    for (double &each : p) each = sigmoid(each);
    std::vector<size_t> order(p.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return p[a] + bias[a] > p[b] + bias[b]; });
    closest = std::min(closest, p[order[used_ - 1]] + bias[order[used_ - 1]] -
                                    p[order[used_]] - bias[order[used_]]);
    {
      std::vector<size_t> theirs = chosen_[l], all = theirs;
      std::sort(all.begin(), all.end());
      if (all.size() != used_ || std::unique(all.begin(), all.end()) != all.end() ||
          all.back() >= p.size()) {
        throw std::runtime_error("the chosen experts make no sense");
      }
      double least = 1e9, best = -1e9;  // of those chosen, and of the others
      for (size_t e = 0; e < p.size(); e++) {
        const bool in = std::binary_search(all.begin(), all.end(), e);
        (in ? least : best) = in ? std::min(least, p[e] + bias[e]) : std::max(best, p[e] + bias[e]);
      }
      worst = std::max(worst, best - least);
      order = theirs;
    }
    order.resize(used_);
    double sum = 0;
    for (const size_t e : order) sum += p[e];
    Vector out(x.size());
    for (const size_t e : order) {
      Vector part = expert(layer, "_exps.weight", e, x);
      for (double &each : part) each *= p[e] / sum * scale_;
      add(out, part);
    }
    if (file_.find(layer + "ffn_gate_shexp.weight")) add(out, expert(layer, "_shexp.weight", 0, x));
    return out;
  }

  Gguf file_;
  std::string kind_;
  const uint8_t *data_ = nullptr;
  uint64_t size_ = 0;
  size_t layers_ = 0, heads_ = 0, used_ = 0, dense_ = 0, at_ = 0;
  double eps_ = 0, base_ = 0, scale_ = 1;
  std::vector<std::vector<std::vector<__fp16>>> keys_, values_;  // layer, token, numbers
  std::vector<std::vector<Vector>> state_;
  std::vector<std::vector<size_t>> chosen_;
};

}  // namespace

int main(int argc, char **argv) try {
  if (argc != 8) throw std::runtime_error("usage: reference MODEL TEXT SCORES EXPERTS OUT ERROR CHOICE");
  Reference reference(argv[1]);
  std::ifstream in(argv[2]), theirs(argv[3], std::ios::binary), experts(argv[4]);
  std::ofstream out(argv[5], std::ios::binary);
  const double most_error = std::stod(argv[6]), most_choice = std::stod(argv[7]);
  std::vector<double> errors;
  bool good = true;
  for (std::istream_iterator<size_t> token(in), end; token != end && good; ++token) {
    std::vector<std::vector<size_t>> chosen(reference.layers());
    for (auto &layer : chosen) {
      std::string line;
      if (!std::getline(experts, line)) throw std::runtime_error("too few lines with experts");
      std::istringstream ids(line);
      layer.assign(std::istream_iterator<size_t>(ids), std::istream_iterator<size_t>());
    }
    const Vector scores = reference.read(*token, chosen);
    const std::vector<float> small(scores.begin(), scores.end());
    std::vector<float> other(small.size());
    const auto bytes = static_cast<std::streamsize>(small.size() * sizeof(float));
    out.write(reinterpret_cast<const char *>(small.data()), bytes);
    if (!theirs.read(reinterpret_cast<char *>(other.data()), bytes)) {
      throw std::runtime_error("too few scores");
    }
    double apart = 0, size = 0;
    for (size_t i = 0; i < small.size(); i++) {
      const double a = static_cast<double>(small[i]), b = static_cast<double>(other[i]);
      apart += (a - b) * (a - b), size += a * a;
    }
    errors.push_back(apart / size);
    good = errors.back() <= most_error && reference.worst <= most_choice;  // false for a NaN, too
  }
  if (!out.flush()) throw std::runtime_error("cannot write the scores");
  std::printf("{\"good\": %s, \"worst\": %.3g, \"closest\": %.3g, \"errors\": [", good ? "true" : "false",
              reference.worst, reference.closest);
  for (size_t i = 0; i < errors.size(); i++) {
    std::printf(std::isfinite(errors[i]) ? "%s%.3g" : "%s1e99", i ? ", " : "", errors[i]);
  }
  std::printf("]}\n");
  return 0;
} catch (const std::exception &error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
