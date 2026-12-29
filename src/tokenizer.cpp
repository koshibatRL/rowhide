// Follows src/llama-vocab.cpp and src/unicode.cpp of llama.cpp b13728 step by step, because the
// tokens have to be the same. MIT License, Copyright (c) 2023-2026 The ggml authors.
#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "unicode.h"

namespace rowhide {
namespace {

constexpr uint32_t kNone = UINT32_MAX;
constexpr size_t kLongestText = 1 << 30;  // positions have 32 bits, and a bad byte becomes three
constexpr std::string_view kReplacement = "\xef\xbf\xbd";  // U+FFFD

// Tokens that end an answer in any model that has them.
constexpr std::string_view kEnds[] = {
  "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>",
  "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]",
  "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>",
  "<｜end▁of▁sentence｜>", "[e~[", "<|ifm|im_end|>",
  "<|fim_pad|>", "<|fim_repo|>", "<|repo_name|>", "<|file_sep|>",  // in code
};

struct Char {
  uint32_t code;
  size_t bytes;  // 0 if these bytes are not a character
};

// The first character of a text. Surrogates count as characters, as in llama.cpp.
Char first_char(std::string_view text) {
  constexpr uint32_t kLeast[] = {0, 0, 0x80, 0x800, 0x10000};
  const auto head = static_cast<uint8_t>(text[0]);
  if (head < 0x80) return {head, 1};
  const size_t bytes = head < 0xc0 || head >= 0xf8 ? 0 : head < 0xe0 ? 2 : head < 0xf0 ? 3 : 4;
  if (bytes == 0 || bytes > text.size()) return {0, 0};
  uint32_t code = head & (0x7fu >> bytes);
  for (size_t i = 1; i < bytes; i++) {
    const auto next = static_cast<uint8_t>(text[i]);
    if ((next & 0xc0) != 0x80) return {0, 0};
    code = code << 6 | (next & 0x3f);
  }
  if (code < kLeast[bytes] || code > 0x10ffff) return {0, 0};
  return {code, bytes};
}

// In the file each byte of a normal token is a visible character: itself, or one from U+0100 on.
std::unordered_map<uint32_t, char> byte_alphabet() {
  std::unordered_map<uint32_t, char> bytes;
  uint32_t next = 0x100;
  for (uint32_t byte = 0; byte < 0x100; byte++) {
    const bool visible = (byte > 0x20 && byte < 0x7f) || (byte > 0xa0 && byte != 0xad);
    bytes[visible ? byte : next++] = static_cast<char>(byte);
  }
  return bytes;
}

// The bytes that a text of the alphabet stands for. False if it has a character of another kind.
bool spell(std::string_view text, const std::unordered_map<uint32_t, char> &alphabet,
           std::string &bytes) {
  bytes.clear();
  while (!text.empty()) {
    const Char first = first_char(text);
    const auto found = alphabet.find(first.code);
    if (first.bytes == 0 || found == alphabet.end()) return false;
    bytes += found->second;
    text.remove_prefix(first.bytes);
  }
  return true;
}

// A text as characters. Bytes that are not UTF-8 have become U+FFFD.
struct Chars {
  explicit Chars(std::string_view text) {
    bytes.reserve(text.size());
    starts.reserve(text.size() + 1);
    kinds.reserve(text.size());
    while (!text.empty()) {
      const Char first = first_char(text);
      starts.push_back(static_cast<uint32_t>(bytes.size()));
      kinds.push_back(first.bytes == 0 ? CharKind::kOther : char_kind(first.code));
      bytes += first.bytes == 0 ? kReplacement : text.substr(0, first.bytes);
      text.remove_prefix(std::max<size_t>(first.bytes, 1));
    }
    starts.push_back(static_cast<uint32_t>(bytes.size()));
  }
  size_t size() const { return kinds.size(); }
  bool is(size_t at, CharKind kind) const { return at < size() && kinds[at] == kind; }
  std::string_view word(size_t from, size_t to) const {
    return std::string_view(bytes).substr(starts[from], starts[to] - starts[from]);
  }

  std::string bytes;
  std::vector<uint32_t> starts;  // where each character starts, and the end
  std::vector<CharKind> kinds;
};

// How models differ in splitting a text. Some cut the numbers out before the rest, so that spaces
// before a number are at an end and stay together.
struct Split {
  size_t digits = 3;  // in a word, at most
  bool numbers_first = false;
};

// The end of the word that starts at a character. All of the models that we know split a text by
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*
//   |\s*[\r\n]+|\s+(?!\S)|\s+
// apart from the Split.
size_t word_end(const Chars &text, size_t at, Split split) {
  const auto lower = [&](size_t i) {
    const std::string_view letter = i < text.size() ? text.word(i, i + 1) : "";
    if (letter == "\xc5\xbf") return 's';  // U+017F, the only other one that folds to these
    return letter.size() == 1 ? static_cast<char>(letter[0] | 0x20) : '\0';
  };
  if (text.word(at, at + 1) == "'") {
    const char one = lower(at + 1), two = lower(at + 2);
    if (one == 's' || one == 't' || one == 'm' || one == 'd') return at + 2;
    if (((one == 'r' || one == 'v') && two == 'e') || (one == 'l' && two == 'l')) return at + 3;
  }
  const CharKind kind = text.kinds[at];
  if (kind == CharKind::kLetter || (kind != CharKind::kNumber && kind != CharKind::kBreak &&
                                    text.is(at + 1, CharKind::kLetter))) {
    for (at++; text.is(at, CharKind::kLetter);) at++;
    return at;
  }
  if (kind == CharKind::kNumber) {
    const size_t most = at + split.digits;
    while (at < most && text.is(at, CharKind::kNumber)) at++;
    return at;
  }
  size_t end = at + (text.word(at, at + 1) == " " ? 1 : 0);
  if (text.is(end, CharKind::kOther)) {
    while (text.is(end, CharKind::kOther)) end++;
    while (text.is(end, CharKind::kBreak)) end++;
    return end;
  }
  size_t after_break = 0;
  for (end = at; text.is(end, CharKind::kSpace) || text.is(end, CharKind::kBreak); end++) {
    if (text.kinds[end] == CharKind::kBreak) after_break = end + 1;
  }
  if (after_break > 0) return after_break;
  const bool last = end == text.size() || (split.numbers_first && text.is(end, CharKind::kNumber));
  return last || end == at + 1 ? end : end - 1;  // the last space belongs to the next word
}

uint64_t pair_of(int left, int right) {
  return static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32 | static_cast<uint32_t>(right);
}

}  // namespace

struct Tokenizer::Tables {
  struct Merge {
    uint32_t rank;  // the lowest goes first
    int token;
  };
  struct Special {
    size_t at;
    int token;
  };
  class Merger;

  std::vector<Special> specials(std::string_view text, bool controls) const;
  std::string earlier(std::string_view answer, bool after, bool at_end) const;

  std::vector<std::string> pieces;             // the bytes of each token
  std::unordered_map<std::string, int> words;  // tokens by their bytes
  size_t longest = 0;                          // bytes of a token in words
  std::array<int, 256> bytes;                  // the token of a single byte, or -1
  std::unordered_map<uint64_t, Merge> merges;  // by the two tokens

  // A tree of the tokens that a text may contain as such: the next node by node * 256 + byte.
  std::unordered_map<uint32_t, uint32_t> steps;
  std::vector<int> special_at{-1};  // the token that is complete at a node, or -1
  std::vector<bool> control;        // tokens that count only if the caller wants special ones

  std::vector<bool> ends;
  Split split;
  // What the template in the file does with the thoughts in earlier answers: it leaves them out and
  // trims the rest, it keeps them, or it leaves them out in another way. An answer after the last
  // question keeps them in any case.
  enum class Thoughts { kTrim, kKeep, kCut } thoughts = Thoughts::kTrim;
  bool guess = false;  // the template is none of these
  bool add_first = false, add_last = false;
  int first = -1, last = -1;
};

// Joins the bytes of a word to tokens. Keeps its memory from word to word.
class Tokenizer::Tables::Merger {
 public:
  Merger(const Tables &tables, std::vector<int> &tokens) : tables_(tables), tokens_(tokens) {}

  void add(std::string_view text) {
    const Chars chars(text);
    for (size_t at = 0; at < chars.size();) {
      const size_t end = word_end(chars, at, tables_.split);
      add_word(chars.word(at, end));
      at = end;
    }
  }

 private:
  struct Part {
    int token;
    uint32_t before, after;
    uint32_t rank;  // of the merge with the part after it, or kNone
    int merged;
  };

  void add_word(std::string_view word) {
    if (word.size() <= tables_.longest) {
      // also finds words that no merge leads to, among them a few control tokens
      if (const auto whole = tables_.words.find(std::string(word)); whole != tables_.words.end()) {
        tokens_.push_back(whole->second);
        return;
      }
    }
    const auto count = static_cast<uint32_t>(word.size());
    parts_.resize(count);
    for (uint32_t i = 0; i < count; i++) {
      const int token = tables_.bytes[static_cast<uint8_t>(word[i])];
      parts_[i] = {token, i == 0 ? kNone : i - 1, i + 1 == count ? kNone : i + 1, kNone, -1};
    }
    for (uint32_t i = 0; i < count; i++) rate(i);
    while (!queue_.empty()) {
      const uint64_t next = queue_.top();
      queue_.pop();
      const auto at = static_cast<uint32_t>(next);
      Part &left = parts_[at];
      if (left.rank != next >> 32) continue;  // one of the two has changed since
      Part &right = parts_[left.after];
      left.token = left.merged;
      left.after = right.after;
      right.rank = kNone;
      if (left.after != kNone) parts_[left.after].before = at;
      if (left.before != kNone) rate(left.before);
      rate(at);
    }
    for (uint32_t i = 0; i != kNone; i = parts_[i].after) {
      if (parts_[i].token >= 0) tokens_.push_back(parts_[i].token);
    }
  }

  // Finds out whether a part merges with the one after it, and lines the two up.
  void rate(uint32_t at) {
    Part &left = parts_[at];
    left.rank = kNone;
    if (left.after == kNone) return;
    const auto found = tables_.merges.find(pair_of(left.token, parts_[left.after].token));
    if (found == tables_.merges.end()) return;
    left.rank = found->second.rank;
    left.merged = found->second.token;
    queue_.push(static_cast<uint64_t>(left.rank) << 32 | at);
  }

  const Tables &tables_;
  std::vector<int> &tokens_;
  std::vector<Part> parts_;
  // the lowest rank first, and of the same rank the leftmost
  std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<>> queue_;
};

// The special tokens in a text from left to right. Where some overlap, the longest wins, and of
// the same token the leftmost.
std::vector<Tokenizer::Tables::Special> Tokenizer::Tables::specials(std::string_view text,
                                                                    bool controls) const {
  std::vector<Special> found;
  for (size_t at = 0; at < text.size(); at++) {
    uint32_t node = 0;
    for (size_t i = at; i < text.size(); i++) {
      const auto step = steps.find(node << 8 | static_cast<uint8_t>(text[i]));
      if (step == steps.end()) break;
      node = step->second;
      const int token = special_at[node];
      if (token >= 0 && (controls || !control[static_cast<size_t>(token)])) {
        found.push_back({at, token});
      }
    }
  }
  if (found.empty()) return found;
  const auto length = [&](const Special &one) {
    return pieces[static_cast<size_t>(one.token)].size();
  };
  std::sort(found.begin(), found.end(), [&](const Special &a, const Special &b) {
    if (length(a) != length(b)) return length(a) > length(b);
    return a.token != b.token ? a.token < b.token : a.at < b.at;
  });
  std::vector<bool> taken(text.size());
  std::vector<Special> kept;
  for (const Special &one : found) {
    // those before were not shorter, so one that overlaps covers the first or the last byte
    const size_t end = one.at + length(one);
    if (taken[one.at] || taken[end - 1]) continue;
    for (size_t i = one.at; i < end; i++) taken[i] = true;
    kept.push_back(one);
  }
  std::sort(kept.begin(), kept.end(),
            [](const Special &a, const Special &b) { return a.at < b.at; });
  return kept;
}

Tokenizer::Tokenizer(const Gguf &file) {
  const std::string prefix = "tokenizer.ggml.";
  const auto fail = [&](const std::string &what) {
    throw std::runtime_error(file.path() + ": " + what);
  };
  const std::string model(file.text(prefix + "model")), kind(file.text(prefix + "pre"));
  if (model != "gpt2") fail("unknown tokenizer.ggml.model " + model);
  auto tables = std::make_unique<Tables>();
  bool starts = false;  // unless the file says something else, a text begins with a special token
  if (kind == "lfm2" || kind == "llama-bpe") {
    starts = true;
  } else if (kind == "minicpm5") {
    tables->split.numbers_first = true;
  } else if (kind == "qwen2") {
    tables->split.digits = 1;
  } else {
    fail("unknown tokenizer.ggml.pre " + kind);
  }
  const auto texts = file.texts(prefix + "tokens");
  const auto kinds = file.integers(prefix + "token_type");
  if (texts.empty() || texts.size() > INT32_MAX || kinds.size() != texts.size()) {
    fail("the lists of the tokens do not fit together");
  }
  const auto id = [&](const std::string &name) {
    const int64_t token = file.integer(prefix + name);
    if (token < 0 || static_cast<size_t>(token) >= texts.size()) fail("bad " + prefix + name);
    return static_cast<int>(token);
  };
  const auto flag = [&](const std::string &name, bool otherwise) {
    return file.has(prefix + name) ? file.integer(prefix + name) != 0 : otherwise;
  };
  const std::string form = "tokenizer.chat_template";
  const auto says = [&](const char *part) { return file.text(form).find(part) != std::string_view::npos; };
  if (kind == "minicpm5") {
    tables->thoughts = Tables::Thoughts::kKeep;
  } else if (file.has(form) && says("ns.last_query_index")) {
    tables->thoughts = Tables::Thoughts::kCut;
  } else {
    tables->guess = file.has(form) && !says("ns.last_user_index");
  }
  tables->add_first = flag("add_bos_token", starts);
  tables->add_last = flag("add_eos_token", false);
  tables->first = id("bos_token_id");
  tables->last = id("eos_token_id");

  const auto alphabet = byte_alphabet();
  std::string bytes;
  tables->ends.resize(texts.size());
  tables->control.resize(texts.size());
  for (const char *name : {"eos", "eot", "eom", "fim_pad", "fim_rep", "fim_sep"}) {
    const std::string key = std::string(name) + "_token_id";
    if (file.has(prefix + key)) tables->ends[static_cast<size_t>(id(key))] = true;
  }
  for (size_t i = 0; i < texts.size(); i++) {
    enum { kNormal = 1, kUnknown, kControl, kUser, kUnused };
    const int token = static_cast<int>(i);
    const std::string_view text = texts[i];
    if (text.empty()) fail("token " + std::to_string(i) + " is empty");
    if (kinds[i] < kNormal || kinds[i] > kUnused) {
      fail("token " + std::to_string(i) + " has the unknown type " + std::to_string(kinds[i]));
    }
    const bool ends = std::find(std::begin(kEnds), std::end(kEnds), text) != std::end(kEnds);
    if (ends) tables->ends[i] = true;
    tables->control[i] = ends || kinds[i] == kUnknown || kinds[i] == kControl;
    const bool special = tables->control[i] || kinds[i] == kUser;

    const bool spelled = spell(text, alphabet, bytes);
    if (spelled) {
      if (!tables->words.emplace(bytes, token).second) {
        fail("token " + std::to_string(i) + " is there twice");
      }
      tables->longest = std::max(tables->longest, bytes.size());
    } else if (kinds[i] == kNormal && !special) {
      fail("token " + std::to_string(i) + " is not in the alphabet of bytes");
    }
    if (special) {
      uint32_t node = 0;
      for (const char c : text) {
        const auto fresh = static_cast<uint32_t>(tables->special_at.size());
        if (fresh >= 1u << 24) fail("too many special tokens");
        const auto [step, added] =
            tables->steps.emplace(node << 8 | static_cast<uint8_t>(c), fresh);
        if (added) tables->special_at.push_back(-1);
        node = step->second;
      }
      tables->special_at[node] = token;
    }
    // unused tokens have no text
    tables->pieces.push_back(special ? std::string(text) : kinds[i] == kNormal ? bytes : "");
  }

  const auto word = [&](std::string_view text) {
    const auto found = spell(text, alphabet, bytes) ? tables->words.find(bytes)
                                                    : tables->words.end();
    if (found == tables->words.end()) fail("a merge of no token: " + std::string(text));
    return found->second;
  };
  for (int byte = 0; byte < 256; byte++) {
    const auto found = tables->words.find(std::string(1, static_cast<char>(byte)));
    tables->bytes[static_cast<size_t>(byte)] = found == tables->words.end() ? -1 : found->second;
  }
  const auto merges = file.texts(prefix + "merges");
  tables->merges.reserve(merges.size());
  uint32_t rank = 0;
  for (const std::string_view merge : merges) {
    const size_t space = merge.find(' ', 1);
    if (space == std::string_view::npos) fail("a merge of one token");
    const std::string_view left = merge.substr(0, space), right = merge.substr(space + 1);
    const int merged = word(std::string(left) + std::string(right));
    tables->merges.emplace(pair_of(word(left), word(right)), Tables::Merge{rank++, merged});
  }
  tables_ = std::move(tables);
}

Tokenizer::~Tokenizer() = default;

std::vector<int> Tokenizer::encode(std::string_view text, bool start, bool special) const {
  if (text.size() > kLongestText) throw std::runtime_error("the text is too long");
  std::vector<int> tokens;
  if (start && tables_->add_first) tokens.push_back(tables_->first);
  Tables::Merger merger(*tables_, tokens);
  size_t at = 0;
  for (const Tables::Special &one : tables_->specials(text, special)) {
    merger.add(text.substr(at, one.at - at));
    tokens.push_back(one.token);
    at = one.at + tables_->pieces[static_cast<size_t>(one.token)].size();
  }
  merger.add(text.substr(at));
  if (start && tables_->add_last) tokens.push_back(tables_->last);
  return tokens;
}

std::string Tokenizer::decode(int token) const {
  return tables_->pieces.at(static_cast<size_t>(token));
}

std::vector<int> Tokenizer::conversation(std::span<const Message> messages) const {
  for (const char *const mark : {"<|im_start|>", "<|im_end|>"}) {
    if (encode(mark, false, true).size() == 1) continue;
    throw std::runtime_error("the model wants another form of conversation than Rowhide knows");
  }
  std::vector<int> tokens = encode("<|im_start|>", true, true);
  const auto add = [&](std::string_view part, bool special) {
    const std::vector<int> more = encode(part, false, special);
    tokens.insert(tokens.end(), more.begin(), more.end());
  };
  const bool cut = tables_->thoughts == Tables::Thoughts::kCut;
  size_t after = cut ? messages.size() : 0;  // where the messages after the last question begin
  for (size_t i = 0; i < messages.size(); i++) {
    const std::string &text = messages[i].text;
    const bool tool = cut && text.find("<tool_response>") != std::string::npos &&  // said by a tool
                      text.find("</tool_response>") != std::string::npos;
    if (messages[i].role == "user" && !tool) after = i + 1;
  }
  for (size_t i = 0; i < messages.size(); i++) {
    const auto &[role, text] = messages[i];
    // One of the models leaves out a first message of the system that says nothing.
    if (i == 0 && role == "system" && text.empty() && tables_->thoughts == Tables::Thoughts::kTrim) {
      continue;
    }
    const bool answer = role == "assistant";
    add(role + "\n" + (answer ? tables_->earlier(text, i >= after, i + 1 == messages.size()) : text), false);
    add("<|im_end|>\n<|im_start|>", true);
  }
  add("assistant\n", false);
  return tokens;
}

namespace {
// All that counts as a space in Python, which the template of a model trims from both ends
constexpr std::string_view kSpaces[] = {
    "\t", "\n", "\v", "\f", "\r", "\x1c", "\x1d", "\x1e", "\x1f", " ", "\u0085", "\u00a0", "\u1680",
    "\u2000", "\u2001", "\u2002", "\u2003", "\u2004", "\u2005", "\u2006", "\u2007", "\u2008",
    "\u2009", "\u200a", "\u2028", "\u2029", "\u202f", "\u205f", "\u3000"};

std::string_view trimmed(std::string_view text, std::span<const std::string_view> what) {
  for (size_t before = text.size() + 1; before != text.size();) {
    before = text.size();
    for (const std::string_view each : what) {
      if (text.starts_with(each)) text.remove_prefix(each.size());
      if (text.ends_with(each)) text.remove_suffix(each.size());
    }
  }
  return text;
}
}  // namespace

// An answer as a part of the conversation that follows. It may come after the last question, and it
// may be the last message.
std::string Tokenizer::Tables::earlier(std::string_view answer, bool after, bool at_end) const {
  constexpr std::string_view kBegin = "<think>", kEnd = "</think>", kLine[] = {"\n"};
  const size_t end = answer.rfind(kEnd);
  const bool thought = end != std::string_view::npos;
  const std::string_view rest = thought ? answer.substr(end + kEnd.size()) : answer;
  if (thoughts == Thoughts::kTrim) return std::string(thought && !after ? trimmed(rest, kSpaces) : answer);
  std::string_view before = thought ? answer.substr(0, answer.find(kEnd)) : std::string_view();
  if (before.rfind(kBegin) != std::string_view::npos) {
    before.remove_prefix(before.rfind(kBegin) + kBegin.size());
  }
  before = trimmed(before, kLine);
  const std::string said(rest.substr(std::min(rest.find_first_not_of('\n'), rest.size())));
  const bool plain = thoughts == Thoughts::kCut ? !after || (!at_end && before.empty())
                                                : before.empty() && rest.find(kBegin) != std::string_view::npos;
  if (plain) return thought ? said : std::string(answer);
  return "<think>\n" + std::string(before) + "\n</think>\n\n" + said;
}

bool Tokenizer::ends(int token) const { return tables_->ends.at(static_cast<size_t>(token)); }

bool Tokenizer::guesses_form() const { return tables_->guess; }
int Tokenizer::size() const { return static_cast<int>(tables_->pieces.size()); }

}  // namespace rowhide
