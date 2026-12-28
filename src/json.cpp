#include "json.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace rowhide {
namespace {

constexpr int kDeepest = 64;
constexpr int kMostValues = 100'000;  // each needs about 200 bytes, and maybe only 2 in the text

// The bytes of the character at the start of the text; 0: it is not valid, -1: its end is missing.
int length_of_character(std::string_view text) {
  const auto byte = [&](size_t i) { return static_cast<unsigned char>(text[i]); };
  const int first = byte(0);
  if (first < 0x80) return 1;
  const int size = first >= 0xC2 && first < 0xE0 ? 2 : first >= 0xE0 && first < 0xF0 ? 3
                   : first >= 0xF0 && first < 0xF5 ? 4 : 0;
  if (size == 0) return 0;
  for (size_t i = 1; i < static_cast<size_t>(size); i++) {
    if (i == text.size()) return -1;
    if (byte(i) >> 6 != 2) return 0;
    // no longer forms than needed, no surrogates, nothing above U+10FFFF
    if (i == 1 && ((first == 0xE0 && byte(1) < 0xA0) || (first == 0xED && byte(1) > 0x9F) ||
                   (first == 0xF0 && byte(1) < 0x90) || (first == 0xF4 && byte(1) > 0x8F))) {
      return 0;
    }
  }
  return size;
}

void put_character(uint32_t code, std::string &to) {
  const auto put = [&](uint32_t byte) { to.push_back(static_cast<char>(byte)); };
  if (code < 0x80) {
    put(code);
  } else if (code < 0x800) {
    put(0xC0 | code >> 6), put(0x80 | (code & 63));
  } else if (code < 0x10000) {
    put(0xE0 | code >> 12), put(0x80 | (code >> 6 & 63)), put(0x80 | (code & 63));
  } else {
    put(0xF0 | code >> 18), put(0x80 | (code >> 12 & 63)), put(0x80 | (code >> 6 & 63));
    put(0x80 | (code & 63));
  }
}

class Parser {
 public:
  explicit Parser(std::string_view text) : rest_(text) {}

  Json all() {
    Json found = value(0);
    skip();
    if (!rest_.empty()) fail();
    return found;
  }

 private:
  [[noreturn]] static void fail() { throw std::runtime_error("this is not valid JSON"); }

  void skip() { rest_.remove_prefix(std::min(rest_.find_first_not_of(" \t\r\n"), rest_.size())); }

  bool take(std::string_view word) {
    if (rest_.substr(0, word.size()) != word) return false;
    rest_.remove_prefix(word.size());
    return true;
  }

  Json value(int depth) {
    if (depth > kDeepest) fail();
    if (++values_ > kMostValues) throw std::runtime_error("this JSON has too many values");
    skip();
    Json to;
    if (take("null")) return to;
    if (take("{")) {
      to.kind = Json::Kind::kObject;
      skip();
      if (take("}")) return to;
      do {
        skip();
        const std::string name = text();
        skip();
        if (!take(":")) fail();
        to.object[name] = value(depth + 1);
        skip();
      } while (take(","));
      if (!take("}")) fail();
    } else if (take("[")) {
      to.kind = Json::Kind::kList;
      skip();
      if (take("]")) return to;
      do {
        to.list.push_back(value(depth + 1));
        skip();
      } while (take(","));
      if (!take("]")) fail();
    } else if (!rest_.empty() && rest_[0] == '"') {
      to.kind = Json::Kind::kText;
      to.text = text();
    } else if (take("true")) {
      to.kind = Json::Kind::kBool, to.truth = true;
    } else if (take("false")) {
      to.kind = Json::Kind::kBool;
    } else {
      to.kind = Json::Kind::kNumber;
      to.number = number();
    }
    return to;
  }

  double number() {
    // from_chars() also takes "01", ".5", "1.", "inf" and "nan", which are not JSON
    const auto digits = [&](size_t at) {
      const size_t end = std::min(rest_.find_first_not_of("0123456789", at), rest_.size());
      if (end == at) fail();
      return end;
    };
    const auto next = [&](size_t at) { return at < rest_.size() ? rest_[at] : '\0'; };
    const size_t start = next(0) == '-' ? 1 : 0;
    size_t end = digits(start);
    if (next(start) == '0' && end > start + 1) fail();
    if (next(end) == '.') end = digits(end + 1);
    if (next(end) == 'e' || next(end) == 'E') {
      const bool sign = next(end + 1) == '+' || next(end + 1) == '-';
      end = digits(end + (sign ? 2 : 1));
    }
    const std::string part(rest_.substr(0, end));
    rest_.remove_prefix(end);
    return std::strtod(part.c_str(), nullptr);
  }

  uint32_t four_digits() {
    uint32_t code = 0;
    const std::string_view part = rest_.substr(0, 4);
    const auto [stop, error] = std::from_chars(part.data(), part.data() + part.size(), code, 16);
    if (part.size() < 4 || stop != part.data() + 4 || error != std::errc()) fail();
    rest_.remove_prefix(4);
    return code;
  }

  std::string text() {
    if (!take("\"")) fail();
    std::string to;
    while (!take("\"")) {
      if (rest_.empty() || static_cast<unsigned char>(rest_[0]) < 0x20) fail();
      if (!take("\\")) {
        const int size = length_of_character(rest_);
        if (size < 1) fail();
        to += rest_.substr(0, static_cast<size_t>(size));
        rest_.remove_prefix(static_cast<size_t>(size));
        continue;
      }
      if (take("u")) {
        uint32_t code = four_digits();
        if (code >= 0xD800 && code < 0xDC00) {  // a character in two parts
          const uint32_t second = take("\\u") ? four_digits() : 0;
          if (second < 0xDC00 || second > 0xDFFF) fail();
          code = 0x10000 + ((code - 0xD800) << 10) + (second - 0xDC00);
        } else if (code >= 0xDC00 && code < 0xE000) {
          fail();
        }
        put_character(code, to);
        continue;
      }
      constexpr std::string_view kNames = "\"\\/bfnrt", kMeant = "\"\\/\b\f\n\r\t";
      const size_t which = rest_.empty() ? std::string_view::npos : kNames.find(rest_[0]);
      if (which == std::string_view::npos) fail();
      to.push_back(kMeant[which]);
      rest_.remove_prefix(1);
    }
    return to;
  }

  std::string_view rest_;
  int values_ = 0;
};

}  // namespace

Json Json::parse(std::string_view text) { return Parser(text).all(); }

const Json *Json::find(const std::string &name) const {
  const auto found = object.find(name);
  return found == object.end() ? nullptr : &found->second;
}

std::string quoted(std::string_view text) {
  std::string to = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      to.push_back('\\'), to.push_back(c);
    } else if (c == '\n') {
      to += "\\n";
    } else if (static_cast<unsigned char>(c) < 0x20) {
      constexpr char kDigits[] = "0123456789abcdef";
      to += "\\u00";
      to.push_back(kDigits[c >> 4]), to.push_back(kDigits[c & 15]);
    } else {
      to.push_back(c);
    }
  }
  return to + "\"";
}

size_t whole_characters(std::string_view text) {
  size_t at = 0;
  while (at < text.size()) {
    const int size = length_of_character(text.substr(at));
    if (size < 0) break;
    at += static_cast<size_t>(std::max(size, 1));
  }
  return at;
}

std::string replace_broken(std::string_view text) {
  std::string to;
  while (!text.empty()) {
    const int size = length_of_character(text);
    to += size > 0 ? text.substr(0, static_cast<size_t>(size)) : "\xEF\xBF\xBD";
    text.remove_prefix(static_cast<size_t>(std::max(size, 1)));
  }
  return to;
}

}  // namespace rowhide
