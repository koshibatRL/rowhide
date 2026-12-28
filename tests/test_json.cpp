#include "json.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

using rowhide::Json;

namespace {

bool refused(std::string_view text) {
  try {
    Json::parse(text);
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

void test_values() {
  const Json all = Json::parse(
      R"( {"a": [1, -2.5e1, 0, true, false, null], "b": {"c": ""}, "": "x", "a b": [], "o": {}} )");
  assert(all.kind == Json::Kind::kObject && all.object.size() == 5);
  const Json &list = *all.find("a");
  assert(list.list.size() == 6 && list.list[1].number == -25 && list.list[3].truth);
  assert(!list.list[4].truth && list.list[5].kind == Json::Kind::kNull);
  assert(all.find("b")->find("c")->kind == Json::Kind::kText);
  assert(all.find("nothing") == nullptr && list.find("a") == nullptr);
  assert(Json::parse("7").number == 7);
}

void test_text() {
  assert(Json::parse(R"("a\"\\\/\b\f\n\r\tz")").text == "a\"\\/\b\f\n\r\tz");
  assert(Json::parse(R"("\u0041\u00e9\u3042\ud83d\ude00")").text == "Aéあ😀");
  assert(Json::parse("\"あ😀\"").text == "あ😀");
  assert(Json::parse(R"("\u0000")").text == std::string(1, '\0'));
  const std::string odd = std::string("\"\\\n\t\x01") + "あ😀" + std::string(1, '\0');
  assert(Json::parse(rowhide::quoted(odd)).text == odd);
}

void test_refusals() {
  for (const char *text :
       {"", " ", "{", "[1,]", "{\"a\":}", "{\"a\" 1}", "{a: 1}", "{\"a\": 1,}", "1 2", "01", ".5",
        "1.", "+1", "-", "1e", "nan", "inf", "tru", "\"", "\"\\x\"", "\"\\u12\"", "\"\\u12g4\"",
        "\"\\ud83d\"", "\"\\ud83dx\"", "\"\\ud83d\\u0041\"", "\"\\ude00\"", "\"a\nb\"", "\"\xff\"",
        "\"\xc0\xaf\"", "\"\xed\xa0\x80\"", "\"\xe3\x81\"", "'a'", "[1", "\"\\u+123\"", "\"\\u-123\""}) {
    if (refused(text)) continue;
    std::printf("not refused: %s\n", text);
    assert(false);
  }
  assert(refused(std::string(100000, '[')));  // and the stack is large enough
  assert(!refused(std::string(50, '[') + std::string(50, ']')));
  std::string many = "[0";
  for (int i = 0; i < 90'000; i++) many += ",0";
  assert(!refused(many + "]"));
  for (int i = 0; i < 90'000; i++) many += ",0";
  assert(refused(many + "]"));
}

void test_characters() {
  using rowhide::replace_broken;
  using rowhide::whole_characters;
  assert(whole_characters("aあ") == 4 && whole_characters("") == 0);
  assert(whole_characters("a\xe3\x81") == 1 && whole_characters("\xf0\x9f\x98") == 0);
  assert(whole_characters("\xff\xff") == 2);  // these will never become one
  assert(replace_broken("a\xff\xe3\x81") == "a\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
  assert(replace_broken("あ😀") == "あ😀");
}

}  // namespace

int main() {
  test_values();
  test_text();
  test_refusals();
  test_characters();
  std::printf("json: ok\n");
}
