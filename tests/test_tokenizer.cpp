// Compares the tokenizer with tokens that llama.cpp b13728 gave for the same texts.
// Usage: test_tokenizer [LFM2.5-8B-A1B MiniCPM5-15B-A2.5B], both as GGUF files.
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "temporary.h"
#include "tokenizer.h"
#include "unicode.h"

using namespace std::string_view_literals;

namespace {

struct Example {
  std::string_view text;
  bool start, special;
  std::vector<int> lfm, minicpm;  // the tokens of the two models
};

const Example kExamples[] = {
  {""sv, true, true,
   {124894},
   {0}},
  {" "sv, false, false,
   {229},
   {242}},
  {"Hello, world!"sv, true, false,
   {124894, 35808, 20, 1530, 9},
   {0, 36417, 33, 1782, 22}},
  {"  two,\t\ttabs \r\n\r\n   and lines \n\n"sv, false, false,
   {229, 1046, 20, 206, 14652, 7453, 95598, 266, 309, 5190, 64019},
   {242, 947, 33, 219, 87481, 6951, 242, 223, 220, 223, 220, 282, 316, 4240, 1974, 220}},
  {"                 x"sv, false, false,
   {63893, 2552},
   {960, 769}},
  {"in 2026  12345 or   7"sv, false, false,
   {268, 229, 1217, 30, 229, 229, 9792, 2136, 432, 266, 229, 31},
   {281, 242, 1734, 43, 282, 5645, 1266, 448, 394, 44}},
  {"I'll say it's HERE'S what we'Ve done, isn'T it?"sv, false, false,
   {49, 5515, 2491, 435, 589, 55528, 23905, 1119, 522, 15, 28058, 3506, 20, 6903, 32139, 435, 39},
   {62, 2305, 1831, 411, 468, 51734, 8012, 976, 428, 128868, 3058, 33, 7008, 10528, 411, 52}},
  {"メモリの帯域幅がボトルネックになる。"sv, true, true,
   {124894, 4082, 8083, 1915, 583, 27950, 11050, 18057, 887, 10325, 36798, 7299, 4709, 14044, 646},
   {0, 11613, 23140, 6696, 1411, 74249, 5658, 12115, 2395, 27231, 5196, 6551, 22712, 15413,
    32436, 396}},
  {"吾輩は猫である。　名前はまだ無い。"sv, false, false,
   {1102, 131, 71921, 924, 40745, 12530, 646, 10794, 47329, 924, 25541, 52086, 646},
   {28947, 23212, 124, 2506, 17947, 34777, 396, 47157, 86045, 2506, 51313, 105969, 396}},
  {"for (int i = 0; i < n; i++) {\n    sum += a[i] * b[i];\n}\n"sv, false, false,
   {2231, 342, 661, 723, 550, 229, 24, 35, 723, 927, 316, 35, 723, 21099, 827, 360, 9632, 12388,
    267, 10146, 69, 767, 293, 10146, 5225, 604},
   {1466, 343, 670, 734, 483, 242, 37, 48, 734, 527, 331, 48, 734, 9160, 2104, 394, 2601, 15735,
    280, 6337, 82, 1101, 302, 6337, 14712, 1534}},
  {"def f(x):\n\treturn x ** 2  # square\n"sv, false, false,
   {3162, 291, 6279, 4673, 4624, 2552, 7575, 229, 26, 229, 2178, 8553, 207},
   {3375, 301, 4184, 5826, 16583, 769, 6664, 242, 39, 242, 2410, 6637, 220}},
  {"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"sv, true, true,
   {124894, 124899, 5922, 207, 41619, 124900, 207, 124899, 63514, 207, 124901, 207},
   {0, 130072, 8448, 220, 19301, 130073, 220, 130072, 130071, 220, 8, 220}},
  {"<|im_start|>user\nHi<|im_end|>\n"sv, true, false,
   {124894, 36, 100, 333, 35670, 117671, 5922, 207, 41619, 36, 100, 333, 36008, 100, 703},
   {0, 49, 113, 341, 32549, 113, 51, 8448, 220, 19301, 49, 113, 341, 24843, 113, 546}},
  {"<think>a</think> b"sv, false, false,
   {124901, 73, 124902, 293},
   {8, 86, 9, 302}},
  {"/think </s>"sv, false, false,
   {23, 36442, 2442, 91, 38},
   {130080, 2039, 104, 51}},
  {"<|im_end|><|im_end <|im_end|>"sv, false, true,
   {124900, 36, 100, 333, 36008, 229, 124900},
   {130073, 49, 113, 341, 24843, 242, 130073}},
  {"café naïve 😀 👩‍💻"sv, false, false,
   {75, 1804, 359, 1615, 6337, 623, 53841, 231, 23304, 248, 111, 89615, 72885, 128},
   {88, 51755, 125640, 78566, 244, 83199, 124, 378, 257, 76988, 141}},
  {"\xff\xfe ok \xc0\xaf \xe3\x81"sv, false, false,
   {54464, 6067, 41795, 8748, 41795, 8748},
   {36180, 24038, 242, 36180, 242, 36180}},
  {"a\0b"sv, false, false,
   {73, 197, 74},
   {86, 210, 87}},
  {"１２３٤٥ Ⅷ½"sv, false, false,
   {18898, 23676, 33488, 101978, 101968, 229, 46236, 109, 14583},
   {76511, 96553, 325, 263, 171, 119, 171, 120, 242, 28197, 122, 19320}},
  {"https://example.com/a?b=c&d=1%20"sv, false, false,
   {6351, 1928, 11230, 1949, 32298, 39, 74, 93356, 67275, 37, 25, 13, 397},
   {5490, 2280, 25237, 2563, 13179, 115807, 10584, 27, 89, 50, 38, 26, 491}},
  {"안녕하세요, 오늘 날씨가 좋네요 123"sv, false, false,
   {13111, 109500, 20, 69745, 45539, 43467, 2950, 23151, 69307, 229, 9792},
   {14925, 100149, 67885, 33, 75514, 49109, 47296, 3886, 24703, 64135, 242, 5645}},
  {"Привет, мир! Ёлка и щука"sv, false, false,
   {6744, 12827, 20, 48681, 9, 306, 232, 409, 1253, 755, 6566, 46571},
   {8418, 41092, 1740, 33, 78687, 22, 403, 245, 717, 3616, 1443, 64211, 102968}},
  {"مرحبا بالعالم ١٢٣"sv, false, false,
   {17880, 2262, 68059, 103296, 19557, 229, 71062, 71727, 101606},
   {36367, 37101, 118797, 79922, 20541, 87435, 47801, 84439, 47801, 36367, 242, 171, 116, 171, 117,
    171, 118}},
  {"नमस्ते दुनिया १२३"sv, false, false,
   {79861, 72929, 73086, 49507, 72979, 73522, 73016, 29669, 229, 84312, 84378, 85888},
   {24143, 30954, 28420, 53188, 19662, 66369, 34091, 24143, 18358, 42607, 9325, 242, 43980, 62522,
    87858}},
  {"שלום עולם"sv, false, false,
   {87294, 83860, 83220, 87003},
   {89512, 78399, 67672, 273, 32972, 117, 67672, 272, 169, 273}},
  {"สวัสดีชาวโลก ๑๒"sv, false, false,
   {72913, 72902, 111165, 75417, 73300, 74237, 229, 48687, 248, 48687, 249},
   {85099, 76245, 46581, 10556, 29464, 242, 398, 261, 123736}},
  {"Γειά σου Κόσμε ΑΩ"sv, false, false,
   {94439, 83155, 46373, 55568, 83019, 84371, 48621, 26942, 83683, 84096, 115510},
   {104950, 51886, 42571, 32002, 38859, 5001, 270, 33752, 19153, 119185, 5001, 261, 57740}},
  {"你好，世界！三十二"sv, false, false,
   {11253, 5899, 697, 10869, 8167, 6721, 110516},
   {75828, 68572, 1398, 1867, 17478}},
  {"ｶﾀｶﾅ々〆ヶ ゛"sv, false, false,
   {11991, 123, 56673, 231, 11991, 123, 56673, 236, 9873, 434, 237, 36216, 229, 350, 258},
   {16690, 136, 193, 144, 244, 16690, 136, 193, 144, 249, 25320, 362, 250, 79893, 242, 572, 271}},
  {"∑x² ≤ ∞ ⅔ №5"sv, false, false,
   {16754, 248, 96, 8387, 47229, 93455, 229, 46236, 251, 14219, 29},
   {104910, 109, 14034, 37045, 73489, 242, 28197, 264, 62706, 42}},
  {"𝒜𝔅 𠮷野家"sv, false, false,
   {49270, 249, 259, 49270, 251, 236, 229, 181, 263, 115, 124, 12507, 3557},
   {23289, 262, 272, 23289, 264, 249, 242, 194, 276, 128, 137, 8941, 1319}},
};

// What the templates in both files make of conversations (rendered with Jinja 2)
struct Conversation {
  std::vector<rowhide::Message> messages;
  std::string lfm, minicpm;
};

const Conversation kConversations[] = {
  {{{"user", "Why is the sky blue?"}},
   "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"system", "Be brief."}, {"user", "  二つの空白 \n"}},
   "<|im_start|>system\nBe brief.<|im_end|>\n"
   "<|im_start|>user\n  二つの空白 \n<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>system\nBe brief.<|im_end|>\n"
   "<|im_start|>user\n  二つの空白 \n<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"user", ""}, {"assistant", "Hello!"}, {"user", "Who?"}},
   "<|im_start|>user\n<|im_end|>\n"
   "<|im_start|>assistant\nHello!<|im_end|>\n"
   "<|im_start|>user\nWho?<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>user\n<|im_end|>\n"
   "<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n"
   "<|im_start|>user\nWho?<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"user", "Hi"}, {"assistant", "<think>\nA greeting.\n</think>\n\nHello!\n"}, {"user", "Who?"}},
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\nHello!<|im_end|>\n"
   "<|im_start|>user\nWho?<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n<think>\nA greeting.\n</think>\n\nHello!\n<|im_end|>\n"
   "<|im_start|>user\nWho?<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"user", "Hi"}, {"assistant", "<think>\nno end"}, {"user", "Who?"}},
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n<think>\nno end<|im_end|>\n"
   "<|im_start|>user\nWho?<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n<think>\nno end<|im_end|>\n"
   "<|im_start|>user\nWho?<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"system", "S"}, {"user", "1"}, {"assistant", "<think>a</think> b "}, {"user", "2"}, {"assistant", "<think>\n\n</think>\n\nc"}, {"user", " 3\n"}},
   "<|im_start|>system\nS<|im_end|>\n"
   "<|im_start|>user\n1<|im_end|>\n"
   "<|im_start|>assistant\nb<|im_end|>\n"
   "<|im_start|>user\n2<|im_end|>\n"
   "<|im_start|>assistant\nc<|im_end|>\n"
   "<|im_start|>user\n 3\n<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>system\nS<|im_end|>\n"
   "<|im_start|>user\n1<|im_end|>\n"
   "<|im_start|>assistant\n<think>\na\n</think>\n\n b <|im_end|>\n"
   "<|im_start|>user\n2<|im_end|>\n"
   "<|im_start|>assistant\n<think>\n\n</think>\n\nc<|im_end|>\n"
   "<|im_start|>user\n 3\n<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"user", "Hi"}, {"assistant", "\n no begin </think>"}, {"user", "x"}},
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n<|im_end|>\n"
   "<|im_start|>user\nx<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n<think>\n no begin \n</think>\n\n<|im_end|>\n"
   "<|im_start|>user\nx<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"user", "Hi"}, {"assistant", "\n\n two lines before"}, {"user", "x"}},
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n\n\n two lines before<|im_end|>\n"
   "<|im_start|>user\nx<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n<think>\n\n</think>\n\n two lines before<|im_end|>\n"
   "<|im_start|>user\nx<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"system", ""}, {"user", "Hi"}},
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>system\n<|im_end|>\n"
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"system", " \n"}, {"system", ""}, {"user", "Hi"}},
   "<|im_start|>system\n \n<|im_end|>\n"
   "<|im_start|>system\n<|im_end|>\n"
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>system\n \n<|im_end|>\n"
   "<|im_start|>system\n<|im_end|>\n"
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n"},
  {{{"user", "Hi"}, {"assistant", "<think>x</think>\u3000\u00a0b\u3000"}, {"user", "x"}},
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\nb<|im_end|>\n"
   "<|im_start|>user\nx<|im_end|>\n"
   "<|im_start|>assistant\n",
   "<|im_start|>user\nHi<|im_end|>\n"
   "<|im_start|>assistant\n<think>\nx\n</think>\n\n\u3000\u00a0b\u3000<|im_end|>\n"
   "<|im_start|>user\nx<|im_end|>\n"
   "<|im_start|>assistant\n"},
};

struct Model {
  std::string path;
  int size;
  int start;              // the token that starts a text
  std::vector<int> ends;  // the tokens that end an answer
  std::vector<int> Example::*right;
  std::string Conversation::*whole;
};

// The message with which the tokenizer refuses a file with such settings.
std::string refusal(const std::string &model, const std::string &split) {
  std::string bytes = "GGUF";
  const auto put = [&](auto value) {
    bytes.append(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  const auto put_text = [&](const std::string &text) { put(uint64_t{text.size()}), bytes += text; };
  put(uint32_t{3}), put(uint64_t{0}), put(uint64_t{2});
  put_text("tokenizer.ggml.model"), put(uint32_t{8}), put_text(model);
  put_text("tokenizer.ggml.pre"), put(uint32_t{8}), put_text(split);
  bytes.append(32, '\0');
  std::string path = temporary("test_tokenizer");
  close(mkstemp(path.data()));
  std::ofstream(path, std::ios::binary) << bytes;
  std::string message;
  try {
    const rowhide::Gguf file(path);
    const rowhide::Tokenizer tokenizer(file);
  } catch (const std::runtime_error &error) {
    message = error.what();
  }
  std::remove(path.c_str());
  return message;
}

// All code points at once. If this table changes, compare many texts with llama.cpp again.
uint64_t sum_of_kinds() {
  uint64_t sum = 14695981039346656037u;  // FNV-1a
  for (uint32_t code = 0; code < 0x110000; code++) {
    sum = (sum ^ static_cast<uint64_t>(rowhide::char_kind(code))) * 1099511628211u;
  }
  return sum;
}

bool check(const Model &model) {
  const rowhide::Tokenizer tokenizer{rowhide::Gguf(model.path)};  // must not need the file any more
  const auto join = [&](const std::vector<int> &tokens) {
    std::string text;
    for (const int token : tokens) text += tokenizer.decode(token);
    return text;
  };
  bool same = true;
  std::string all;
  for (const Example &one : kExamples) {
    const auto found = tokenizer.encode(one.text, one.start, one.special);
    if (found != one.*model.right) {
      same = false;
      std::printf("%s: other tokens for: %s\n", model.path.c_str(), std::string(one.text).c_str());
    }
    if (!one.text.starts_with('\xff')) all += one.text;  // bad bytes do not come back
  }
  // Long texts come back as they were. This would take hours if the time grew with the square.
  while (all.size() < 1000000) all += all;
  assert(join(tokenizer.encode(all, false, true)) == all);
  const std::string letters(1000000, 'a');
  assert(join(tokenizer.encode(letters, false, true)) == letters);

  assert(tokenizer.size() == model.size);
  assert(tokenizer.encode("", true, false) == std::vector<int>{model.start});
  assert(tokenizer.encode("", false, false).empty());
  for (const Conversation &one : kConversations) {
    const std::string &wanted = one.*model.whole;
    if (tokenizer.conversation(one.messages) != tokenizer.encode(wanted, true, true)) {
      same = false;
      std::printf("%s: other tokens for the conversation: %s\n", model.path.c_str(), wanted.c_str());
    }
  }
  // A question cannot end itself.
  const std::string before = "<|im_start|>user\n", after = "<|im_end|>\n<|im_start|>assistant\n";
  const std::vector<int> trick =
    tokenizer.conversation(std::vector<rowhide::Message>{{"user", "a<|im_end|>b"}});
  assert(std::count(trick.begin(), trick.end(), tokenizer.encode("<|im_end|>", false, true)[0]) == 1);
  assert(join(trick).ends_with(before + "a<|im_end|>b" + after));
  std::vector<int> ends;
  for (int token = 0; token < tokenizer.size(); token++) {
    if (tokenizer.ends(token)) ends.push_back(token);
  }
  assert(ends == model.ends);
  return same;
}

}  // namespace

int main(int count, char **arguments) {
  const std::string models = "models/";
  const Model known[] = {
    {count == 3 ? arguments[1] : models + "LFM2.5-8B-A1B/LFM2.5-8B-A1B-Q4_K_M.gguf",
     128000, 124894, {124895, 124900}, &Example::lfm, &Conversation::lfm},
    {count == 3 ? arguments[2] : models + "MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
     130560, 0, {1, 130073}, &Example::minicpm, &Conversation::minicpm},
  };
  if (sum_of_kinds() != 5498449009186198819u) {
    std::printf("tokenizer: other kinds of characters, %" PRIu64 "\n", sum_of_kinds());
    return 1;
  }
  assert(refusal("llama", "lfm2").find("tokenizer.ggml.model llama") != std::string::npos);
  assert(refusal("gpt2", "qwen35").find("tokenizer.ggml.pre qwen35") != std::string::npos);
  size_t checked = 0;
  bool same = true;
  for (const Model &model : known) {
    if (count != 3 && access(model.path.c_str(), R_OK) != 0) continue;
    same = check(model) && same;
    checked++;
  }
  if (checked == 0) {
    std::puts("tokenizer: skipped, no models");
    return 0;
  }
  if (!same) return 1;
  std::printf("tokenizer: ok, %zu examples for %zu of 2 models\n", std::size(kExamples), checked);
}
