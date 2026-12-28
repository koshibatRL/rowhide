// Turns text into tokens and back, as the model in a GGUF file expects it.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gguf.h"

namespace rowhide {

class Tokenizer {
 public:
  explicit Tokenizer(const Gguf &file);  // throws for a kind of tokenizer that it does not know
  ~Tokenizer();

  // The same tokens as llama_tokenize(vocab, text, add_special = start, parse_special = special).
  std::vector<int> encode(std::string_view text, bool start, bool special) const;

  // A question in the form that both models were trained on, up to where the answer begins. What
  // looks like a special token in the question is only text.
  std::vector<int> question(std::string_view text) const;

  // The bytes of a token, perhaps only a part of a character. The same as llama_token_to_piece()
  // with lstrip = 0 and special = true.
  std::string decode(int token) const;

  bool ends(int token) const;  // whether an answer ends with it, as llama_vocab_is_eog()
  int size() const;            // how many tokens there are

 private:
  struct Tables;
  std::unique_ptr<const Tables> tables_;
};

}  // namespace rowhide
