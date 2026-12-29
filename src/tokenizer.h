// Turns text into tokens and back, as the model in a GGUF file expects it.
#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gguf.h"

namespace rowhide {

struct Message {
  std::string role;  // "system", "user" or "assistant"
  std::string text;
};

class Tokenizer {
 public:
  explicit Tokenizer(const Gguf &file);  // throws for a kind of tokenizer that it does not know
  ~Tokenizer();

  // The same tokens as llama_tokenize(vocab, text, add_special = start, parse_special = special).
  std::vector<int> encode(std::string_view text, bool start, bool special) const;

  // A conversation in the form that the model was trained on, up to where the next answer begins. What
  // looks like the end of a message in a text is only text. Of the thoughts in earlier answers, the
  // model gets as much as the template in its file would give it.
  std::vector<int> conversation(std::span<const Message> messages) const;
  // Whether that is only a guess, because the file has a template that it was not made for.
  bool guesses_form() const;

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
