// Answers requests over HTTP, in the form that programs for the API of OpenAI know:
// POST /v1/chat/completions, GET /v1/models and GET /health.
#pragma once

#include <string>

#include "model.h"
#include "shelf.h"
#include "tokenizer.h"

namespace rowhide {

struct Serving {
  int port = 8080;
  std::string name;   // of the model
  Sampling sampling;  // unless a request has its own
  bool seeded = false;  // whether the seed counts, too. If not, each request gets another one
  Shelf *shelf = nullptr;  // for texts, if they are to stay after the program has ended
};

// Only programs on this computer can connect. Returns never; throws std::runtime_error if the port
// is not free, and ends the program if the GPU has failed.
[[noreturn]] void serve(Model &model, const Tokenizer &tokenizer, const Serving &serving);

}  // namespace rowhide
