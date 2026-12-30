// The commands of the program that only tests use, after rowhide [OPTIONS]:
//   scores MODEL TOKENS SCORES TRACE [POSITIONS]   reads the tokens, writes the scores of all words
//                              after each of them as floats, and what else is needed to check them
//                              (Model::trace). Positions: a file like TOKENS, for fewer scores. Then it
//                              reads all tokens up to the next position at once
//   write MODEL TOKENS COUNT [SCORES TRACE]   goes on with the most likely tokens, prints them and the
//                              time, and writes the same as above, but only for the last token
//   shelf MODEL TOKENS FOLDER  keeps the texts in a folder, and goes on with those that are there; see
//                              from_shelf()
//   again MODEL TOKENS         goes back a little in each text and reads the end again; prints whether
//                              the scores are the same as before
//   talks MODEL TOKENS FOLDER ROUNDS   random conversations; see talks()
//   compare MODEL TOKENS ROUNDS [KERNELS ...]   which kernels are the fastest? The first are those of
//                              the program, the others are source files; the text is the first one in
//                              TOKENS
// TOKENS is a file with the ids of the tokens, separated by spaces, one text per line.
// Three more need no model in the memory and are in main.cpp:
//   share MODEL BYTES          prints which share of the experts stays in so much memory
//   tokens MODEL TEXT          prints the tokens of a file with a text
//   drop MODEL                 makes macOS forget its copy of the file in memory, and prints the share
//                              that stays
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "gguf.h"
#include "model.h"

namespace rowhide {

// A number of tokens on the command line, also for the other commands; throws std::runtime_error
int count_in(const std::string &text);

std::vector<std::vector<int>> texts_in(const std::string &path);  // throws std::runtime_error

// Whether there is such a command, with so many others after TOKENS
bool is_trial(const std::string &what, size_t others);

// How many tokens its model has to keep, or more if somebody wants so
int context_for(const std::string &what, const std::vector<std::vector<int>> &texts,
                const std::vector<std::string> &others, int wanted);

// Runs it. Returns the code for the end of the program.
int try_out(const Weights &weights, const Gguf &file, const std::string &what,
            const std::vector<std::vector<int>> &texts, const std::vector<std::string> &others,
            const Sampling &sampling, bool single, int context);

}  // namespace rowhide
