// What kind of character a code point is, as far as tokenizers ask.
#pragma once

#include <cstdint>

namespace rowhide {

enum class CharKind : uint8_t {
  kOther,
  kLetter,  // \p{L}
  kNumber,  // \p{N}
  kBreak,   // \r and \n
  kSpace    // the rest of \s
};

CharKind char_kind(uint32_t code);

}  // namespace rowhide
