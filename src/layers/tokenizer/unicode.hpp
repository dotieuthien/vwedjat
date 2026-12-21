#pragma once

// Unicode for the text a model reads: UTF-8, NFC, and character classes as the libraries a
// model was trained with define them. A text that is cut or normalized otherwise than in
// training gives other token ids, which does not fail: the model reads or speaks worse.
// So the classes are tables taken from those libraries (unicode_data.cpp), not <cctype>
// or <regex>, and the same on every platform.

#include <string>

namespace vwedjat::layers::unicode {

// The code points of `s`. A byte that does not start a well-formed sequence (a stray or
// missing continuation byte, an overlong form, a surrogate, a value past U+10FFFF)
// becomes U+FFFD, one for each such byte, and decoding goes on at the next byte.
std::u32string decode_utf8(const std::string & s);
std::string    encode_utf8(const std::u32string & s);

// Normalization Form C, as Python's unicodedata.normalize("NFC", s)
std::u32string to_nfc(const std::u32string & s);

// str.isspace() of Python: \s of its regular expressions, and what strip() and split() take
bool is_python_space(char32_t c);
// \w of Python's regular expressions: str.isalnum(), and '_'
bool is_python_word(char32_t c);

// str.isupper() and str.islower() of one character
bool is_python_upper(char32_t c);
bool is_python_lower(char32_t c);
// The lowercase of a code point as Python's regular expressions fold it for re.IGNORECASE,
// and str.upper() where that is one code point. str.lower() gives the same but for
// U+0130, which it turns into two code points, and a final sigma.
char32_t to_lower(char32_t c);
char32_t to_upper(char32_t c);

// What the Punctuation and the Digits pre-tokenizers of Hugging Face tokenizers isolate.
// These are not the general categories of the Unicode version above.
bool is_tokenizers_punctuation(char32_t c);
bool is_tokenizers_digit(char32_t c);

} // namespace vwedjat::layers::unicode
