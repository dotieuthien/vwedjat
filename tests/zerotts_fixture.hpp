// A tokenizer like ZeroTTS's with a few tokens, for tests: a, b, c, ab, abc, bc, a space, a
// dot, 1, 2 and U+1EC7 at ids 9 to 19; merges a+b, ab+c, b+c in this order.

#pragma once

namespace zerotts_fixture {

constexpr int kVocab = 20;

constexpr const char * kTokenizer =
"{\"version\": \"1.0\", \"truncation\": null, \"padding\": null, \"added_tokens\": [{\"id\": 0, \"con"
    "tent\": \"<pad>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": fal"
    "se, \"special\": true}, {\"id\": 1, \"content\": \"<bos>\", \"single_word\": false, \"lstrip\": fals"
    "e, \"rstrip\": false, \"normalized\": false, \"special\": true}, {\"id\": 2, \"content\": \"<eot>\","
    " \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": t"
    "rue}, {\"id\": 3, \"content\": \"<soa>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": fal"
    "se, \"normalized\": false, \"special\": true}, {\"id\": 4, \"content\": \"<slot>\", \"single_word\":"
    " false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": true}, {\"id\": 5,"
    " \"content\": \"<eoa>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\""
    ": false, \"special\": true}, {\"id\": 6, \"content\": \"<en>\", \"single_word\": false, \"lstrip\": "
    "false, \"rstrip\": false, \"normalized\": false, \"special\": true}, {\"id\": 7, \"content\": \"<vi>"
    "\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\""
    ": true}, {\"id\": 8, \"content\": \"<unk>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": "
    "false, \"normalized\": false, \"special\": true}], \"normalizer\": {\"type\": \"Sequence\", \"normal"
    "izers\": [{\"type\": \"NFC\"}, {\"type\": \"Replace\", \"pattern\": {\"Regex\": \"\\\\s+\"}, \"conte"
    "nt\": \" \"}]}, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Split\""
    ", \"pattern\": {\"Regex\": \"\\\\s+\"}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \""
    "Punctuation\", \"behavior\": \"Isolated\"}, {\"type\": \"Digits\", \"individual_digits\": true}]}, \""
    "post_processor\": null, \"decoder\": {\"type\": \"Fuse\"}, \"model\": {\"type\": \"BPE\", \"dropout\""
    ": null, \"unk_token\": \"<unk>\", \"continuing_subword_prefix\": null, \"end_of_word_suffix\": null,"
    " \"fuse_unk\": false, \"byte_fallback\": false, \"ignore_merges\": false, \"vocab\": {\"<pad>\": 0, "
    "\"<bos>\": 1, \"<eot>\": 2, \"<soa>\": 3, \"<slot>\": 4, \"<eoa>\": 5, \"<en>\": 6, \"<vi>\": 7, \"<"
    "unk>\": 8, \" \": 9, \".\": 10, \"1\": 11, \"2\": 12, \"a\": 13, \"b\": 14, \"c\": 15, \"ab\": 16, \""
    "abc\": 17, \"bc\": 18, \"\\u1ec7\": 19}, \"merges\": [[\"a\", \"b\"], [\"ab\", \"c\"], [\"b\", \"c\""
    "]]}}";

} // namespace zerotts_fixture
