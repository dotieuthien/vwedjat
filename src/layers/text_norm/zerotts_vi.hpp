// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The Vietnamese text normalizer of ZeroTTS: written forms become the words a speaker
// says. Dates, clock times, versions, fractions, degrees, percentages, numbers with their
// separators and signs, small sums, acronyms of a list, and '@'. URLs and e-mail
// addresses are left as they are, and so is everything else: money, units, ranges, Roman
// numerals without a cue word.
//
// Its output is plain Vietnamese text, so a model that reads text can use it. The rules
// are that model's package's, choice for choice, and its tests hold them there: rules of
// another origin are a file of their own in this folder, not a change to these.

#pragma once

#include <memory>
#include <string>

namespace vwedjat::layers {

class ZeroTtsViNormalizer {
public:
    ZeroTtsViNormalizer(); // with the acronyms this build has (zerotts_vi_abbreviations.txt)
    // abbreviations: "ACRONYM:reading[,reading...]" a line, UTF-8; the first reading is spoken
    explicit ZeroTtsViNormalizer(const std::string & abbreviations);
    ~ZeroTtsViNormalizer();

    // UTF-8 text in, UTF-8 text out, in Unicode NFC. Text without such forms comes back
    // as it is, but for NFC; URLs and e-mail addresses are never touched.
    std::string normalize(const std::string & text) const;

private:
    struct Readings;
    std::unique_ptr<Readings> readings_;
};

} // namespace vwedjat::layers
