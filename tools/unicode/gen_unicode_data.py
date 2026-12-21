# /// script
# requires-python = "==3.13.*"
# dependencies = ["tokenizers==0.23.1"]
# ///
"""Write src/layers/tokenizer/unicode_data.cpp, the tables of layers/tokenizer/unicode.cpp.

    uv run tools/unicode/gen_unicode_data.py src/layers/tokenizer/unicode_data.cpp

The tables are what two libraries answer about every code point, so that C++ reads a text
as the Python a model was trained with does:

    Python's unicodedata   NFC (combining classes, decompositions, composites),
    and str                str.isspace(), isalnum(), isupper(), islower(), and the
                           lowercase and uppercase of a code point that are one code point
    Hugging Face           what the Punctuation and the Digits pre-tokenizers isolate,
    tokenizers             asked of the library itself

The file is checked in: a build does not run this. It is run again when a model needs
the tables of other versions, with UNICODE and TOKENIZERS below changed to them; the ids
of the models that are there must then be compared with their references again.
"""
import _sre
import sys
import unicodedata as ud

import tokenizers
from tokenizers import pre_tokenizers

UNICODE = "15.1.0"  # of Python's unicodedata: Python 3.13
TOKENIZERS = "0.23.1"

if ud.unidata_version != UNICODE or tokenizers.__version__ != TOKENIZERS:
    sys.exit(f"the tables are those of Unicode {UNICODE} and tokenizers {TOKENIZERS}; "
             f"this Python has Unicode {ud.unidata_version} and tokenizers {tokenizers.__version__}")
if len(sys.argv) != 2:
    sys.exit(__doc__)
out_path = sys.argv[1]
cps = [c for c in range(0x110000) if not (0xD800 <= c <= 0xDFFF)]


def ranges(pred):
    out, start, prev = [], None, None
    for c in cps:
        if pred(c):
            if start is None:
                start = c
            elif c != prev + 1:
                out.append((start, prev))
                start = c
            prev = c
    if start is not None:
        out.append((start, prev))
    return out


# combining classes
ccc, start, prev, cur = [], None, None, 0
for c in cps:
    v = ud.combining(chr(c))
    if v != cur or (start is not None and c != prev + 1):
        if cur:
            ccc.append((start, prev, cur))
        start, cur = c, v
    prev = c
if cur:
    ccc.append((start, prev, cur))

# canonical decompositions, one level; Hangul syllables are computed
decomp = []
for c in cps:
    if 0xAC00 <= c <= 0xD7A3:
        continue
    d = ud.decomposition(chr(c))
    if d and not d.startswith("<"):
        parts = [int(x, 16) for x in d.split()]
        assert 1 <= len(parts) <= 2
        decomp.append((c, parts[0], parts[1] if len(parts) == 2 else 0))
# primary composites: the pairs that compose back (the composition exclusions do not)
comp = sorted((a, b, c) for c, a, b in decomp if b and ud.normalize("NFC", chr(a) + chr(b)) == chr(c))
for a, b, c in comp:
    assert ud.normalize("NFC", chr(c)) == chr(c)

space = ranges(lambda c: chr(c).isspace())
word = ranges(lambda c: chr(c).isalnum())
upper = ranges(lambda c: chr(c).isupper())
lower = ranges(lambda c: chr(c).islower())


def case_runs(mapping):
    """(first, last, step, delta): the code points first, first + step, ..., last map to themselves + delta."""
    pairs = [(c, mapping(c)) for c in cps]
    pairs = [(c, m) for c, m in pairs if m is not None and m != c]
    runs = []
    for c, m in pairs:
        if runs:
            first, last, step, delta = runs[-1]
            if m - c == delta and (step == 0 and c - last in (1, 2) or step and c - last == step):
                runs[-1] = (first, c, c - last, delta)
                continue
        runs.append((c, c, 0, m - c))
    return [(first, last, step or 1, delta) for first, last, step, delta in runs]


# The lowercase of a code point as Python's regular expressions fold it (re.IGNORECASE):
# one code point always, also where str.lower() gives two (U+0130).
to_lower = case_runs(_sre.unicode_tolower)
to_upper = case_runs(lambda c: ord(chr(c).upper()) if len(chr(c).upper()) == 1 else None)

P = pre_tokenizers.Punctuation(behavior="isolated")
D = pre_tokenizers.Digits(individual_digits=True)
punct = ranges(lambda c: len(P.pre_tokenize_str("a" + chr(c) + "a")) == 3)
numeric = ranges(lambda c: len(D.pre_tokenize_str("a" + chr(c) + "a")) == 3)

py_punct = ranges(lambda c: ud.category(chr(c)).startswith("P") or (c < 128 and chr(c) in '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'))
py_num = ranges(lambda c: ud.category(chr(c)).startswith("N"))


def count(r):
    return sum(b - a + 1 for a, b in r)


def members(r):
    return {c for a, b in r for c in range(a, b + 1)}


pd_more, pd_less = len(members(punct) - members(py_punct)), len(members(py_punct) - members(punct))
nd_more, nd_less = len(members(numeric) - members(py_num)), len(members(py_num) - members(numeric))


def h(v):
    return f"0x{v:04X}"


def table(f, kind, name, what, items, fmt, per_line):
    f.write(f"// {what}\nconst {kind} {name}_[{len(items)}] = {{\n")
    for i in range(0, len(items), per_line):
        f.write("    " + " ".join(fmt(x) for x in items[i:i + per_line]) + "\n")
    f.write("};\n\n")


tables = (
    ("CombiningRange", "combining", "kCombining", "canonical combining class, where it is not 0", ccc,
     lambda x: f"{{{h(x[0])},{h(x[1])},{x[2]}}},", 5),
    ("Decomposition", "decomposition", "kDecomposition", "canonical decomposition, one level (Hangul syllables are computed)", decomp,
     lambda x: f"{{{h(x[0])},{h(x[1])},{h(x[2]) if x[2] else 0}}},", 5),
    ("Composition", "composition", "kComposition", "primary composites, by (first, second): the decompositions that compose back", comp,
     lambda x: f"{{{h(x[0])},{h(x[1])},{h(x[2])}}},", 5),
    ("CodeRange", "python_space", "kPythonSpace", "Python's str.isspace(): \\s of its regular expressions, strip() and split()", space,
     lambda x: f"{{{h(x[0])},{h(x[1])}}},", 8),
    ("CodeRange", "python_alnum", "kPythonAlnum", "Python's str.isalnum(): with '_', \\w of its regular expressions", word,
     lambda x: f"{{{h(x[0])},{h(x[1])}}},", 8),
    ("CodeRange", "python_upper", "kPythonUpper", "Python's str.isupper() of one character", upper,
     lambda x: f"{{{h(x[0])},{h(x[1])}}},", 8),
    ("CodeRange", "python_lower", "kPythonLower", "Python's str.islower() of one character", lower,
     lambda x: f"{{{h(x[0])},{h(x[1])}}},", 8),
    ("CaseRun", "to_lower", "kToLower", "lowercase, as re.IGNORECASE folds: first, first + step, ..., last, each plus delta", to_lower,
     lambda x: f"{{{h(x[0])},{h(x[1])},{x[2]},{x[3]}}},", 5),
    ("CaseRun", "to_upper", "kToUpper", "str.upper() where it is one code point, as runs like kToLower's", to_upper,
     lambda x: f"{{{h(x[0])},{h(x[1])},{x[2]},{x[3]}}},", 5),
    ("CodeRange", "tokenizers_punctuation", "kTokenizersPunctuation", "what the Punctuation pre-tokenizer isolates", punct,
     lambda x: f"{{{h(x[0])},{h(x[1])}}},", 8),
    ("CodeRange", "tokenizers_digit", "kTokenizersDigit", "what the Digits pre-tokenizer isolates", numeric,
     lambda x: f"{{{h(x[0])},{h(x[1])}}},", 8),
)

with open(out_path, "w", encoding="ascii", newline="\n") as f:
    f.write(f"""// Generated with tools/unicode/gen_unicode_data.py, do not edit.
//
// From the Unicode Character Database {ud.unidata_version} (Python's unicodedata): the canonical
// combining classes, the canonical decompositions, the primary composites, the classes
// str.isspace(), isalnum(), isupper() and islower() as Python defines them, and the
// lowercase and the uppercase of a code point.
// Unicode data: Copyright (c) Unicode, Inc., under the Unicode License v3
// (https://www.unicode.org/license.txt).
//
// From Hugging Face tokenizers {tokenizers.__version__}, by asking its pre-tokenizers about every code
// point: what Punctuation and Digits isolate. Its tables come from other Unicode versions
// than {ud.unidata_version}, and token ids depend on them: against the general categories of {ud.unidata_version}
// (P* and ASCII punctuation; Nd, Nl, No), kTokenizersPunctuation has {pd_more} code points more
// and {pd_less} fewer, kTokenizersDigit {nd_more} more and {nd_less} fewer.

#include "layers/tokenizer/unicode_data.hpp"

namespace vwedjat::layers::unicode {{
namespace {{

""")
    for kind, name, _, what, items, fmt, per_line in tables:
        table(f, kind, name, what, items, fmt, per_line)
    f.write("} // namespace\n\n")
    for kind, name, exported, _, items, _, _ in tables:
        f.write(f"const Table<{kind}> {exported} = {{{name}_, {len(items)}}};\n")
    f.write("\n} // namespace vwedjat::layers::unicode\n")
print("ccc", len(ccc), "decomp", len(decomp), "comp", len(comp), "space", len(space), count(space), "word", len(word), count(word),
      "upper", len(upper), count(upper), "lower", len(lower), count(lower), "to_lower", len(to_lower), "to_upper", len(to_upper),
      "punct", len(punct), count(punct), "numeric", len(numeric), count(numeric), "diffs", pd_more, pd_less, nd_more, nd_less)
