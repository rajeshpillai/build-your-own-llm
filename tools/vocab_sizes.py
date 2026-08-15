#!/usr/bin/env python3
"""Characters are wasteful. Words are too many.

Before building a tokenizer it is worth measuring why we need one. Three
schemes, on the same text, counted rather than argued about.

    characters   a tiny vocabulary and very long sequences
    words        short sequences and a vocabulary with no end to it
    byte pairs   what we build next

The number that matters is sequence length, because the model can only look
back a fixed number of tokens. At one token per character, 128 tokens of
context is about 128 characters, which is a sentence and a half. The same 128
tokens of byte pair encoding is a short paragraph.
"""

import sys
from pathlib import Path

SLICE = Path(__file__).parent.parent / "data" / "tinystories-60mb.txt"


def main():
    text = SLICE.read_text(encoding="utf-8")[:5_000_000]

    n_bytes = len(text.encode("utf-8"))

    characters = sorted(set(text))
    words = text.split()
    unique_words = set(words)

    print(f"text measured        {n_bytes:,} bytes")
    print()
    print(f"{'scheme':>14}{'vocabulary':>14}{'tokens':>14}"
          f"{'bytes a token':>16}")

    print(f"{'characters':>14}{len(characters):>14,}{len(text):>14,}"
          f"{n_bytes / len(text):>16.2f}")

    print(f"{'words':>14}{len(unique_words):>14,}{len(words):>14,}"
          f"{n_bytes / len(words):>16.2f}")
    print()

    print("Neither is usable.")
    print()
    print(f"Characters give {len(characters)} symbols, which is easy to learn,")
    print("but a sentence is a hundred tokens long and the model spends its")
    print("whole context window on one sentence.")
    print()
    print(f"Words give short sequences and {len(unique_words):,} symbols on")
    print("five megabytes alone. Read more text and that number keeps")
    print("climbing, and every word you have never seen has no token at all.")
    print()

    # How fast does the word vocabulary grow? If it settled, words would be
    # a fine answer. It does not settle.
    print("the word vocabulary as we read more:")
    for cut in (100_000, 500_000, 1_000_000, 5_000_000):
        seen = set(text[:cut].split())
        print(f"  {cut:>9,} characters  ->  {len(seen):>7,} different words")


if __name__ == "__main__":
    sys.exit(main())
