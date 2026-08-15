#!/usr/bin/env python3
"""Text as numbers, the simplest way there is.

A model cannot add up letters. Before anything else can happen, text has to
become numbers, and something has to turn those numbers back into text
afterwards.

The simplest scheme: list every character that appears, sort them, and use a
character's position in that list as its number.

There is no PyTorch in this file and none anywhere in section 1. Everything
here is the Python standard library.
"""

import sys
from pathlib import Path

SLICE = Path(__file__).parent.parent / "data" / "tinystories-60mb.txt"


def build_vocab(text):
    """List every character in text, sorted, with no repeats.

    text  the text to look at

    Returns a list of characters. Sorting is what makes this repeatable: a
    set has no order, so without sorted() the same text would give different
    numbers on different runs, and a saved model would decode to nonsense.
    """
    return sorted(set(text))


def encode(text, vocab):
    """Turn text into a list of numbers.

    text   the text to encode
    vocab  the character list from build_vocab

    Each character becomes its position in the vocabulary. The dict is built
    first because looking a character up in a list means walking the list,
    and doing that once per character is slow enough to notice.
    """
    index = {char: i for i, char in enumerate(vocab)}
    return [index[char] for char in text]


def decode(numbers, vocab):
    """Turn a list of numbers back into text.

    numbers  the numbers to decode
    vocab    the same character list encode used

    Position back to character, then join. If the vocabulary is not the one
    that encoded the text, this returns confident nonsense rather than an
    error, which is why the two are always saved together.
    """
    return "".join(vocab[n] for n in numbers)


def main():
    text = SLICE.read_text(encoding="utf-8")[:200_000]
    vocab = build_vocab(text)

    print(f"characters read   {len(text):,}")
    print(f"different ones    {len(vocab)}")
    print(f"the vocabulary    {''.join(vocab)!r}")
    print()

    sample = "Once upon a time"
    numbers = encode(sample, vocab)

    print(f"encode {sample!r}")
    print(f"  -> {numbers}")
    print(f"decode back")
    print(f"  -> {decode(numbers, vocab)!r}")
    print()
    print(f"round trip on the whole text: "
          f"{decode(encode(text, vocab), vocab) == text}")


if __name__ == "__main__":
    sys.exit(main())
