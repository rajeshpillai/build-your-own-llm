#!/usr/bin/env python3
"""Bytes, an alphabet that never fails.

The character vocabulary in tools/chars.py has a problem you only meet later.
It knows the 68 characters that were in the text we looked at. Hand it a
character that was not, and it raises.

That is not a rare edge case. The dataset itself has curly quotation marks
and an en dash. A viewer will paste in an emoji within about four minutes.

Bytes have no such problem. UTF-8 turns any text at all into a sequence of
numbers from 0 to 255. The alphabet is always exactly 256 symbols, it never
grows, and nothing can fall outside it.

The cost is length. A curly quote is one character and three bytes. An emoji
is one character and four. Section 2 spends the rest of itself buying that
length back.
"""

import sys


def to_bytes(text):
    """Turn text into a list of numbers from 0 to 255.

    text  the text to encode

    encode("utf-8") gives a bytes object, and list() over it gives the
    numbers. Every character in every language ends up somewhere in 0 to
    255, spread over one to four of them.
    """
    return list(text.encode("utf-8"))


def from_bytes(numbers):
    """Turn a list of numbers back into text.

    numbers  the byte values

    bytes() takes the list back to raw bytes, and decode reads them as UTF-8.
    """
    return bytes(numbers).decode("utf-8")


def main():
    samples = [
        "cat",
        "“Wow”",          # the curly quotes from the dataset
        "café",
        "–",                   # an en dash
        "\U0001f642",               # an emoji
        "नमस्ते",   # Hindi
    ]

    print(f"{'text':>10}{'characters':>12}{'bytes':>7}   byte values")
    for text in samples:
        raw = to_bytes(text)
        print(f"{text:>10}{len(text):>12}{len(raw):>7}   {raw}")

    print()
    print("Characters and bytes are not the same count, and the difference")
    print("is the whole reason a byte alphabet always works.")
    print()

    for text in samples:
        assert from_bytes(to_bytes(text)) == text
    print("everything round trips")
    print()

    print("the alphabet is always the same size:")
    print(f"  characters in 200,000 of the slice   68")
    print(f"  characters in 5,000,000 of it        80")
    print(f"  code points Unicode allows for       {sys.maxunicode + 1:,}")
    print(f"  byte values                          256, forever")
    print()
    print("Read more text and the character count climbs too. It climbs")
    print("slowly, which is why it is easy to miss until it breaks.")


if __name__ == "__main__":
    sys.exit(main())
