#!/usr/bin/env python3
"""A language model with no learning in it at all.

Here is the whole job of a language model: given some text, say what is
likely to come next.

You can do that by counting. Go through the dataset and, for every character,
count what followed it. Ask what comes after "q" and the counts say "u",
nearly every time. That is a prediction, and we made it with a dict.

This file is the model the rest of the course replaces. It is worth building
because everything that comes later is an answer to a problem you can only
feel once you have watched this one generate a sentence.

Still no PyTorch. Standard library only.
"""

import random
import sys
from pathlib import Path

SLICE = Path(__file__).parent.parent / "data" / "tinystories-60mb.txt"


def count_pairs(text):
    """Count what follows each character.

    text  the text to count over

    Returns a dict of character to a dict of following character to count.
    So counts["q"]["u"] is how many times "u" came straight after "q".

    zip(text, text[1:]) walks the text beside itself, shifted by one, so each
    step gives a character and the one after it.
    """
    counts = {}
    for current, following in zip(text, text[1:]):
        if current not in counts:
            counts[current] = {}
        counts[current][following] = counts[current].get(following, 0) + 1
    return counts


def to_probabilities(row):
    """Turn one row of counts into probabilities.

    row  a dict of character to count

    Divide each count by the total. The numbers then add up to 1, which is
    what makes them probabilities rather than just counts.
    """
    total = sum(row.values())
    return {char: n / total for char, n in row.items()}


def sample(row, temperature=1.0, rng=random):
    """Pick one character, at random, weighted by the counts.

    row          a dict of character to count
    temperature  below 1 favours the common choices, above 1 flattens them
    rng          a random.Random, so a run can be repeated exactly

    Raising each weight to the power of one over the temperature is what
    temperature does. At 0.1 the largest weight swamps everything and the
    text repeats itself. At 2.0 the weights flatten towards equal and the
    text falls apart.

    random.choices does the drawing. It takes the options and their weights,
    and returns a list, which is why the [0] is there.
    """
    chars = list(row)
    weights = [count ** (1.0 / temperature) for count in row.values()]
    return rng.choices(chars, weights=weights)[0]


def generate(counts, start, length, temperature=1.0, rng=random):
    """Generate text one character at a time.

    counts       the table from count_pairs
    start        the character to begin from
    length       how many characters to produce
    temperature  passed through to sample
    rng          a random.Random

    Each character is chosen from the row for the character before it, and
    then becomes the character before the next one. That is the entire loop,
    and it is the same loop a transformer uses. Only the row changes.
    """
    out = [start]
    current = start

    for _ in range(length):
        if current not in counts:
            break
        current = sample(counts[current], temperature, rng)
        out.append(current)

    return "".join(out)


def main():
    text = SLICE.read_text(encoding="utf-8")[:1_000_000]
    counts = count_pairs(text)

    print(f"characters counted  {len(text):,}")
    print(f"rows in the table   {len(counts)}")
    print()

    for char in ["q", "t", " "]:
        row = to_probabilities(counts[char])
        best = sorted(row.items(), key=lambda kv: -kv[1])[:5]
        shown = "  ".join(f"{c!r} {p:.0%}" for c, p in best)
        print(f"after {char!r}:  {shown}")

    print()
    rng = random.Random(1337)
    for temperature in [0.5, 1.0, 2.0]:
        line = generate(counts, "O", 200, temperature, rng)
        print(f"temperature {temperature}")
        print(f"  {line[:180]!r}")
        print()


if __name__ == "__main__":
    sys.exit(main())
