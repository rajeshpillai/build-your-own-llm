#!/usr/bin/env python3
"""Turning scores into probabilities.

The model's last layer produces one number per possible token. Those numbers
are called logits, and they are not probabilities. They can be negative, and
they do not add up to anything in particular.

Softmax turns them into probabilities in two moves. Exponentiate, which makes
everything positive and makes big scores much bigger than small ones. Then
divide by the total, so the numbers add up to one.
"""

import sys

import torch
from torch.nn import functional as F


def softmax(scores):
    """Turn a row of scores into probabilities.

    scores  a one dimensional tensor of logits

    Subtracting the largest score first is the one detail that matters. It
    changes nothing mathematically, because the same factor cancels in the
    division. It changes everything numerically: without it, a score of 800
    becomes the exponential of 800, which is larger than a float can hold,
    and the answer is a row of not-a-number.
    """
    shifted = scores - scores.max()
    exponentiated = shifted.exp()
    return exponentiated / exponentiated.sum()


def main():
    torch.manual_seed(1337)

    scores = torch.tensor([2.0, 1.0, 0.1, -1.0])

    def row(t):
        return "  ".join(f"{v:7.4f}" for v in t)

    print(f"scores        {row(scores)}")

    ours = softmax(scores)
    theirs = F.softmax(scores, dim=-1)

    print(f"ours          {row(ours)}")
    print(f"torch's       {row(theirs)}")
    print(f"ours add to   {ours.sum().item():.4f}")
    print(f"they agree    {torch.allclose(ours, theirs)}")
    print()

    print("what temperature does to the same four scores:")
    for temperature in (0.25, 0.5, 1.0, 2.0, 10.0):
        probs = softmax(scores / temperature)
        shown = "  ".join(f"{p:.0%}" for p in probs)
        print(f"  {temperature:5.2f}   {shown}")
    print()
    print("Low temperature sharpens towards the best score.")
    print("High temperature flattens towards an even guess.")
    print()

    big = torch.tensor([800.0, 799.0])
    print(f"without the max subtraction, exp(800) overflows:")
    print(f"  exp of 800 is {big[0].exp().item()}")
    print(f"  our softmax still works: {row(softmax(big))}")


if __name__ == "__main__":
    sys.exit(main())
