#!/usr/bin/env python3
"""Why we divide by the square root of the head size.

In the attention head there is a line that ends in a division nobody explains
the first time:

    weights = q @ k.transpose(-2, -1) * head_size ** -0.5

Here is what it is for.

A dot product of two vectors of length H, each with numbers of about unit
size, comes out about H times bigger than its parts. So the raw scores grow
with the head size. Softmax does not care about the size of a difference in
absolute terms, but it cares enormously about the size of the differences
between the scores, and large scores mean large differences.

Push large differences through a softmax and it goes nearly one-hot. Every
token attends almost entirely to one other token, and it learns very slowly,
because a nearly one-hot softmax has nearly no gradient.

Dividing by the square root of the head size cancels the growth exactly.
"""

import sys

import torch
from torch.nn import functional as F

B, T = 1, 8


def scores(head_size, scaled):
    """Make attention scores at a given head size.

    head_size  how many numbers each query and key carry
    scaled     divide by the square root of the head size, or not

    Returns the scores for one sequence, shape T by T.
    """
    q = torch.randn(B, T, head_size)
    k = torch.randn(B, T, head_size)

    out = q @ k.transpose(-2, -1)
    if scaled:
        out = out * head_size ** -0.5

    return out[0]


def main():
    torch.manual_seed(1337)

    print(f"{'head size':>10}{'unscaled var':>16}{'scaled var':>14}")
    for head_size in (8, 32, 128, 512):
        torch.manual_seed(1337)
        raw = scores(head_size, scaled=False)
        torch.manual_seed(1337)
        fixed = scores(head_size, scaled=True)
        print(f"{head_size:>10}{raw.var().item():>16.2f}"
              f"{fixed.var().item():>14.2f}")

    print()
    print("The unscaled variance grows with the head size.")
    print("The scaled variance stays near one, whatever the head size.")
    print()

    torch.manual_seed(1337)
    raw = scores(128, scaled=False)
    torch.manual_seed(1337)
    fixed = scores(128, scaled=True)

    print("at head size 128, softmax of one row, unscaled:")
    print(F.softmax(raw[0], dim=-1).round(decimals=3))
    print()
    print("the same row, scaled:")
    print(F.softmax(fixed[0], dim=-1).round(decimals=3))
    print()
    print("Unscaled, one position takes nearly all the weight.")
    print("A head that only ever looks at one token has little to learn.")


if __name__ == "__main__":
    sys.exit(main())
