#!/usr/bin/env python3
"""The mask that hides the future.

A model that predicts the next token must not be allowed to see it. That
sounds obvious, and it is the single easiest thing to get wrong, because
nothing crashes when you do. The loss simply becomes wonderful and the model
becomes useless.

The fix is three lines. Everything above the diagonal becomes negative
infinity before the softmax, and softmax turns negative infinity into zero.
"""

import sys

import torch
from torch.nn import functional as F

T = 5


def causal_mask(size):
    """Build a mask that allows a position to see itself and earlier.

    size  how many positions

    Returns a lower triangular matrix of ones and zeros. A one means allowed,
    a zero means hidden. torch.tril keeps the lower triangle of a matrix,
    including the diagonal, and zeroes the rest.
    """
    return torch.tril(torch.ones(size, size))


def apply_mask(weights, mask):
    """Hide the future in a table of attention weights.

    weights  the raw scores, shape T by T
    mask     the matrix from causal_mask

    masked_fill replaces every position where the condition is true. We fill
    with negative infinity rather than with zero, and the reason is the
    softmax that comes next: it exponentiates first, and the exponential of
    negative infinity is zero. Filling with zero would instead give each
    hidden position a weight of one, which is the opposite of what we want.
    """
    return weights.masked_fill(mask == 0, float("-inf"))


def main():
    torch.manual_seed(1337)

    weights = torch.randn(T, T)
    mask = causal_mask(T)

    print("raw scores, every position against every other:")
    print(weights.round(decimals=2))
    print()

    print("the mask. one means allowed, zero means hidden:")
    print(mask)
    print()

    masked = apply_mask(weights, mask)
    print("after masking:")
    print(masked.round(decimals=2))
    print()

    final = F.softmax(masked, dim=-1)
    print("after softmax. every row adds up to one:")
    print(final.round(decimals=2))
    print()

    print(f"row sums: {final.sum(dim=-1)}")
    print()
    print("read row 0. it can only see itself, so its weight is 1.")
    print("read the last row. it can see everything, and the weights differ.")


if __name__ == "__main__":
    sys.exit(main())
