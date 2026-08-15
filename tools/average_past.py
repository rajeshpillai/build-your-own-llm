#!/usr/bin/env python3
"""Attention, with the attention taken out.

Attention is a weighted average of everything that came before. Before the
weights turn up it is worth doing the simplest version, where every earlier
token counts the same. That is just an average.

This file does that average twice. Once with two loops, which is obvious and
slow. Once with a single matrix multiply, which is the same answer and is
what the model actually runs.

Getting from the first to the second is the only hard idea in section 4.
"""

import sys

import torch

torch.manual_seed(1337)

B, T, C = 1, 5, 2   # one sequence, five tokens, two numbers each


def average_loop(x):
    """Average every token with all the tokens before it, using loops.

    x  a tensor of shape B by T by C

    Returns a tensor of the same shape. Row t of the answer is the mean of
    rows 0 through t of the input, so row 0 is itself and the last row is
    the mean of everything.

    Note what row t does *not* include: anything after t. A token predicting
    the next one is not allowed to have seen it.
    """
    B, T, C = x.shape
    out = torch.zeros(B, T, C)

    for b in range(B):
        for t in range(T):
            so_far = x[b, :t + 1]        # shape t + 1 by C
            out[b, t] = so_far.mean(dim=0)

    return out


def average_matmul(x):
    """The same average, as one matrix multiply.

    x  a tensor of shape B by T by C

    torch.tril of a square of ones gives a lower triangular matrix: row t has
    ones in the first t + 1 places and zeros after. Divide each row by its
    own sum and those ones become equal weights that add up to one.

    Multiplying that T by T matrix by the B by T by C input gives B by T by
    C. Row t of the result is the weighted sum of all the input rows, and
    since the weights past t are zero, it is the average of rows 0 to t.

    That is the whole step. Replace those equal weights with weights the
    model works out for itself, and you have attention.
    """
    B, T, C = x.shape

    weights = torch.tril(torch.ones(T, T))
    weights = weights / weights.sum(dim=1, keepdim=True)

    return weights @ x


def main():
    x = torch.randn(B, T, C)

    print("the weights matrix, five tokens:")
    weights = torch.tril(torch.ones(T, T))
    weights = weights / weights.sum(dim=1, keepdim=True)
    print(weights)
    print()

    print("input, one sequence of five tokens with two numbers each:")
    print(x[0])
    print()

    by_loop = average_loop(x)
    by_matmul = average_matmul(x)

    print("averaged with loops:")
    print(by_loop[0])
    print()
    print("averaged with one matrix multiply:")
    print(by_matmul[0])
    print()

    print(f"the two agree: {torch.allclose(by_loop, by_matmul)}")


if __name__ == "__main__":
    sys.exit(main())
