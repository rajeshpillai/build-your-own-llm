#!/usr/bin/env python3
"""Tensors, and the three letters that run through the whole model.

A tensor is an array of numbers with a shape. That is all. A shape of
(2, 3, 4) means two of something, each holding three of something, each
holding four numbers.

In this model the three axes always mean the same three things:

    B   batch     how many sequences we are doing at once
    T   time      how many tokens are in each sequence
    C   channels  how many numbers we carry per token

Every shape in model.py is some arrangement of those. Almost every bug is a
shape that is not the one you thought. So it is worth ten minutes here.
"""

import sys

import torch


def main():
    torch.manual_seed(1337)

    B, T, C = 2, 5, 4
    x = torch.randn(B, T, C)

    print(f"x has shape {tuple(x.shape)}")
    print(f"  {B} sequences, {T} tokens each, {C} numbers a token")
    print(f"  that is {x.numel()} numbers in total")
    print()

    print("x[0] is the first sequence, shape", tuple(x[0].shape))
    print(x[0].round(decimals=2))
    print()

    print("x[0, 2] is the third token of it, shape", tuple(x[0, 2].shape))
    print(x[0, 2].round(decimals=2))
    print()

    print("x[:, :, 0] is channel zero of every token, shape",
          tuple(x[:, :, 0].shape))
    print(x[:, :, 0].round(decimals=2))
    print()

    # The reshape that cross entropy needs.
    flat = x.view(B * T, C)
    print(f"x.view({B * T}, {C}) gives shape {tuple(flat.shape)}")
    print("  the batch and time axes are folded into one")
    print("  ten predictions in a row, instead of two rows of five")
    print()

    # The transpose that attention needs.
    swapped = x.transpose(-2, -1)
    print(f"x.transpose(-2, -1) gives shape {tuple(swapped.shape)}")
    print("  the last two axes swap, so time and channels change places")
    print("  this is what lets queries multiply against keys")
    print()

    print("view and transpose both keep every number. They change how the")
    print("numbers are addressed, not what they are:")
    print(f"  before {x.numel()} numbers, after {swapped.numel()} numbers")
    print(f"  the sum is unchanged: {x.sum().item():.4f} "
          f"and {swapped.sum().item():.4f}")


if __name__ == "__main__":
    sys.exit(main())
