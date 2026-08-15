#!/usr/bin/env python3
"""Why stacking straight lines gets you a straight line.

The block we are about to build has a feed-forward network in it, and that
network has a ReLU in the middle. It would be easy to say "and we add a
non-linearity" and move on. It is worth two minutes instead, because it
answers a bigger question: why does stacking layers buy anything at all?

Here is the problem. A Linear layer multiplies by a matrix. Put two of them
back to back and the whole thing is one multiply by one matrix, and we can
work out exactly which one. So two layers did the work of one, at twice the
cost.

Put almost any bend between them and that stops being true. This file shows
both halves.
"""

import sys

import torch
import torch.nn as nn


def relu(x):
    """Keep the positives, flatten the negatives to zero.

    x  a tensor

    That is the whole function. It is the simplest bend anybody found that
    works, and it is what the feed-forward network uses.

    torch.clamp with a minimum of zero says exactly the same thing as
    torch.maximum against a zero tensor, and it reads better.
    """
    return torch.clamp(x, min=0.0)


def main():
    torch.manual_seed(1337)

    n_in, n_mid, n_out = 4, 8, 3

    first = nn.Linear(n_in, n_mid, bias=False)
    second = nn.Linear(n_mid, n_out, bias=False)

    x = torch.randn(5, n_in)

    print("two Linear layers, back to back, with nothing in between.")
    print(f"  input shape {tuple(x.shape)}, five rows of {n_in} numbers")
    print(f"  first layer takes {n_in} in and gives {n_mid} out")
    print(f"  second layer takes {n_mid} in and gives {n_out} out")
    print()

    stacked = second(first(x))

    # The two weight matrices collapsed into one. A Linear layer computes
    # x times W transposed, so two of them is x times W1 transposed times W2
    # transposed, and that middle part is a single matrix we can compute once.
    collapsed = first.weight.T @ second.weight.T
    single = x @ collapsed

    print(f"  the two layers together give shape {tuple(stacked.shape)}")
    print(f"  one matrix of shape {tuple(collapsed.shape)} gives the same")
    print()
    def row(t):
        return "  ".join(f"{v:8.4f}" for v in t.detach())

    print("first row from the two layers:")
    print(f"  {row(stacked[0])}")
    print("first row from the single matrix:")
    print(f"  {row(single[0])}")
    print()
    print(f"  identical: {torch.allclose(stacked, single, atol=1e-5)}")
    print()

    print("So the second layer added nothing. Depth without a bend is not")
    print("depth, it is one layer written out twice.")
    print()

    print("now put a ReLU between them.")
    print()

    bent = second(relu(first(x)))

    print("first row with the ReLU in the middle:")
    print(f"  {row(bent[0])}")
    print("first row from the single matrix, unchanged:")
    print(f"  {row(single[0])}")
    print()
    print(f"  identical: {torch.allclose(bent, single, atol=1e-5)}")
    print()

    print("No single matrix can do that, and that is the point.")
    print()

    print("what the ReLU is doing, on a handful of numbers:")
    probe = torch.tensor([-3.0, -0.5, 0.0, 0.5, 3.0])
    print(f"  in   {probe.tolist()}")
    print(f"  out  {relu(probe).tolist()}")
    print()
    print("Negatives become zero and positives pass through. One bend, at")
    print("zero. That bend is the whole reason a stack of layers can learn")
    print("something a single layer cannot.")


if __name__ == "__main__":
    sys.exit(main())
