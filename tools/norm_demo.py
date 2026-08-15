#!/usr/bin/env python3
"""Layer norm, written out once so it is not a mystery.

Stack a few layers and the numbers flowing through them drift. One layer's
output ends up ten times larger than another's, and training gets slow and
fragile for a reason that has nothing to do with the problem being learned.

Layer norm fixes that at each step. For every token, on its own, take its C
numbers, subtract their mean and divide by their standard deviation. The
result has a mean of zero and a variance of one, whatever came in.

Then two learned numbers per channel, a scale and a shift, let the model undo
that if it turns out to be a bad idea for a particular channel. Without them
layer norm would be something done *to* the model rather than something the
model has a say in.

The model uses nn.LayerNorm, which is this, faster. Writing it once is how
you know that is true.
"""

import sys

import torch
import torch.nn as nn


def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalise each token's channels, then scale and shift.

    x      a tensor of shape B by T by C
    gamma  the learned scale, one number per channel, shape C
    beta   the learned shift, one number per channel, shape C
    eps    a small number added before the square root

    dim=-1 is what makes this a *layer* norm. The mean and the variance are
    taken across the channels of one token, not across the batch. So a
    token's normalisation depends on nothing but itself, which is why this
    works the same during training and during generation.

    keepdim=True leaves the axis in place with size one, so the subtraction
    broadcasts back over all C channels instead of failing.

    eps is not decoration. A token whose channels happen to be identical has
    a variance of zero, and dividing by the square root of zero would end the
    run.
    """
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True, unbiased=False)

    normalised = (x - mean) / torch.sqrt(variance + eps)

    return gamma * normalised + beta


def main():
    torch.manual_seed(1337)

    B, T, C = 2, 4, 8
    x = torch.randn(B, T, C) * 5 + 3      # deliberately off centre

    print(f"input shape  {tuple(x.shape)}, batch by time by channels")
    print(f"input mean   {x.mean().item():.4f}")
    print(f"input std    {x.std().item():.4f}")
    print()

    gamma = torch.ones(C)
    beta = torch.zeros(C)
    ours = layer_norm(x, gamma, beta)

    print("after our layer norm, per token:")
    print(f"  mean of token 0  {ours[0, 0].mean().item():.6f}")
    print(f"  std  of token 0  {ours[0, 0].std(unbiased=False).item():.6f}")
    print(f"  mean of token 7  {ours[1, 3].mean().item():.6f}")
    print(f"  std  of token 7  {ours[1, 3].std(unbiased=False).item():.6f}")
    print()

    theirs = nn.LayerNorm(C)(x)
    print(f"same as nn.LayerNorm: {torch.allclose(ours, theirs, atol=1e-6)}")


if __name__ == "__main__":
    sys.exit(main())
