#!/usr/bin/env python3
"""A gradient, worked out by hand, and then checked against PyTorch.

The rest of this course lets PyTorch work out the gradients. That is a fair
trade, but only once you have seen it done once. Otherwise backward() is a
line you type because the tutorial said to.

So here is the whole thing, on two weights, with numbers that come out
whole.

The model is as small as a model gets:

    prediction = w1 * x + w2

One input, one output, two weights. We score it by squared error:

    loss = (prediction - y) ** 2

With x = 3 and y = 10, and starting at w1 = 2 and w2 = 1:

    prediction = 2 * 3 + 1 = 7
    loss       = (7 - 10) ** 2 = 9

The question a gradient answers is: if I nudge w1 up by a tiny amount, what
happens to the loss? The chain rule takes it in two steps.

    d loss / d prediction = 2 * (prediction - y) = 2 * (7 - 10) = -6

    d prediction / d w1   = x  = 3
    d prediction / d w2   = 1

Multiply along the chain:

    d loss / d w1 = -6 * 3 = -18
    d loss / d w2 = -6 * 1 = -6

A negative gradient means increasing that weight decreases the loss. Both
weights should go up, and w1 should move three times as far as w2, because
its input was three times as large.
"""

import sys

import torch

X = 3.0
Y = 10.0
W1_START = 2.0
W2_START = 1.0


def gradient_by_hand(w1, w2, x=X, y=Y):
    """Work out the loss and both gradients with arithmetic.

    w1  the weight on the input
    w2  the weight that is added on, the bias
    x   the input
    y   the answer we wanted

    Returns the loss, the gradient for w1, and the gradient for w2.

    Nothing in this function knows anything about PyTorch. It is the four
    lines of algebra from the docstring above, typed out.
    """
    prediction = w1 * x + w2
    loss = (prediction - y) ** 2

    d_loss_d_prediction = 2 * (prediction - y)

    d_loss_d_w1 = d_loss_d_prediction * x
    d_loss_d_w2 = d_loss_d_prediction * 1

    return loss, d_loss_d_w1, d_loss_d_w2


def gradient_by_torch(w1_value, w2_value, x=X, y=Y):
    """Get the same three numbers out of PyTorch.

    w1_value  the starting value for w1
    w2_value  the starting value for w2
    x         the input
    y         the answer we wanted

    requires_grad_ is the only new thing here. It tells PyTorch to remember
    every operation done to this tensor, so that when we ask for gradients
    it can walk that record backwards.

    backward() does the walk. Afterwards each tensor's .grad holds the same
    number gradient_by_hand computed.
    """
    w1 = torch.tensor(w1_value).requires_grad_()
    w2 = torch.tensor(w2_value).requires_grad_()

    prediction = w1 * x + w2
    loss = (prediction - y) ** 2

    loss.backward()

    return loss.item(), w1.grad.item(), w2.grad.item()


def main():
    by_hand = gradient_by_hand(W1_START, W2_START)
    by_torch = gradient_by_torch(W1_START, W2_START)

    print(f"x = {X}   y = {Y}   w1 = {W1_START}   w2 = {W2_START}")
    print(f"prediction = w1 * x + w2 = {W1_START * X + W2_START}")
    print()
    print(f"{'':12}{'loss':>10}{'d loss/d w1':>14}{'d loss/d w2':>14}")
    print(f"{'by hand':12}{by_hand[0]:10.4f}{by_hand[1]:14.4f}"
          f"{by_hand[2]:14.4f}")
    print(f"{'backward()':12}{by_torch[0]:10.4f}{by_torch[1]:14.4f}"
          f"{by_torch[2]:14.4f}")
    print()

    assert abs(by_hand[1] - by_torch[1]) < 1e-6, "w1 gradients disagree"
    assert abs(by_hand[2] - by_torch[2]) < 1e-6, "w2 gradients disagree"
    print("they agree")
    print()

    # Now take a few steps and watch the loss fall. Subtract the gradient,
    # because the gradient points the way the loss goes up.
    w1, w2 = W1_START, W2_START
    learning_rate = 0.01

    print("ten steps of gradient descent:")
    for step in range(10):
        loss, g1, g2 = gradient_by_hand(w1, w2)
        print(f"  step {step}  w1 {w1:7.4f}  w2 {w2:7.4f}  loss {loss:8.5f}")
        w1 -= learning_rate * g1
        w2 -= learning_rate * g2


if __name__ == "__main__":
    sys.exit(main())
