#!/usr/bin/env python3
"""What a derivative is.

The next lecture works out a gradient, and a gradient is made of derivatives.
So this file is about derivatives and nothing else. There is no model in it,
no training, and no PyTorch until the very last line.

Here is the whole idea.

Take a curve. Pick a point on it. Pick a second point a little way along.
Draw a line between them, and measure how steep that line is. Rise over run,
which is the same slope you would work out for a road or a roof.

Now move the second point closer. The line changes a little. Closer again, and
it changes less. Keep going and the slope settles on one number.

That number is the derivative. It is the steepness of the curve at that exact
point, and it answers one question: if I nudge x up by a tiny amount, which
way does the answer move, and how fast?
"""

import sys


def curve(x):
    """The curve we are measuring. x squared.

    x  where along the curve to look

    We use x squared because its derivative is famously two x, so every number
    below can be checked against something you can work out in your head.
    """
    return x * x


def slope_between(f, x, gap):
    """The steepness of the straight line between two points on f.

    f    the curve, as a function
    x    where we are measuring
    gap  how far along to put the second point

    Rise over run. The rise is how much f changed, and the run is the gap.
    This is not the derivative yet. It is the derivative of the straight line
    joining two points, which is close to it when the gap is small.
    """
    rise = f(x + gap) - f(x)
    run = gap
    return rise / run


def derivative(f, x, gap=1e-6):
    """The slope of f at x, near enough.

    f    the curve
    x    where we are measuring
    gap  how close the second point gets

    The same calculation with a very small gap. This is what a derivative is,
    and it is also the crudest way to compute one. It is here to show what the
    idea means, not because anybody uses it in anger. A tiny gap runs into the
    limits of floating point, which is one of the reasons real code works out
    derivatives with algebra instead.
    """
    return slope_between(f, x, gap)


def main():
    x = 3.0

    print(f"the curve is x squared, and we are looking at x = {x}")
    print(f"at that point the curve is at {curve(x)}")
    print()

    print("bring the second point closer and watch the slope settle:")
    print(f"{'gap':>12}{'second point':>16}{'slope':>12}")
    for gap in (1.0, 0.5, 0.1, 0.01, 0.001, 0.000001):
        print(f"{gap:>12}{x + gap:>16.6f}"
              f"{slope_between(curve, x, gap):>12.6f}")

    print()
    print(f"it is settling on {2 * x}, which is two times x")
    print()
    print("that is the rule for this curve: the slope of x squared is two x")
    print()

    print("check it at a few places:")
    for point in (1.0, 2.0, 5.0, -4.0):
        print(f"  at x = {point:>5}   measured {derivative(curve, point):>10.4f}"
              f"   two x is {2 * point:>7}")
    print()

    print("read the sign, because it is the part that matters later.")
    print("  at x = 5 the slope is positive, so raising x raises the answer")
    print("  at x = -4 the slope is negative, so raising x lowers the answer")
    print("  at x = 0 the slope is zero, and the curve is flat there")
    print()

    # The same three answers, from PyTorch. This is the bridge into the next
    # lecture: everything above was arithmetic, and the library does it too.
    import torch

    print("the same slopes, from PyTorch:")
    for point in (1.0, 2.0, 5.0, -4.0):
        t = torch.tensor(point).requires_grad_()
        y = t * t
        y.backward()
        print(f"  at x = {point:>5}   backward says {t.grad.item():>10.4f}")


if __name__ == "__main__":
    sys.exit(main())
