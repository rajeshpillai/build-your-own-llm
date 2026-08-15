#!/usr/bin/env python3
"""Growing and shrinking: exponentials and logarithms.

Two lectures from now, softmax raises e to a power. The lecture after that
takes a logarithm and calls it the loss. Both are ordinary functions and
neither is hard, but meeting them inside something else is how they end up
feeling like magic.

So they get their own file, with nothing else in it.
"""

import math
import sys


def main():
    print("e is a number, about 2.718.")
    print(f"  e = {math.e:.6f}")
    print()
    print("raising e to a power is what 'exponential' means here.")
    print()

    print(f"{'x':>8}{'e to the x':>16}")
    for x in (-3, -1, 0, 1, 2, 5):
        print(f"{x:>8}{math.exp(x):>16.4f}")
    print()

    print("read three things off that table.")
    print("  e to the 0 is 1")
    print("  a negative power gives an answer between 0 and 1, never below")
    print("  the answers grow fast, and they are always positive")
    print()
    print("that last point is why softmax uses it. Scores can be negative,")
    print("and probabilities cannot. Exponentiating fixes that in one step.")
    print()

    print("a logarithm undoes it. 'What power was e raised to?'")
    print()

    print(f"{'x':>12}{'log of x':>14}")
    for x in (0.05, 0.25, 0.5, 1.0, 2.718281828, 10.0):
        print(f"{x:>12}{math.log(x):>14.4f}")
    print()

    print("read three things off this one too.")
    print("  the log of 1 is 0")
    print("  the log of anything below 1 is negative")
    print("  the log of 0 is not a number at all, it runs off to minus")
    print("    infinity, which is why loss code never takes a raw log of a")
    print("    probability that could be zero")
    print()

    print("they undo each other, which is the whole relationship:")
    for x in (0.3, 2.0, 7.5):
        print(f"  log of (e to the {x}) = {math.log(math.exp(x)):.4f}")
    print()

    print("one property matters more than the rest.")
    print("a logarithm turns multiplying into adding.")
    print()

    a, b = 8.0, 32.0
    print(f"  log of ({a} times {b})   = {math.log(a * b):.6f}")
    print(f"  log of {a} plus log of {b} = "
          f"{math.log(a) + math.log(b):.6f}")
    print()

    print("that is why a loss is built out of logarithms.")
    print()
    print("the chance of a whole story is every token's chance multiplied")
    print("together. Say a story is 300 tokens and the model gives each one")
    print("a probability of about 0.05, which is a reasonable model.")
    print()

    p, n = 0.05, 300

    product = 1.0
    for _ in range(n):
        product *= p

    total_log = n * math.log(p)

    print(f"  multiplied out, the story's probability is {product}")
    print(f"  in logs it is {n} times log of {p}, which is {total_log:.2f}")
    print()
    print("The first number underflowed. A float cannot hold anything")
    print("smaller than about 1 followed by 308 zeros after the point, and")
    print("this needed 390. The information is not small, it is gone.")
    print()
    print("The second number is fine, and it is the same fact.")
    print()
    print("That is the real reason a loss is a sum of logarithms. It is not")
    print("a mathematical flourish. It is the only version that survives.")


if __name__ == "__main__":
    sys.exit(main())
