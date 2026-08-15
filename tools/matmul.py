#!/usr/bin/env python3
"""The dot product, and multiplying matrices.

Almost everything from here on is a matrix multiply. The average over earlier
tokens is one. Queries against keys is one. Every Linear layer is one. The
final scores over the vocabulary are one.

So it is worth half a lecture on what it actually does, before it turns up in
code that is also doing something else.

It is built out of one small thing, which comes first.
"""

import sys

import torch


def dot(a, b):
    """Multiply two lists position by position, and add up the results.

    a  a list of numbers
    b  a list of the same length

    That is the dot product, and it is a measure of agreement.

    If a and b are large in the same places, the products are large and the
    total is large. If one is large where the other is small, the products
    stay small. If one is positive where the other is negative, the total is
    pulled down.

    This is the reason attention works at all. A query and a key are two lists
    of numbers, and their dot product is one number saying how much they agree.
    """
    return sum(x * y for x, y in zip(a, b))


def matmul(A, B):
    """Multiply two matrices, by hand.

    A  a list of rows
    B  a list of rows

    The rule is short: the cell at row i, column j of the answer is the dot
    product of row i of A with column j of B.

    So the width of A has to match the height of B, because those two are what
    get paired up in the dot product. Nothing else has to match, and the answer
    comes out with the height of A and the width of B.
    """
    rows_a, cols_a = len(A), len(A[0])
    rows_b, cols_b = len(B), len(B[0])

    if cols_a != rows_b:
        raise ValueError(f"cannot multiply {rows_a} by {cols_a} "
                         f"with {rows_b} by {cols_b}")

    out = []
    for i in range(rows_a):
        row = []
        for j in range(cols_b):
            column_j = [B[k][j] for k in range(rows_b)]
            row.append(dot(A[i], column_j))
        out.append(row)

    return out


def main():
    print("first, the dot product. two lists, one number out.")
    print()

    pairs = [
        ([1, 2, 3], [1, 2, 3], "identical, so they agree completely"),
        ([1, 2, 3], [3, 2, 1], "large where the other is small"),
        ([1, 2, 3], [-1, -2, -3], "opposite, so the total goes negative"),
        ([1, 0, 0], [0, 1, 0], "no overlap at all"),
    ]
    for a, b, why in pairs:
        print(f"  {str(a):>14} . {str(b):<14} = {dot(a, b):>5}   {why}")

    print()
    print("now a full multiply, worked one cell at a time.")
    print()

    A = [[1, 2, 3],
         [4, 5, 6]]
    B = [[7, 8],
         [9, 10],
         [11, 12]]

    print(f"  A is {len(A)} by {len(A[0])}:   {A}")
    print(f"  B is {len(B)} by {len(B[0])}:   {B}")
    print()

    for i in range(len(A)):
        for j in range(len(B[0])):
            column = [B[k][j] for k in range(len(B))]
            print(f"  row {i} of A, {A[i]}, against column {j} of B, "
                  f"{column}  ->  {dot(A[i], column)}")

    answer = matmul(A, B)
    print()
    print(f"  the answer is {len(answer)} by {len(answer[0])}:   {answer}")
    print()

    print("torch agrees:")
    print(torch.tensor(A) @ torch.tensor(B))
    print()

    print("the shape rule, which is where the bugs live:")
    print("  a by b, times b by c, gives a by c")
    print("  the two b's have to match, and they vanish from the answer")
    print()

    try:
        matmul(A, A)
    except ValueError as e:
        print(f"  so this is refused: {e}")

    print()
    print("one more thing, because attention depends on it.")
    print("a matrix multiply is many dot products at once, arranged so that")
    print("every row of the first meets every column of the second.")
    print()
    print("that is exactly what attention needs: every token's query against")
    print("every token's key, all in one operation.")


if __name__ == "__main__":
    sys.exit(main())
