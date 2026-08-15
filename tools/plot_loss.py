#!/usr/bin/env python3
"""Draw a loss curve in the terminal.

There is no matplotlib in this course, and that is not an oversight. Adding
it would double the install for one picture, and the picture is a line going
down. Characters draw that adequately.

Reading a loss curve is a skill worth having, so the drawing is deliberately
plain: the training loss and the validation loss on the same axes, so you can
see the moment they stop moving together.
"""

import sys

# Eight block characters, from an eighth of a cell to a full one.
BLOCKS = " ▁▂▃▄▅▆▇█"


def plot(history, height=12, width=60):
    """Draw the loss curves as text.

    history  a list of (step, train loss, val loss)
    height   how many rows tall the chart is
    width    how many columns wide

    Returns the chart as a string.

    Both curves share one scale, which is the point. Drawing them on separate
    axes would hide the gap between them, and the gap is the thing you are
    looking for.
    """
    if not history:
        return "(no history)"

    steps = [h[0] for h in history]
    train = [h[1] for h in history]
    val = [h[2] for h in history]

    low = min(min(train), min(val))
    high = max(max(train), max(val))
    span = max(high - low, 1e-9)

    lines = []
    for row in range(height):
        # Row 0 is the top of the chart, so the highest loss.
        top = high - span * row / height
        bottom = high - span * (row + 1) / height

        cells = []
        for i in range(len(history)):
            def here(value):
                # The top row has to include the highest value and the
                # bottom row the lowest, or the two extremes of the curve
                # are the only points that never get drawn.
                if row == 0 and value >= top:
                    return True
                if row == height - 1 and value <= bottom:
                    return True
                return bottom <= value < top

            has_train, has_val = here(train[i]), here(val[i])

            # When both land in the same cell they are drawn as one mark
            # rather than one overwriting the other. That case is not a
            # drawing problem, it is the result: the two losses are so close
            # that the chart cannot separate them. Hiding it behind whichever
            # character happened to be written last would be a lie.
            if has_train and has_val:
                cells.append("#")
            elif has_train:
                cells.append("t")
            elif has_val:
                cells.append("v")
            else:
                cells.append(" ")

        lines.append(f"{top:6.3f} |" + "".join(cells))

    lines.append(" " * 7 + "+" + "-" * len(history))
    lines.append(" " * 8 + f"step {steps[0]}"
                 + " " * max(1, len(history) - 12)
                 + f"step {steps[-1]}")
    lines.append("")
    lines.append("        t = training    v = validation    "
                 "# = both, too close to separate")

    return "\n".join(lines)


def table(history):
    """Print the same numbers as a table.

    history  a list of (step, train loss, val loss)

    The gap column is the one to watch. While it stays flat the model is
    learning the language. Once it starts growing the model is learning the
    training set.
    """
    lines = [f"{'step':>7}{'train':>10}{'val':>10}{'gap':>9}"]
    for step, train_loss, val_loss in history:
        gap = val_loss - train_loss
        lines.append(f"{step:>7}{train_loss:>10.4f}{val_loss:>10.4f}"
                     f"{gap:>9.4f}")
    return "\n".join(lines)


def main():
    # A made up curve, so this file can be run on its own.
    history = [(i * 250, 7.0 * 0.75 ** (i * 0.6) + 1.5,
                7.0 * 0.75 ** (i * 0.55) + 1.6) for i in range(13)]
    print(table(history))
    print()
    print(plot(history))


if __name__ == "__main__":
    sys.exit(main())
