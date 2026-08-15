#!/usr/bin/env python3
"""Download the slice of TinyStories that this course trains on.

The full file is about 2.2 gigabytes. We do not need all of it, and asking
every viewer to download 2.2 gigabytes to train a 2 million parameter model
would be rude.

So we ask for the first 60 megabytes and nothing else. HTTP lets you do that
with a Range header, and the server sends only those bytes.

Taking the *first* 60 megabytes matters more than it looks. It is the same
60 megabytes on every machine and on every run, so your loss curve and the
one in the video are comparable. A random sample would not be.

TinyStories is published by Ronen Eldan under CDLA-Sharing-1.0. We download
it. We never copy it into this repository.
"""

import sys
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories"
    "/resolve/main/TinyStoriesV2-GPT4-train.txt"
)

# 60 megabytes. Large enough that the model sees millions of tokens,
# small enough to download over a normal connection in a minute or two.
SLICE_BYTES = 60 * 1024 * 1024

# Every story in the file ends with this marker on its own line.
END_OF_TEXT = "<|endoftext|>"

DATA_DIR = Path(__file__).parent / "data"
SLICE_PATH = DATA_DIR / "tinystories-60mb.txt"


def fetch_slice(url=URL, n_bytes=SLICE_BYTES):
    """Fetch the first n_bytes of url and return them as text.

    url      the file to read from
    n_bytes  how many bytes to ask for, counting from the start

    The Range header is where the work happens. "bytes=0-62914559" asks for
    byte zero up to and including byte 62,914,559, and the server answers
    with 206 Partial Content instead of the whole file.

    We cut the result back to the last complete story. A story chopped in
    half at the 60 megabyte mark would teach the model to stop mid-sentence.
    """
    request = urllib.request.Request(url)
    request.add_header("Range", f"bytes=0-{n_bytes - 1}")

    with urllib.request.urlopen(request) as response:
        raw = response.read()

    text = raw.decode("utf-8", errors="ignore")

    last_story_end = text.rfind(END_OF_TEXT)
    if last_story_end == -1:
        raise RuntimeError("no story boundary found; is the file the one we think?")

    return text[: last_story_end + len(END_OF_TEXT)] + "\n"


def main():
    DATA_DIR.mkdir(exist_ok=True)

    if SLICE_PATH.exists():
        print(f"already have {SLICE_PATH} ({SLICE_PATH.stat().st_size:,} bytes)")
        return

    print(f"asking for the first {SLICE_BYTES:,} bytes of TinyStories...")
    text = fetch_slice()

    SLICE_PATH.write_text(text, encoding="utf-8")

    stories = text.count(END_OF_TEXT)
    print(f"wrote {SLICE_PATH}")
    print(f"  bytes   {len(text.encode('utf-8')):,}")
    print(f"  stories {stories:,}")


if __name__ == "__main__":
    sys.exit(main())
