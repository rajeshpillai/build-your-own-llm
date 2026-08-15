# quill

A small language model, written from scratch in Python.

This is the code for the course **Build Your Own LLM**. A tokenizer, attention,
a transformer, a training loop and a sampler — about 900 lines, all of it
written on screen during the course.

It trains on a laptop. There is no GPU anywhere in this repository.

Real output from the trained model. Same seed, same story, every time:

```
$ python main.py sample --seed 1337

Once upon a time, in a big forest, there was a big red house. In the house
lived a little bird, a pretty bird. The bird loved to fly. The bird liked to
fly and play all day.
One day, the bird saw a tiny bird on the ground. The bird had a big ant on
it. The bird was scared at first, but then it slipped on the branch. The
bird flew away and the bird was scared.
A kind bird saw the tiny bird and wanted to help. The bird got the big ant
to reach the little bird's wing. The little bird was happy and flew away.
The bird and the little bird became best friends and lived happily together
in the forest.
```

The grammar is real. The sense wanders — read it twice and the birds do not
add up. That is what two million parameters and 43 minutes buys, and the
course says so rather than picking the one lucky sample.

## The one dependency

PyTorch. That is the whole list.

No `transformers`, no `tokenizers`, no `datasets`, no `numpy`, no `tqdm`, no
`matplotlib`. Every piece is written here, and `verify.sh` fails if an import
of any of those ever creeps in.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

The CPU build is a much smaller download than the default, and quill is small
enough that a graphics card would not change your afternoon much.

## Running it

Four commands, in order.

```bash
python download.py           # the dataset slice, about 60 MB
python main.py tokenizer     # learn 1024 tokens from the text
python main.py tokens        # turn the whole slice into token numbers
python main.py train         # train quill, about 43 minutes on 12 CPU cores
```

Then generate:

```bash
python main.py sample --prompt "Once upon a time" --temperature 0.8
```

Every command takes `--seed`. Fix it and you get the same story back, which
is how the numbers quoted in the course can be checked against your own run.

```bash
./verify.sh                  # the checks
./verify.sh --full           # the checks, then a real short training run
```

## What is in here

| | |
|---|---|
| `quill/tokenizer.py` | byte pair encoding, trained from scratch |
| `quill/model.py` | the transformer — heads, blocks, the whole model |
| `quill/data.py` | the token file, the split, and batching |
| `quill/train.py` | the training loop and the loss estimate |
| `quill/sample.py` | generation, temperature and top-k |
| `tools/` | one small runnable file per idea in the course |
| `tests/run.py` | every check, with no test framework |

`tools/` is worth a look on its own. Each file demonstrates one idea and
prints the result, so you can read what attention does rather than take
somebody's word for it.

```bash
python tools/counts.py         # a language model with no learning in it
python tools/by_hand.py        # a gradient worked out by hand
python tools/average_past.py   # attention, with the attention removed
python tools/mask_demo.py      # the mask that hides the future
python tools/scale_demo.py     # why we divide by the square root
```

## The data

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), by
Ronen Eldan — short stories written with a deliberately small vocabulary. A
model of two million parameters trained on it writes readable English, which
is what makes the end of this course worth reaching.

`download.py` asks for the **first 60 megabytes** of the training file and
nothing else, using an HTTP range request. It is the same 60 megabytes on
every machine, so your loss curve and the one in the course are comparable.

TinyStories is licensed **CDLA-Sharing-1.0**. It is downloaded, never copied
into this repository. The MIT licence here covers the code only.

## What this is not

quill is about two million parameters. It writes small stories about children
and animals and it gets things wrong. It is not a chatbot, it has never been
fine-tuned or aligned, and it knows nothing except the stories it was trained
on.

What it does have is every part a real model has, small enough to read in an
afternoon. Once you have written attention out by hand, the papers stop being
opaque.

The last lecture is about what the large models do differently, and about
when reaching for one somebody else trained is the better answer.

## Licence

MIT. See [LICENSE](LICENSE).

---

Built for the course by [Rajesh Pillai](https://www.youtube.com/@unlearninglabs).
