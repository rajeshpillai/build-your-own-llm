#!/usr/bin/env bash
#
# Everything that has to be true before a lecture is recorded.
#
#   ./verify.sh          run the checks
#   ./verify.sh --full   also train the tokenizer and a short model run
#
set -euo pipefail

cd "$(dirname "$0")"

PY="${PY:-python3}"

# PyTorch prints a warning on import when NumPy is missing. NumPy is missing
# on purpose: this course promised one dependency. The warning is cosmetic
# and it is noise in a recorded terminal, so it is silenced here and nowhere
# else.
export PYTHONWARNINGS=ignore

echo "=== the one dependency ==="
$PY - <<'EOF'
import importlib.util
import torch

print(f"torch  {torch.__version__}")

for forbidden in ("numpy", "transformers", "tokenizers", "datasets", "tqdm"):
    if importlib.util.find_spec(forbidden) is not None:
        print(f"  note: {forbidden} is installed. quill never imports it.")
EOF

echo
echo "=== nothing but torch is imported ==="
if grep -rnE "^\s*(import|from)\s+(numpy|transformers|tokenizers|datasets|tqdm|matplotlib)" \
     quill tools main.py download.py tests 2>/dev/null; then
  echo "FAIL: a forbidden import is in the source"
  exit 1
fi
echo "ok"

echo
echo "=== no line is over 84 characters ==="
# The deck shows one source file at a time and does not wrap. A line past
# the edge of the pane is simply not on screen.
if awk 'length > 84 { print FILENAME ":" FNR ": " length " chars"; bad=1 }
        END { exit bad }' \
     $(find quill tools tests -name '*.py') main.py download.py; then
  echo "ok"
else
  echo "FAIL: a line would run off the side of the deck"
  exit 1
fi

echo
echo "=== checks ==="
$PY tests/run.py

if [[ "${1:-}" == "--full" ]]; then
  echo
  echo "=== the dataset slice ==="
  $PY download.py

  echo
  echo "=== tokenizer ==="
  $PY main.py tokenizer

  echo
  echo "=== a short training run ==="
  $PY main.py tokens
  $PY main.py train --steps 200 --eval-every 100
fi

echo
echo "all good"
