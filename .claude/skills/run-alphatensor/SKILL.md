---
name: run-alphatensor
description: Set up, run, test and verify the AlphaTensor code. Use when asked to run alphatensor, run its tests, verify the factorizations, check nonequivalence, run recombination, or benchmark the fast matrix multiplication algorithms.
---

Research code in four independent directories, with no server or UI. Drive all
of them with `.claude/skills/run-alphatensor/driver.py`.

Commands run from the repo root. The checkout must be a directory named
`alphatensor`.

## Setup

Needs `uv`; no apt packages (tested on Ubuntu 24.04).

```bash
pip install uv
uv venv --allow-existing --python 3.10 ~/.venvs/alphatensor
sed 's/+cuda[^ ]*$//' benchmarking/requirements.txt |
  VIRTUAL_ENV=~/.venvs/alphatensor uv pip install \
    -r - -r recombination/requirements.txt \
    -f https://storage.googleapis.com/jax-releases/jax_releases.html
```

## Run (agent path)

```bash
~/.venvs/alphatensor/bin/python .claude/skills/run-alphatensor/driver.py all
```

A non-zero exit means a check failed. Times are on 4 CPU cores.

| command | what it does | time |
|---|---|---|
| `algorithms` | runs the notebook on both `.npz` files, then verifies every factorization (93 in R, 20 in F2) | 30 s |
| `nonequivalence` | runs the notebook on all 14236; `--limit 500` for a smoke test | 6 min / 10 s |
| `recombination` | runs the example, which asserts rank 255 | 20 s |
| `test` | both unittest modules (3 + 1 tests) | 20 s |
| `benchmark` | times Strassen² and both AlphaTensor algorithms; `--size`, `--trials`, `--average` | 20 s |
| `all` | everything above, with nonequivalence limited to 500 | 2 min |

## Direct invocation

To call one function, import it from the parent of the repo:

```bash
cd .. && ~/.venvs/alphatensor/bin/python -c "
from alphatensor.recombination import example, recombination
factors = example.get_3x3x3_factorization()
print(recombination.recombine((10, 4, 9), factors)['rank'])"  # -> 255
```

## Test

```bash
~/.venvs/alphatensor/bin/python .claude/skills/run-alphatensor/driver.py test
```

## Run (human path)

The README's `python3 -m alphatensor.<directory>.<module>` from the parent
directory. The notebooks open in Colab and ask you to upload an `.npz` file.

## Gotchas

- **The pins are from 2022.** Use Python 3.10, as above.
- **`jaxlib==0.3.15` is gone from PyPI.** The `-f` index is required. The `sed`
  drops the `+cuda11.cudnn82` tag, which selects the CPU build.
- **There is no packaging or `__init__.py`.** `python -m alphatensor...` works
  only from the parent directory; from the repo root it fails with
  `ModuleNotFoundError: No module named 'alphatensor'`.
- **`run_gpu_benchmark.py` needs a V100 and `sudo nvidia-smi`** and elsewhere
  dies with `FileNotFoundError: ... 'nvidia-smi'`. Use `driver.py benchmark`.
  On CPU the fast algorithms come out *slower* than `jnp.dot` (45 to 70% at
  size 1024, varying between runs), which says nothing about the paper's GPU
  speedup.
- **`Unable to initialize backend 'cuda'` (and `tpu`, `rocm`) log lines are
  normal** on CPU. Look for the final `OK`.
- **The notebooks import `google.colab`**, which exists only in Colab. The
  driver stubs `files.upload()` to return the local `.npz`.
