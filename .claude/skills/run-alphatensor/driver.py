"""Runs each of the four AlphaTensor directories headlessly. See SKILL.md.

Usage: python driver.py {algorithms,nonequivalence,recombination,test,
                         benchmark,all}
"""

import argparse
import importlib
import json
import pathlib
import subprocess
import sys
import types

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
PARENT = REPO.parent  # `import alphatensor...` resolves from here.


def _run_notebook(notebook, upload, after_cell=None):
  """Executes a Colab notebook's code cells, "uploading" the file `upload`."""
  colab = types.ModuleType('google.colab')
  colab.files = types.SimpleNamespace(upload=lambda: {str(upload): b''})
  try:
    google = importlib.import_module('google')
  except ImportError:
    google = sys.modules['google'] = types.ModuleType('google')
  google.colab = sys.modules['google.colab'] = colab

  namespace = {'__name__': '__main__'}
  cells = json.loads((REPO / notebook).read_text())['cells']
  for index, cell in enumerate(cells):
    if cell['cell_type'] != 'code':
      continue
    code = compile(''.join(cell['source']), f'{notebook}[cell {index}]', 'exec')
    exec(code, namespace)  # pylint: disable=exec-used
    if after_cell:
      after_cell(namespace)
  return namespace


def algorithms(_):
  """Runs the notebook, then verifies every factorization in both files."""
  for field in ('r', 'f2'):
    path = REPO / 'algorithms' / f'factorizations_{field}.npz'
    print(f'--- notebook with {path.name}')
    ns = _run_notebook('algorithms/explore_factorizations.ipynb', path)
    failed = []
    for key, (u, v, w) in ns['factorizations'].items():
      sizes = [int(s) for s in key.split(',')]
      tensor = ns['get_mamu_tensor_rectangular'](*sizes)
      product = np.einsum('ir,jr,kr->ijk', u, v, w)
      if field == 'f2':
        product = np.mod(product, 2)
      if not np.array_equal(tensor, product):
        failed.append(key)
    total = len(ns['factorizations'])
    print(f'{path.name}: {total - len(failed)}/{total} factorizations verified')
    if failed:
      sys.exit(f'FAIL: wrong factorizations for {failed}')


def nonequivalence(args):
  """Runs the notebook; every factorization must have distinct invariants."""
  def truncate(ns):
    if args.limit and 'factorizations' in ns:
      ns['factorizations'] = ns['factorizations'][:args.limit]

  path = REPO / 'nonequivalence' / 'alphatensor_14236_factorizations.npz'
  ns = _run_notebook(
      'nonequivalence/inspect_factorizations_notebook.ipynb', path, truncate)
  total, unique = len(ns['invariants']), len(set(ns['invariants']))
  print(f'{unique}/{total} factorizations are provably nonequivalent')
  if unique != total:
    sys.exit('FAIL: some invariants collide')


def _module(name):
  """Runs `python -m alphatensor.<name>` from the parent of the repo."""
  print(f'--- python -m alphatensor.{name}', flush=True)
  subprocess.run([sys.executable, '-m', f'alphatensor.{name}'],
                 cwd=PARENT, check=True)


def recombination(_):
  """Runs the example, which asserts that it finds rank 255."""
  _module('recombination.example')


def test(_):
  """Runs both unit test modules."""
  _module('benchmarking.test_correctness')
  _module('recombination.recombination_test')


def benchmark(args):
  """Times the factorized algorithms against `jnp.dot` on this machine.

  `run_gpu_benchmark.py` insists on a V100, so this calls the same `utils`
  functions directly. Off a V100 the numbers only show that the code runs.

  Args:
    args: Parsed command line, with `size`, `trials` and `average`.
  """
  sys.path.insert(0, str(PARENT))
  from alphatensor.benchmarking import factorizations  # pylint: disable=g-import-not-at-top
  from alphatensor.benchmarking import utils  # pylint: disable=g-import-not-at-top

  dims = (args.size,) * 3
  timing = {'num_trials': args.trials, 'average': args.average}
  dot = utils.benchmark_jnp_dot(dims, **timing)
  print(f'{args.size}x{args.size}: jnp.dot {np.median(dot) * 1000:.1f} ms')
  for name, factorization in [
      ('Strassen^2', factorizations.get_4x4x4_strassen_squared()),
      ('AlphaTensor GPU', factorizations.get_4x4x4_alphatensor_gpu()),
      ('AlphaTensor TPU', factorizations.get_4x4x4_alphatensor_tpu()),
  ]:
    times = utils.benchmark_factorized_algorithm(factorization, dims, **timing)
    speedup = 100 * np.median(dot / times) - 100
    print(f'{name}: {np.median(times) * 1000:.1f} ms '
          f'({speedup:+.1f}% vs jnp.dot)')


def run_all(args):
  """Quick pass over all four directories."""
  algorithms(args)
  args.limit = args.limit or 500
  nonequivalence(args)
  recombination(args)
  test(args)
  benchmark(args)


def main():
  commands = {
      'algorithms': algorithms,
      'nonequivalence': nonequivalence,
      'recombination': recombination,
      'test': test,
      'benchmark': benchmark,
      'all': run_all,
  }
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('command', choices=commands)
  parser.add_argument('--limit', type=int, default=0,
                      help='nonequivalence: only the first N (0 = all 14236)')
  parser.add_argument('--size', type=int, default=1024,
                      help='benchmark: matrix side, a multiple of 4')
  parser.add_argument('--trials', type=int, default=3)
  parser.add_argument('--average', type=int, default=5,
                      help='benchmark: multiplications per timing')
  args = parser.parse_args()
  if REPO.name != 'alphatensor':
    sys.exit(f'The checkout must be a directory named "alphatensor": {REPO}')
  commands[args.command](args)


if __name__ == '__main__':
  main()
