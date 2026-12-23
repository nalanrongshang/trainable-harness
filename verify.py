"""Offline verification in a disposable tree. No provider credentials needed."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def verify():
    import numpy as np
    if not __debug__:
        raise RuntimeError("Assertions are required. Disable -O.")
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, file = line.split('  ', 1)
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed release file: {file}')
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name in ('H0', 'HarnessStudio'):
            shutil.copytree(ROOT / name, directory / name,
                            ignore=shutil.ignore_patterns('__pycache__', 'node_modules', '.venv'))
        env = dict(os.environ, LOCALAPPDATA=tmp, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
        for key in ('OPENAI_API_KEY', 'PYTHONOPTIMIZE', 'HARNESS_ALLOW_ONLINE', 'PYTHONPATH'):
            env.pop(key, None)

        def run(folder, *args):
            print(folder, *args, flush=True)
            result = subprocess.run([sys.executable, '-X', 'utf8', *args], cwd=directory / folder,
                                    env=env, stdout=subprocess.PIPE, encoding='utf-8', timeout=240)
            if result.returncode:
                print(result.stdout[-1200:])
                result.check_returncode()

        for stage in ('main', 'B11', 'B12', 'B13'):
            run('H0/' + stage, '-m', 'unittest', 'discover')
        run('H0/B13', 'demo.py')
        run('HarnessStudio', 'check_api.py')
        run('HarnessStudio', 'b14/verify.py')
        run('HarnessStudio', 'b15/audit.py')
        run('HarnessStudio', 'b16/check.py')
        run('HarnessStudio', 'b16/experiment.py')

        def read(base, file):
            return json.loads((base / 'HarnessStudio' / file).read_text(encoding='utf-8'))

        for file in ('b15/summary.json', 'b15/audit.json', 'b16/results.json', 'b16/online/summary.json'):
            assert read(ROOT, file) == read(directory, file), file
        for key in ('weights', 'bias', 'head'):
            relative = 'HarnessStudio/b16/candidate.npz'
            with np.load(ROOT / relative) as original, np.load(directory / relative) as refit:
                np.testing.assert_allclose(original[key], refit[key], rtol=1e-8, atol=1e-8)
        print('Verified: offline tests, saved responses, B15/B16 refits and local rollouts.')


if __name__ == '__main__':
    verify()
