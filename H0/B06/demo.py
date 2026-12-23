from pathlib import Path
from tempfile import TemporaryDirectory
from pipeline import trial, Baseline
from recover import Controller
from replicate import Adaptive


if __name__ == '__main__':
    print('Recovery after simulated lost receipts. Costs are synthetic units.')
    for name, controller in [('inspect', Baseline('inspect')), ('adaptive', Adaptive()), ('B06', Controller())]:
        with TemporaryDirectory() as folder:
            result = trial(controller, Path(folder))
        print(name, 'verified pipelines:', result['verified'], 'calls:', result['calls'], 'cost:', result['cost'])
