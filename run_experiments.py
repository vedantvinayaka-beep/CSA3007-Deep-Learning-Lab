import argparse, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
NAMES = ['01_mnist', '02_sms_spam', '03_house_prices', '04_iris', '05_hyperparameters']
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--experiments', nargs='+', type=int, choices=range(1, 6), default=list(range(1, 6)))
    for i in p.parse_args().experiments:
        folder = ROOT / 'experiments' / NAMES[i - 1]
        print('Running', folder.name, flush=True)
        with (folder / 'outputs' / 'execution.log').open('w', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', str(folder / 'run.py')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise SystemExit(f'Experiment {i} failed')
