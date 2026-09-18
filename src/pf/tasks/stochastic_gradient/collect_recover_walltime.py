"""Collect lightweight BO/GA artifacts and plot the historical comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--figure-dir', type=Path, required=True)
    args = parser.parse_args()
    record = json.loads((args.collection / 'reports/submission.json').read_text())
    command = [sys.executable, str(Path(__file__).with_name('plot_recover_walltime.py')),
               '--history', str(args.history), '--output', str(args.figure_dir)]
    for job in record['jobs']:
        local = args.collection / job['method']
        local.mkdir(exist_ok=True)
        transport = job.get('ssh_command', 'ssh')
        for relative in ('logs', 'output'):
            subprocess.run(['rsync', '-a', '--partial', '-e', transport,
                            '--exclude=output/numpy/morphology/',
                            f"{job['host']}:{job['remote_root']}/{relative}", str(local) + '/'], check=True)
        if (local / 'output/evaluations.csv').exists():
            command.extend(['--run', str(local / 'output')])
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
