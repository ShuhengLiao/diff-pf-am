"""Preserve seed 2 and generate four additional native Neper realizations."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neper', type=Path, required=True)
    parser.add_argument('--seed2', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.seed2, args.output/'seed2.tesr')
    commands = {}
    for seed in range(3, 7):
        command = [str(args.neper), '-T', '-n', '12000', '-id', str(seed),
                   '-regularization', '0', '-domain', 'cube(0.6,0.2,0.1)',
                   '-dim', '3', '-format', 'tesr', '-tesrsize', '300:100:50',
                   '-tesrformat', 'ascii', '-o', str(args.output/f'seed{seed}')]
        subprocess.run(command, check=True)
        commands[str(seed)] = command
    (args.output/'generation.json').write_text(json.dumps(dict(
        preserved_seed2=str(args.seed2), commands=commands), indent=2)+'\n')


if __name__ == '__main__':
    main()
