"""Collect the terminal Sketch V4 run's lightweight artifacts only."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    root = manifest['remote_root']
    ssh = manifest['ssh']
    exit_result = subprocess.run(ssh + ['cat ' + shlex.quote(root + '/logs/run.exit')],
                                 capture_output=True, text=True)
    if exit_result.returncode:
        print('No terminal exit; leave the running job unchanged.')
        return
    exit_code = int(exit_result.stdout.strip())
    destinations = {'logs/run.log': 'logs/run.log', 'logs/run.exit': 'logs/run.exit',
                    'output/figures': 'figures', 'output/checkpoints': 'numpy/checkpoints',
                    'baseline/sketch_target_v4_full_domain_101x521.png': 'figures/target_v4.png',
                    'baseline/sketch_target_v4_full_domain_101x521.npz': 'numpy/target_v4.npz'}
    for name in ('evaluations.csv', 'models.csv', 'summary.json', 'config.json',
                 'tao_config.json', 'normalization.json', 'progress.json', 'complete.json'):
        destinations['output/' + name] = 'reports/' + name
    checks = ' '.join(shlex.quote(p) for p in destinations)
    command = ('cd ' + shlex.quote(root) + '; for p in ' + checks
               + '; do test ! -e "$p" || printf "%s\\n" "$p"; done')
    available = subprocess.check_output(ssh + [command], text=True).splitlines()
    assert all(p in destinations for p in available)
    command = 'tar -czf - -C ' + shlex.quote(root) + ' ' + ' '.join(map(shlex.quote, available))
    local = Path(manifest['local_dir'])
    process = subprocess.Popen(ssh + [command], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=process.stdout, mode='r|gz') as archive:
        for member in archive:
            source = member.name.rstrip('/')
            prefix = next((p for p in available if source == p or source.startswith(p + '/')), None)
            if prefix is None:
                raise ValueError('Unexpected archive member: ' + source)
            if not (member.isfile() or member.isdir()):
                raise ValueError('Only ordinary artifact files/directories may be collected')
            member.name = destinations[prefix] + source[len(prefix):]
            archive.extract(member, path=local, filter='data')
    if process.wait():
        raise RuntimeError('Artifact transfer failed')
    summary_path = local/'reports/summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    manifest.update(status='finished' if exit_code == 0 else 'failed', exit_code=exit_code,
                    artifacts_collected=True, stop_reason=summary.get('stop_reason'),
                    best_update=summary.get('best_update'))
    args.manifest.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(exit_code=exit_code, local_dir=str(local),
                         summary=summary), indent=2))


if __name__ == '__main__':
    main()
