"""Collect finished TAO jobs without transferring large simulation archives."""
import argparse
import json
import shlex
import subprocess
import tarfile
from pathlib import Path


def collect(manifest):
    config = json.loads(manifest.read_text())
    root = Path(config['local_dir'])
    for job in config['jobs']:
        remote = job['remote_root']
        status = subprocess.run(job['ssh']+['cat '+shlex.quote(remote+'/logs/run.exit')],
                                capture_output=True, text=True)
        if status.returncode:
            print(job['task'], 'no terminal exit available; leave state unchanged')
            continue
        exit_code = int(status.stdout.strip())
        candidates = ['logs/run.log', 'logs/run.exit', 'output/evaluations.csv',
            'output/models.csv', 'output/summary.json', 'output/config.json', 'output/tao_config.json',
            'output/normalization.json', 'output/progress.json', 'output/complete.json',
            'output/checkpoints', 'output/figures']
        # Check only this explicit allowlist; never recurse into output/numpy.
        checks = ' '.join(shlex.quote(p) for p in candidates)
        command = 'cd '+shlex.quote(remote)+' && for p in '+checks+'; do test ! -e "$p" || printf "%s\\n" "$p"; done'
        available = subprocess.check_output(job['ssh']+[command], text=True).splitlines()
        assert all(p in candidates for p in available)
        command = 'tar -czf - -C '+shlex.quote(remote)+' '+' '.join(shlex.quote(p) for p in available)
        dest = root/job['task']; dest.mkdir(exist_ok=True)
        process = subprocess.Popen(job['ssh']+[command], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=process.stdout, mode='r|gz') as stream:
            stream.extractall(dest, filter='data')
        if process.wait():
            raise RuntimeError('Result transfer failed: '+job['task'])
        job.update(status='finished' if exit_code == 0 else 'failed', exit_code=exit_code,
                   artifacts_collected=True, local_dir=str(dest))
        print(job['task'], 'collected, exit', exit_code)
    manifest.write_text(json.dumps(config, indent=2))
    if all((root/j['task']/'output/summary.json').exists() for j in config['jobs']):
        from plot_full_domain_tao import compare_suite
        compare_suite(root)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    collect(p.parse_args().manifest)
