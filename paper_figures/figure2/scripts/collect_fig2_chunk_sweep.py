"""Seven production chunk configurations, isolated processes on one physical GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
from fig2_collect_common import write_csv
from fig2_production import (SETTINGS, build_experiment, compare_states, evaluate,
                            gpu_info, load_production, parser, write_json)

CHUNKS = (256, 512, 768, 1024, 1536, 2048, 3072)


def external_pids(uuid):
    output = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'], text=True)
    return [int(line.split(',')[1]) for line in output.splitlines()
            if line.split(',')[0].strip() == uuid and int(line.split(',')[1]) != os.getpid()]


def worker(args):
    gpu = gpu_info(args.gpu)
    record = dict(chunk_size=args.chunk, level=3, inner_steps=32,
                  chunks_per_block=args.chunk//32, gpu=gpu, samples=[], comparisons=[])
    path = args.output_dir / 'result.json'
    stopped = threading.Event()

    def watch():
        while not stopped.is_set():
            try:
                pids = external_pids(gpu['uuid'])
            except Exception as error:
                write_json(args.output_dir/'monitor_stop.json', dict(chunk_size=args.chunk,
                    status='memory_monitor_failed', error=str(error)))
                os._exit(3)
            if pids:
                write_json(args.output_dir/'monitor_stop.json', dict(chunk_size=args.chunk,
                    status='external_gpu_workload', external_pids=pids))
                os._exit(3)
            stopped.wait(2.)

    assert not external_pids(gpu['uuid']), 'STOP: GPU occupied'
    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        SETTINGS['sweep'] = dict(remat_mode='three_level', remat_inner_steps=32,
                                 remat_chunks_per_block=args.chunk//32)
        loaded = load_production(args)
        started = time.perf_counter()
        exp = build_experiment(args, loaded, 'sweep')
        record['compile_seconds'] = time.perf_counter()-started
        memory = exp['gradient_compiled'].memory_analysis()
        planned = (memory.temp_size_in_bytes + memory.argument_size_in_bytes +
                   memory.output_size_in_bytes - memory.alias_size_in_bytes)
        record['compiled_buffer_bytes'] = planned
        record['production'] = loaded[-1]
        if planned > gpu['total_gb']*1e9:
            write_json(path, dict(record, status='not_run_memory_limit'))
            return
        with np.load(args.reference_state, allow_pickle=False) as z:
            reference = {k:z[k] for k in z.files}
        for i in range(4):
            state, seconds, peak = evaluate(exp, reference['q'], gradient=True, gpu=args.gpu)
            record['comparisons'].append(compare_states(reference, state))
            record['samples'].append(dict(warmup=i == 0, seconds=seconds, peak_memory_gb=peak))
            write_json(path, dict(record, status='running'))
        record.update(status='ok', runtime_s=float(np.median([x['seconds'] for x in record['samples'][1:]])),
                      peak_memory_gb=max(x['peak_memory_gb'] for x in record['samples']))
        write_json(path, record)
    except Exception as error:
        message = str(error)
        status = 'oom' if any(s in message.lower() for s in ['out of memory', 'resource_exhausted', 'failed to allocate']) else 'failed'
        write_json(path, dict(record, status=status, error=message))
        raise
    finally:
        stopped.set()
        monitor.join()


def main():
    cli = parser(__doc__)
    cli.add_argument('--reference-state', type=Path, required=True)
    cli.add_argument('--chunk', type=int, choices=CHUNKS)
    args = cli.parse_args()
    for key in ('frozen', 'observation_module', 'output_dir', 'reference_state'):
        setattr(args, key, getattr(args, key).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.chunk:
        worker(args)
        return
    records = []
    for chunk in CHUNKS:
        output = args.output_dir / str(chunk)
        command = [sys.executable, str(Path(__file__).resolve()), '--frozen', str(args.frozen),
                   '--observation-module', str(args.observation_module), '--gpu', str(args.gpu),
                   '--reference-state', str(args.reference_state), '--output-dir', str(output),
                   '--chunk', str(chunk)]
        status = subprocess.run(command).returncode
        path = output/'monitor_stop.json' if (output/'monitor_stop.json').exists() else output/'result.json'
        record = json.loads(path.read_text()) if path.exists() else dict(chunk_size=chunk, status='failed_without_result')
        record['exit_code'] = status
        records.append(record)
        write_json(args.output_dir/'fig2c_chunk_metadata.json', dict(chunks=list(CHUNKS), results=records,
            timing='one warmup plus three warm forward/backward evaluations; median warm runtime',
            memory='maximum device used memory over all four evaluations; 50 ms sample interval',
            units='decimal GB and seconds', complete=False))
        if status != 0 or record['status'] not in ('ok', 'not_run_memory_limit'):
            break
    completed = {r['chunk_size']:r for r in records}
    rows = [dict(chunk_size=c, level=3, inner_steps=32, steps=14167,
                 status=completed.get(c, {}).get('status', 'not_run_after_failure'),
                 peak_memory_gb=completed.get(c, {}).get('peak_memory_gb', ''),
                 runtime_s=completed.get(c, {}).get('runtime_s', '')) for c in CHUNKS]
    write_csv(args.output_dir/'fig2c_chunk_size.csv', rows)
    path = args.output_dir/'fig2c_chunk_metadata.json'
    metadata = json.loads(path.read_text())
    metadata.update(complete=all(r['status'] in ('ok', 'not_run_memory_limit') for r in rows), rows=rows)
    write_json(path, metadata)
    if not metadata['complete']:
        raise RuntimeError('STOP: sweep ended with a failed measurement; no automatic retry')


if __name__ == '__main__':
    main()
