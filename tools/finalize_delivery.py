"""Collect this owner's completed validation into the final delivery evidence."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = ROOT / 'RESULTS/delivery'
BUILD = ROOT / 'RESULTS/build-p4'
BENCH = ROOT / 'RESULTS/runs/bench-p4-final'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    build, bench = read(BUILD / 'build.json'), read(BENCH / 'report.json')
    assert build['status'] == bench['status'] == 'PASS' and build['timing_met']
    assert bench['checks']['exact_hardware_mismatches'] == 0 and bench['hardware']['port'] == 'COM26'
    software = (DELIVERY / 'software-final.log').read_text(encoding='utf-8', errors='replace')
    assert 'Ran 132 tests' in software and 'OK (skipped=1)' in software
    stream = (DELIVERY / 'stream-verified.log').read_text()
    assert all('PASS ' + n in stream for n in ('tb_stream_cnn-p4', 'tb_stream_cnn-p8', 'tb_stream_wire-p4'))
    baseline = (DELIVERY / 'baseline-regression.log').read_text(encoding='utf-8', errors='replace')
    assert all(f'stage={i} exit=0' in baseline for i in range(6))
    for name, sha in bench['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
    cpu, fpga = [next(s for s in bench['summary'] if s['unit'] == 'eyes' and s['batch'] == 1
                     and s['credit'] == 1 and s['backend'] == backend) for backend in ('cpu', 'fpga')]
    rows = list(csv.DictReader((BENCH / 'eyes.csv').open(newline='', encoding='utf-8')))
    connections = read(DELIVERY / 'connections.json')
    record = dict(status='PASS', date_local='2026-11-20', timezone='Asia/Tehran',
        source_revision=bench['source_revision'], source_sha256=bench['source_sha256'],
        measured_start_utc=bench['measured_start_utc'], measured_finish_utc=bench['measured_finish_utc'],
        cpu=connections['cpu'], hardware=bench['hardware'],
        operating_clock_mhz=50, uart_baud=1000000,
        programming=dict(idcode='24001093', cable_serial='20250619a8d001', done=True, usercode='41454545',
                         bit_sha256=build['sha256']['eye_top.bit']),
        routed_timing=dict(timing_met=True, minimum_period_ns=build['reported_min_period_ns'],
                           static_fmax_mhz=build['reported_fmax_mhz']),
        utilization={k:build[k] for k in ('lut','ff','dsp','bram18','bram9')},
        runtime={k:bench[k] for k in ('python','numpy','opencv','opencv_threads')},
        comparison_single_eye_credit1=dict(cpu_request_median_ms=cpu['elapsed_ms_median'],
            fpga_request_median_ms=fpga['elapsed_ms_median'], cpu_kernel_median_ms=cpu['cpu_model_ms_median'],
            fpga_kernel_median_ms=fpga['compute_ms_median'], cpu_eyes_per_s=cpu['eyes_per_s'],
            fpga_eyes_per_s=fpga['eyes_per_s'], cpu_kernel_faster_ratio=fpga['compute_ms_median']/cpu['cpu_model_ms_median'],
            cpu_request_faster_ratio=fpga['elapsed_ms_median']/cpu['elapsed_ms_median']),
        measured_hardware_eye_rows=sum(bool(r.get('hw_exact')) for r in rows),
        exact_hardware_mismatches=0, unique_synthetic_eyes=bench['checks']['unique_eye_count'],
        iterations=bench['iterations'], warmup=bench['warmup'],
        validation=dict(software_tests=132, optional_training_skipped=1, baseline_stages_passed=6,
                        stream_p4_cnn='PASS', stream_p8_cnn='PASS', stream_p4_uart='PASS',
                        ise_p4='PASS', physical_programming='PASS', physical_benchmark='PASS'),
        scope='Synthetic unlabeled ROI replay; native CPU FP32 vs FPGA fixed point; UART included in request time. No accuracy claim.')
    (DELIVERY / 'measurement.json').write_text(json.dumps(record, indent=2) + '\n')
    shutil.copytree(BENCH, DELIVERY / 'benchmark', dirs_exist_ok=True)
    snapshot = DELIVERY / 'build-p4'
    snapshot.mkdir(exist_ok=True)
    names = set(build['sha256']) | set(build['report_sha256']) | {'build.json', 'run-program.log', 'run-ise.log', 'run-impact.log'}
    for name in sorted(names):
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BUILD / name, target)
    print(json.dumps({k:record[k] for k in ('status','comparison_single_eye_credit1','measured_hardware_eye_rows','validation')}, indent=2))


if __name__ == '__main__':
    main()
