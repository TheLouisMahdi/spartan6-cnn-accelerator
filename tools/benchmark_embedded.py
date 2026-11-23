"""Compare the embedded CPU and P8 on the same crops; optionally rebuild the CPU baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / 'docs/thesis'
ROM = ROOT / 'FPGA/generated'
FIXTURES = ROOT / 'tests/fixtures'
SOURCE = ROOT / 'PC/microblaze/eye.c'
FLAGS = ['-std=c99', '-g', '-O3', '-mcpu=v8.50.c', '-mno-xl-soft-mul',
         '-mxl-multiply-high', '-mxl-barrel-shift']
CLOCK_HZ = 50_000_000
sys.path.insert(0, str(ROOT/'PC'))
from fpga_host import BAUD, EYE_RX_BYTES, EYE_TX_BYTES, PIXELS, RESULT, Eye, PacketReader, decode_eye, eye_packets


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(path, width, signed=False):
    values = [int(word, 16) for word in path.read_text().split()]
    if signed:
        values = [v - (1 << width) if v >= 1 << (width - 1) else v for v in values]
    return values


def c_array(ctype, name, values):
    rows = [','.join(map(str, values[i:i+32])) for i in range(0, len(values), 32)]
    return f'static const {ctype} {name}[] = {{\n' + ',\n'.join(rows) + '\n};\n'


def verified_model_hash():
    model = json.loads((ROOT/'assets/open-closed-eye-0001/deployment.json').read_text())
    golden = json.loads((FIXTURES/'hashes.json').read_text())
    for name in ('omz_weights.hex', 'omz_biases.hex'):
        if digest(ROM/name) != model['rtl_files_sha256'][name]:
            raise ValueError(f'Model ROM hash mismatch: {name}')
    for name in ('inputs.hex', 'expected.hex'):
        if digest(FIXTURES/name) != golden[name]:
            raise ValueError(f'Fixture hash mismatch: {name}')
    return model['sha256']


def prepare(output):
    model_hash = verified_model_hash()
    header = c_array('int16_t', 'weights', words(ROM/'omz_weights.hex', 16, True))
    header += c_array('int64_t', 'biases', words(ROM/'omz_biases.hex', 48, True)[:82])
    header += c_array('uint8_t', 'crops', words(FIXTURES/'inputs.hex', 8))
    (output/'mb_inputs.h').write_text(header, encoding='ascii')
    shutil.copyfile(SOURCE, output/'eye.c')
    (output/'benchmark.c').write_text(
        '#include <stdint.h>\n'
        '__attribute__((noinline)) void infer_eye(const uint8_t *, int32_t *);\n'
        '#include "eye.c"\n'
        'volatile uint32_t selected;\nint32_t scores[2];\n'
        '__attribute__((noinline,noreturn)) void completed(void) { for (;;) __asm__ volatile(""); }\n'
        'int main(void) { infer_eye(crops + selected * 3072, scores); completed(); }\n',
        encoding='ascii')
    return model_hash


def xilinx_env(ise, output):
    settings = ise/'settings64.bat'
    if not settings.is_file():
        raise FileNotFoundError(f'Cannot find ISE environment at {settings}')
    env = dict(os.environ, MB_SETTINGS=str(settings))
    (output/'ise-env.cmd').write_text('@call "%MB_SETTINGS%" >nul\n@if errorlevel 1 exit /b 1\n@set\n', encoding='ascii')
    command = [os.environ['COMSPEC'], '/d', '/c', 'ise-env.cmd']
    result = subprocess.run(command, cwd=output, env=env, capture_output=True, check=True, encoding='mbcs')
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line and not line.startswith('='))


def build(output, ise):
    model_hash = prepare(output)
    env = xilinx_env(ise, output)
    edk = ise/'EDK'
    bindir = edk/'gnu/microblaze/nt/bin'
    gcc, nm, objdump = [bindir/(name+'.exe') for name in ('mb-gcc','mb-nm','mb-objdump')]
    xmd = edk/'bin/nt64/xmd.exe'
    for binary in (gcc, nm, objdump, xmd):
        if not binary.is_file():
            raise FileNotFoundError(binary)
    subprocess.run([gcc, *FLAGS, '-o', 'eye.elf', 'benchmark.c'], cwd=output, env=env, check=True)
    symbols = {}
    for line in subprocess.check_output([nm, '-n', 'eye.elf'], cwd=output, env=env, text=True).splitlines():
        parts = line.split()
        if len(parts) == 3:
            symbols[parts[2]] = int(parts[0], 16)
    asm = subprocess.check_output([objdump, '-d', 'eye.elf'], cwd=output, env=env, text=True)
    (output/'disassembly.txt').write_text(asm)
    if 'mulh' not in asm or '__muldi3' in asm:
        raise ValueError('Expected hardware multiply-high code in the MicroBlaze binary')
    version = subprocess.check_output([gcc, '--version'], cwd=output, env=env, text=True).splitlines()[0]
    record = dict(cpu='MicroBlaze', frequency_hz=CLOCK_HZ, compiler=version, flags=FLAGS,
                  model_sha256=model_hash, inputs_sha256=digest(FIXTURES/'inputs.hex'),
                  source_sha256=digest(output/'eye.c'), elf_sha256=digest(output/'eye.elf'))
    return env, xmd, symbols, record

# Complete left/right eye pairs from the packaged replay, in frame order.
PAIRS = ((0, 1), (2, 3), (1, 3), (0, 0))


def check_design(link, model_hash, published):
    implementation = json.loads((THESIS/'implementation.json').read_text())
    if (implementation['model_sha256'] != model_hash or implementation['lanes'] != 8
            or not implementation['all_signals_routed'] or not implementation['clock']['all_constraints_met']
            or implementation['clock']['target_period_ns'] != 1e9 / CLOCK_HZ):
        raise ValueError('P8 timing evidence does not match the target model or clock')
    if published and link.get('build_sha256') != implementation['build_manifest_sha256']:
        raise ValueError('Bundled UART trace uses a different routed P8 build')
    if published:
        for name in ('stream_top.twr', 'stream_top_map.mrp'):
            if digest(THESIS/'ise'/name) != implementation['report_sha256'][name]:
                raise ValueError(f'ISE report differs from the published build: {name}')
    inputs = implementation['input_sha256']
    for name in ('FPGA/rtl/stream_top.v', 'FPGA/generated/stream_p8_b.hex', 'FPGA/board_pins.ucf', 'FPGA/owner_build.tcl'):
        if inputs[name] != digest(ROOT/name):
            raise ValueError(f'P8 implementation input changed: {name}')

    # The routed build specializes the top parameters and folds rounding into its bias ROM.
    design = link['design_sha256']
    for name in ('rtl/stream_top.v', 'generated/stream_p8_b.hex'):
        bounded = 'build_sha256' in link or link.get('design_variant') == 'bounded_p8'
        expected = implementation['specialized_input_sha256'][name] if bounded else inputs['FPGA/'+name]
        if design.get(name) != expected:
            raise ValueError(f'P8 specialization mismatch: {name}')
    rtl = ('stream_cnn.v', 'stream_controller.v', 'packet_rx.v', 'packet_tx.v', 'uart_rx.v',
           'uart_tx.v', 'crc16_function.vh', 'board_display.v', 'key_filter.v')
    for group, names in (('rtl', rtl), ('generated', ('omz_config.vh', 'stream_p8_w0.hex', 'stream_p8_w1.hex'))):
        for name in names:
            if design.get(f'{group}/{name}') != digest(ROOT/'FPGA'/group/name):
                raise ValueError(f'P8 design input changed: {name}')


def cpu_times(cpu, model_hash):
    if (cpu['cpu'] != 'MicroBlaze' or cpu['flags'] != FLAGS or cpu['frequency_hz'] != CLOCK_HZ
            or cpu['iss_script_sha256'] != digest(ROOT/'tools/microblaze_iss.tcl')
            or cpu['model_sha256'] != model_hash or cpu['source_sha256'] != digest(SOURCE)
            or cpu['inputs_sha256'] != digest(FIXTURES/'inputs.hex')):
        raise ValueError('MicroBlaze target, compiler flags or ISS harness changed')
    expected = words(FIXTURES/'expected.hex', 32, True)
    scores = [expected[i*3772+3770:i*3772+3772][::-1] for i in range(4)]
    if cpu['scores'] != scores:
        raise ValueError('MicroBlaze output differs from the integer golden scores')
    counts = cpu['instruction_floor_per_eye']
    # XMD omits its last 10,000-step interval and subtracts one debugger step.
    if len(counts) != 4 or any(type(n) is not int or not 0 < n < 100_000_000 or (n+1) % 10_000 for n in counts):
        raise ValueError('Invalid XMD instruction-floor counts for the four crops')
    return [1000*n / CLOCK_HZ for n in counts]


def pair_result(left, right, cpu_ms, link_ms, left_logits, right_logits):
    cpu_only = cpu_ms[left] + cpu_ms[right]
    serial = cpu_ms[left] + link_ms
    overlapped = max(cpu_ms[left], link_ms)
    closed = int(left_logits[1] > left_logits[0]) + int(right_logits[1] > right_logits[0])
    return dict(crops=[left, right], closed_eyes=closed, cpu_pair_floor_ms=cpu_only,
                split_serial_model_ms=serial, split_overlap_model_ms=overlapped,
                serial_model_speedup=cpu_only/serial, overlap_model_speedup=cpu_only/overlapped,
                extra_overhead_budget_ms=cpu_ms[right]-link_ms)


def compare(cpu, link, *, published=False):
    kernel = json.loads((THESIS/'kernel.json').read_text())
    model_hash = verified_model_hash()
    check_design(link, model_hash, published)
    cpu_ms = cpu_times(cpu, model_hash)
    scores = cpu['scores']
    if (kernel['lanes']['8']['scores'] != scores or any(r['model_sha256'] != model_hash for r in (kernel, link))
            or kernel['source'] != 'rtl_simulation' or kernel['clock_hz'] != CLOCK_HZ
            or kernel['inputs_sha256'] != cpu['inputs_sha256'] or kernel['expected_sha256'] != digest(FIXTURES/'expected.hex')
            or kernel['rtl_sha256'] != digest(ROOT/'FPGA/rtl/stream_cnn.v') or link['rtl_sha256'] != kernel['rtl_sha256']):
        raise ValueError('MicroBlaze, RTL and golden fixture must refer to identical inputs, code and scores')
    p8 = kernel['lanes']['8']
    cycles = p8['cycles_per_eye']
    reply = link['result']
    # The single-eye wire plan sends crop 3 on the right, after HELLO 0xfffffffe.
    identity = (reply['sequence'], reply['frame_id'], reply['capture_ns'], reply['side'])
    if (link['source'] != 'rtl_simulation' or link['lanes'] != 8 or link['clock_hz'] != CLOCK_HZ
            or link['baud'] != 1_000_000 or (link['request_bytes'], link['reply_bytes']) != (3109, 59)
            or identity != (0xffffffff, 0xffee0202, 0x0102030405060709, 1)
            or reply['compute_cycles'] != cycles or reply['logits'] != scores[3]
            or reply['active_cycles'] != p8['active_cycles'] or not 0 < reply['active_cycles'] <= cycles
            or not 0 <= reply['service_cycles'] - cycles <= 1545 or reply['uart_errors'] != 0
            or link['testbench_sha256'] != digest(ROOT/'tests/rtl/tb_stream_wire.v')
            or type(link['elapsed_ns']) is not int or link['elapsed_ns'] != link['end_ns'] - link['start_ns']
            or link['clock_periods'] != link['elapsed_ns'] * CLOCK_HZ / 1e9):
        raise ValueError('Invalid P8 UART trace')
    link_ms = link['elapsed_ns'] / 1e6
    wire_min_ms = (link['request_bytes'] + link['reply_bytes']) * 10_000 / link['baud']
    kernel_ms = 1000 * cycles / CLOCK_HZ
    if link_ms < wire_min_ms + kernel_ms:
        raise ValueError('Trace duration is shorter than the serialized request, kernel and response')
    rows = [pair_result(left, right, cpu_ms, link_ms, scores[left], kernel['lanes']['8']['scores'][right])
            for left, right in PAIRS]
    return dict(cpu_eye_floor_ms=cpu_ms, fpga_eye_kernel_ms=kernel_ms, fpga_eye_request_ms=link_ms,
                min_right_eye_offload_speedup=min(cpu_ms)/link_ms,
                pairs=rows)


def fresh_pair(frame, frame_id, pair, cpu, cpu_ms, crops):
    left, right = pair
    stamp = 1_000_000_000 + frame_id*33_333_333
    sequence = frame_id + 1
    identity = (frame['frame_id'], frame['left_crop'], frame['right_crop'], frame['side'], frame['sequence'], frame['capture_ns'])
    if identity != (frame_id, left, right, 1, sequence, stamp):
        raise ValueError(f'Frame {frame_id}: unexpected frame, crop or packet identity')
    eye = Eye(frame_id, stamp, 1, crops[right*PIXELS:(right+1)*PIXELS])
    request = eye_packets(eye, sequence)
    reply = bytes.fromhex(frame['reply_hex'])
    if ((len(request), len(reply)) != (EYE_TX_BYTES, EYE_RX_BYTES)
            or (frame['request_bytes'], frame['reply_bytes']) != (len(request), len(reply))
            or hashlib.sha256(request).hexdigest() != frame['request_sha256']
            or hashlib.sha256(reply).hexdigest() != frame['reply_sha256']):
        raise ValueError(f'Frame {frame_id}: UART bytes do not match the requested crop and recorded reply')
    reader = PacketReader()
    packets = reader.feed(reply)
    if reader.bad_packets or reader.pending or len(packets) != 1 or packets[0][:2] != (RESULT, sequence):
        raise ValueError(f'Frame {frame_id}: invalid RESULT packet, sequence or CRC')
    logits, cycles, active, service, _, errors = decode_eye(packets[0][2], eye, 1)
    recorded = (frame['compute_cycles'], frame['active_cycles'], frame['service_cycles'], frame['uart_errors'])
    if (list(logits) != frame['logits'] or list(logits) != cpu['scores'][right] or errors
            or recorded != (cycles, active, service, errors) or service-cycles > 1545):
        raise ValueError(f'Frame {frame_id}: RTL reply differs from CPU scores or expected service counters')
    start, end, elapsed = (frame[key] for key in ('start_ns','end_ns','elapsed_ns'))
    wire_min_ns = (len(request)+len(reply))*10*(1_000_000_000//BAUD)
    if (any(type(t) is not int or t <= 0 for t in (start, end, elapsed)) or end-start != elapsed
            or elapsed < wire_min_ns + cycles*(1_000_000_000//CLOCK_HZ)):
        raise ValueError(f'Frame {frame_id}: invalid start, stop or elapsed UART time')
    link_ms = elapsed/1e6
    row = pair_result(left, right, cpu_ms, link_ms, cpu['scores'][left], logits)
    row.update(frame_id=frame_id, sequence=sequence, cpu_left_logits=cpu['scores'][left],
               cpu_right_logits=cpu['scores'][right], fpga_right_logits=list(logits),
               first_pixel_bytes_hex=eye.raw()[:8].hex(' '),
               fpga_right_request_ms=link_ms, right_eye_speedup=cpu_ms[right]/link_ms)
    return row


def compare_fresh(cpu, wire):
    model_hash = verified_model_hash()
    check_design(wire, model_hash, published=False)
    cpu_ms = cpu_times(cpu, model_hash)
    if (wire['source'] != 'rtl_simulation' or wire.get('design_variant') != 'bounded_p8'
            or wire['model_sha256'] != model_hash or wire['lanes'] != 8
            or wire['clock_hz'] != CLOCK_HZ or wire['baud'] != BAUD or wire['inputs_sha256'] != cpu['inputs_sha256']
            or wire['expected_sha256'] != digest(FIXTURES/'expected.hex')
            or wire['rtl_sha256'] != digest(ROOT/'FPGA/rtl/stream_cnn.v')
            or wire['testbench_sha256'] != digest(ROOT/'tests/rtl/tb_stream_wire.v')
            or len(wire['frames']) != len(PAIRS)):
        raise ValueError('Expected four P8 UART transactions for the current public model, code and fixture')
    crops = bytes(words(FIXTURES/'inputs.hex', 8))
    rows = [fresh_pair(frame, i, pair, cpu, cpu_ms, crops) for i, (frame,pair) in enumerate(zip(wire['frames'], PAIRS))]
    totals = {key:sum(row[key] for row in rows) for key in ('cpu_pair_floor_ms','split_serial_model_ms','split_overlap_model_ms')}
    totals['serial_model_speedup'] = totals['cpu_pair_floor_ms']/totals['split_serial_model_ms']
    totals['overlap_model_speedup'] = totals['cpu_pair_floor_ms']/totals['split_overlap_model_ms']
    max_uart_ms = max(r['fpga_right_request_ms'] for r in rows)
    return dict(timing_scope='CPU instruction floor and RTL UART pin timing. Serial and overlap times exclude host '
                             'packet creation, synchronization and the final closed-eye sum.',
                cpu_eye_floor_ms=cpu_ms, max_uart_request_ms=max_uart_ms, min_cpu_floor_over_max_uart=min(cpu_ms)/max_uart_ms,
                serial_model_speedup_range=[min(r['serial_model_speedup'] for r in rows), max(r['serial_model_speedup'] for r in rows)],
                pairs=rows, totals=totals)


def show_fresh(result, wire):
    print('MicroBlaze XMD + P8 UART RTL | 50 MHz | scores in [OPEN, CLOSED] order')
    for row, frame in zip(result['pairs'], wire['frames']):
        left, right = row['crops']
        a = row['cpu_left_logits']
        b = row['fpga_right_logits']
        lb, rb = int(a[1] > a[0]), int(b[1] > b[0])
        print(f"Frame {row['frame_id']} | left crop {left} on CPU {a} | right crop {right} on P8 {b} = CPU reference")
        print(f"  CPU -> UART | first 8 pixel bytes (hex): {row['first_pixel_bytes_hex']}")
        print(f"  TX FIRST + SECOND: {frame['request_bytes']} B seq {frame['sequence']} -> P8 {frame['compute_cycles']:,} clocks "
              f"-> RX {frame['reply_bytes']} B | CRC + identity OK | round trip {row['fpga_right_request_ms']:.5f} ms")
        print(f"  Join {('OPEN','CLOSED')[lb]}({lb}) + {('OPEN','CLOSED')[rb]}({rb}) = {row['closed_eyes']} closed "
              f"| CPU pair floor {row['cpu_pair_floor_ms']:.4f} ms | serial split {row['split_serial_model_ms']:.4f} ms "
              f"({row['serial_model_speedup']:.3f}x) | ideal overlap {row['split_overlap_model_ms']:.4f} ms")
    totals = result['totals']
    low, high = result['serial_model_speedup_range']
    print(f"Single eye | minimum CPU floor {min(result['cpu_eye_floor_ms']):.5f} ms / "
          f"maximum P8 UART {result['max_uart_request_ms']:.5f} ms = {result['min_cpu_floor_over_max_uart']:.3f}x")
    print(f"Four pairs | CPU floor {totals['cpu_pair_floor_ms']:.5f} ms / serial split {totals['split_serial_model_ms']:.5f} ms "
          f"= {totals['serial_model_speedup']:.3f}x (per-pair range {low:.3f} to {high:.3f}x)")
    print(f"Ideal overlap across four sequential frames | {totals['split_overlap_model_ms']:.5f} ms "
          f"({totals['overlap_model_speedup']:.3f}x)")
    print(result['timing_scope'])


def simulate_cpu(output, ise):
    env, xmd, symbols, record = build(output, ise)
    script = ROOT/'tools/microblaze_iss.tcl'
    script_copy = output/script.name
    shutil.copyfile(script, script_copy)
    # XMD loads this ISE runtime from the working directory on native Windows.
    shutil.copyfile(ise/'ISE/lib/nt64/libPortability.dll', output/'libPortability.dll')
    abi = {'STACK':'_stack', 'SDA2':'_SDA2_BASE_', 'SDA':'_SDA_BASE_', 'ENTRY':'infer_eye',
           'DONE':'completed', 'CROPS':'crops', 'SCORES':'scores'}
    if symbols['_end'] > (1 << 17):
        raise ValueError('ELF exceeds simulated memory')
    env.update({'MB_'+key:str(symbols[symbol]) for key, symbol in abi.items()}, MB_ELF='eye.elf')
    log = output/'xmd.log'
    with log.open('wb') as stream:
        subprocess.run([xmd, '-nx', '-tcl', script.name], cwd=output, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=240)
    rows = [list(map(int, line.split()[1:])) for line in log.read_text(errors='replace').splitlines()
            if line.startswith('MB_EYE ')]
    if len(rows) != 4 or any(len(row) != 4 or row[0] != i for i, row in enumerate(rows)):
        raise ValueError(f'Incomplete MicroBlaze run, inspect {log}')
    record.update(instruction_floor_per_eye=[row[1] for row in rows], scores=[row[2:] for row in rows],
                  iss='Xilinx XMD 14.7, mb sim', iss_script_sha256=digest(script_copy),
                  end_address=symbols['_end'], timing_scope='Normalization through both output scores. '
                  'Conservative executed-instruction floor, converted with one instruction per clock. '
                  'Cache, pipeline and external-memory stalls omitted.')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate', action='store_true', help='Compile and execute all four eyes in XMD')
    parser.add_argument('--ise', type=Path, default=Path('C:/Xilinx/14.7/ISE_DS'))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--link', type=Path, help='Use a single-eye P8 link.json')
    inputs.add_argument('--frames', type=Path, help='Join four P8 UART transactions in frames.json with freshly executed XMD scores')
    parser.add_argument('--output', type=Path, help='New directory for a fresh simulation')
    args = parser.parse_args()
    if args.simulate != bool(args.output) or ((args.link or args.frames) and not args.simulate):
        parser.error('Use --simulate and --output together with optional --link or --frames.')
    bundled = THESIS/'embedded.json'
    if args.simulate:
        input_path = args.frames or args.link
        trial = json.loads(input_path.read_text()) if input_path else json.loads(bundled.read_text())['link']
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        cpu = simulate_cpu(output, args.ise.resolve())
        if args.frames:
            result = compare_fresh(cpu, trial)
            (output/'embedded.json').write_text(json.dumps(dict(cpu=cpu, wire=trial, comparison=result), indent=2,
                                                          allow_nan=False)+'\n', encoding='utf-8')
            show_fresh(result, trial)
            return
        link = trial
    else:
        record = json.loads(bundled.read_text())
        cpu, link = record['cpu'], record['link']
    result = compare(cpu, link, published=not args.link)
    if args.simulate:
        (output/'embedded.json').write_text(json.dumps(dict(cpu=cpu, link=link, comparison=result), indent=2)+'\n')
    elif record['comparison'] != result:
        raise ValueError('Saved comparison disagrees with the verified inputs')
    print('MicroBlaze and P8 at 50 MHz | identical fixed-point scores on four crops')
    print(f"CPU time per eye >= {min(result['cpu_eye_floor_ms']):.5f} ms | "
          f"minimum CPU floor / P8 UART time = {result['min_right_eye_offload_speedup']:.3f}x (rounded)")
    print(f"P8 kernel {result['fpga_eye_kernel_ms']:.5f} ms | P8 UART request {result['fpga_eye_request_ms']:.5f} ms")
    print('Crop pair | CPU floor ms | split serial model ms | split overlap model ms | serial ratio | spare overhead ms')
    for row in result['pairs']:
        print(f"{row['crops']}  {row['cpu_pair_floor_ms']:15.4f}  {row['split_serial_model_ms']:20.4f}  "
              f"{row['split_overlap_model_ms']:21.4f}  {row['serial_model_speedup']:12.3f}  "
              f"{row['extra_overhead_budget_ms']:17.4f}")
    print('Ratios use the one-instruction-per-clock CPU model. UART timing is from RTL; '
          'host packet handling and synchronization are outside the model.')


if __name__ == '__main__':
    main()
