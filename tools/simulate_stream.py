"""Owner-side Icarus driver for arithmetic scoreboards and bit-level UART scenarios."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"PC"))


def write_hex(path, words, width):
    path.write_text("".join(f"{v:0{width}x}\n" for v in words),encoding="ascii")


def fixture_eyes(out):
    from fpga_host import PIXELS
    expected_hashes = json.loads((ROOT/"tests/fixtures/hashes.json").read_text())
    for name in ("inputs.hex", "expected.hex"):
        if hashlib.sha256((out/name).read_bytes()).hexdigest() != expected_hashes[name]:
            raise ValueError(f"Fixture changed: {name}")
    data = bytes.fromhex((out/"inputs.hex").read_text())
    words = [int(word,16) for word in (out/"expected.hex").read_text().split()]
    if len(data) != 4*PIXELS or len(words) != 4*3772:
        raise ValueError("Expected four complete CNN fixtures")
    images = [data[i:i+PIXELS] for i in range(0,len(data),PIXELS)]
    scores = []
    for end in range(3772,len(words)+1,3772):
        native = words[end-2:end]
        scores.append(tuple(n-(1<<32) if n >= 1<<31 else n for n in reversed(native)))
    return images,scores


def wire_plan(out, single_eye=False):
    from fpga_host import CAPABILITY, FIRST, HELLO, META, SECOND, Eye, eye_packets, encode_packet

    images, targets = fixture_eyes(out)
    model_id = int(json.loads((ROOT/"assets/open-closed-eye-0001/deployment.json").read_text())["sha256"][:8],16)
    commands, tx, expected = [], bytearray(), []

    def send(message):
        assert len(message)
        commands.append(len(message))
        tx.extend(message)

    def idle(clocks=65000):
        commands.append(0x80000000|clocks)

    def hello(sequence):
        send(encode_packet(HELLO,sequence))
        expected.append((0xB0,sequence,CAPABILITY.pack(0,2,8 if single_eye else 4,2,model_id,50000000,3072,0)))
        idle()

    def reject(sequence, kind=SECOND, payload=b""):
        send(encode_packet(kind,sequence,payload))
        expected.append((0xBF,sequence,b"\x01"))
        idle()

    def eye(number):
        return Eye(0xFFEE0201+number//2,0x0102030405060708+number//2,number%2,images[number])

    def first(sequence, record, side=None):
        prefix = META.pack(record.frame_id,record.capture_ns,record.side if side is None else side)
        send(encode_packet(FIRST,sequence,prefix+record.raw()[:1536]))

    def second(sequence, record, corrupt=False):
        wire = bytearray(encode_packet(SECOND,sequence,record.raw()[1536:]))
        if corrupt:
            wire[-1] ^= 1
        send(wire)

    def save():
        write_hex(out/"wire_inputs.hex",tx,2)
        write_hex(out/"wire_plan.hex",commands,8)
        (out/"wire_plan.vh").write_text(f"`define INPUT_BYTES {len(tx)}\n`define PLAN_STEPS {len(commands)}\n",encoding="ascii")
        return expected

    hello(0xFFFFFFFE)
    if single_eye:
        record = eye(3)
        send(eye_packets(record,0xFFFFFFFF))
        expected.append((0xB2,0xFFFFFFFF,(record,1,targets[3])))
        return save()
    for i,sequence in enumerate((0xFFFFFFFF,0)):
        record = eye(i)
        send(eye_packets(record,sequence))
        expected.append((0xB2,sequence,(record,i+1,targets[i])))
    idle(260000)
    reject(0,FIRST,META.pack(9,9,1)+bytes(1536))  # duplicate after wrap
    hello(100)
    reject(101,SECOND,bytes(1536))  # missing first record
    hello(200)
    first(201,eye(2))
    idle(12600000)
    reject(201,SECOND,bytes(1536))  # partial timed out
    hello(300)
    first(301,eye(2))
    second(301,eye(2),corrupt=True)
    idle()
    reject(302,SECOND,bytes(1536))
    hello(400)
    reject(401,FIRST,b"")  # wrong command length
    hello(500)
    first(501,eye(2),side=2)  # structurally sound CRC, invalid identity
    reject(501,SECOND,bytes(1536))
    hello(600)
    send(eye_packets(eye(2),601))
    idle(5000)
    commands.append(0xFFFFFFFF)  # reset during the real CNN, no output survives
    hello(650)
    commands.append(0xFFFFFFFE)
    reject(651,FIRST,META.pack(9,9,1)+bytes(1536))  # occupied queue rejects admission
    commands.extend((0xFFFFFFFD,0xFFFFFFFF))
    hello(675)
    send(bytes.fromhex("a55a0131a40200000108"))  # invalid envelope length 2049
    idle()
    reject(676,SECOND)
    hello(700)
    send(eye_packets(eye(3),701))
    expected.append((0xB2,701,(eye(3),1,targets[3])))
    return save()


def validate_wire(out, expected, lanes=4):
    from fpga_host import PacketReader, decode_eye

    reader = PacketReader()
    replies = reader.feed(bytes(int(x,16) for x in (out/"wire_outputs.hex").read_text().split()))
    if reader.bad_packets or reader.pending or len(replies)!=len(expected):
        raise RuntimeError(f"UART response count or CRC mismatch. Expected {len(expected)}, got {len(replies)}")
    measurements = []
    for (kind,seq,payload),(want_kind,want_seq,want) in zip(replies,expected):
        if (kind,seq)!=(want_kind,want_seq):
            raise RuntimeError(f"Wrong reply type/sample: {kind:02X} {seq}")
        if kind==0xB2:
            identity,count,logits = want
            actual,cycle,active,service,stall,errors = decode_eye(payload,identity,count)
            counters = (195397,175940) if lanes == 4 else (122368,108440)
            if actual!=logits or (cycle,active)!=counters or service-cycle>1545 or (lanes==8 and errors):
                raise RuntimeError(f"UART hardware model or service mismatch at {seq}")
            measurements.append(dict(sequence=seq, frame_id=identity.frame_id, side=identity.side,
                                     capture_ns=identity.capture_ns, logits=actual, compute_cycles=cycle,
                                     active_cycles=active, service_cycles=service, uart_errors=errors))
        elif payload!=want:
            raise RuntimeError(f"Invalid status/capability at {seq}")
    return measurements


def execute(command, out, log, timeout, env):
    with (out/log).open("w",encoding="utf-8") as stream:
        subprocess.run(command,cwd=out,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=timeout)


def measure_pairs(out, compiler, vvp, env, report, build):
    from benchmark_embedded import PAIRS, check_design, digest
    from fpga_host import (BAUD, CAPS, CAPABILITY, CLOCK_HZ, EYE_RX_BYTES, EYE_TX_BYTES, HELLO,
                           PIXELS, RESULT, Eye, PacketReader, decode_eye, encode_packet, eye_packets)
    from windows_fpga import STREAM

    design = {p.relative_to(out).as_posix():digest(p) for group in ("rtl", "generated")
              for p in sorted((out/group).iterdir()) if p.is_file()}
    report.update(lanes=8, baud=BAUD, design_variant="bounded_p8", design_sha256=design,
                  testbench_sha256=digest(out/"tb_stream_wire.v"),
                  scope="Each frame uses a fresh HDL instance. Timing starts at the first eye request bit after HELLO and ends at the last reply stop bit.")
    if build:
        report["build_sha256"] = digest(build/"build.json")
    check_design(report, report["model_sha256"], False)
    crops, targets = fixture_eyes(out)

    # All cases have the same packet lengths, so one compiled bench serves all four.
    hello_bytes = len(encode_packet(HELLO,0))
    (out/"wire_plan.vh").write_text(f"`define INPUT_BYTES {hello_bytes + EYE_TX_BYTES}\n`define PLAN_STEPS 3\n")
    binary = out/"pairs.vvp"
    execute([compiler,"-g2001","-s","tb_stream_wire","-Ptb_stream_wire.LANES=8",
             f"-Ptb_stream_wire.MEASURE_REPLY_BYTES={EYE_RX_BYTES}","-o",str(binary),
             *(f"rtl/{name}.v" for name in STREAM),"tb_stream_wire.v"],out,"compile.log",120,env)
    caps = CAPABILITY.pack(0,2,8,2,int(report["model_sha256"][:8],16),CLOCK_HZ,PIXELS,0)

    def simulate(item):
        frame, (left,right) = item
        case = out/f"frame-{frame}"
        case.mkdir()
        shutil.copytree(out/"generated",case/"generated")
        sequence = frame+1
        eye = Eye(frame,1_000_000_000 + frame*33_333_333,1,crops[right])
        hello = encode_packet(HELLO,sequence-1)
        request = eye_packets(eye,sequence)
        write_hex(case/"wire_inputs.hex",hello+request,2)
        write_hex(case/"wire_plan.hex",[len(hello),0x80000000 | 65000,len(request)],8)
        execute([vvp,str(binary)],case,"wire.log",900,env)
        log = (case/"wire.log").read_text()
        timing = re.search(r"^LINK_NS start=(\d+) end=(\d+) bytes=(\d+)$",log,re.M)
        if not timing or "STREAM_WIRE_PASS" not in log or "FAIL" in log:
            raise ValueError(f"Incomplete UART simulation in {case}")
        start,end,reply_size = map(int,timing.groups())
        raw = bytes.fromhex((case/"wire_outputs.hex").read_text())
        reader = PacketReader()
        packets = reader.feed(raw)
        if (reader.bad_packets or reader.pending or len(packets)!=2 or packets[0]!=(CAPS,sequence-1,caps)
                or packets[1][:2]!=(RESULT,sequence) or len(raw)!=len(encode_packet(CAPS,sequence-1,caps))+reply_size
                or (len(request),reply_size)!=(EYE_TX_BYTES,EYE_RX_BYTES) or not 0<start<end):
            raise ValueError(f"Invalid UART framing, identity or timing in {case}")
        scores,cycles,active,service,_,errors = decode_eye(packets[1][2],eye,1)
        if scores != targets[right] or (cycles,active)!=(122368,108440) or service-cycles>1545 or errors:
            raise ValueError(f"P8 score or cycle mismatch in {case}")
        reply = raw[-reply_size:]
        return dict(frame_id=frame,left_crop=left,right_crop=right,side=eye.side,sequence=sequence,
                    capture_ns=eye.capture_ns,logits=scores,compute_cycles=cycles,active_cycles=active,
                    service_cycles=service,uart_errors=errors,start_ns=start,end_ns=end,elapsed_ns=end-start,
                    request_bytes=len(request),reply_bytes=len(reply),request_sha256=hashlib.sha256(request).hexdigest(),
                    reply_sha256=hashlib.sha256(reply).hexdigest(),reply_hex=reply.hex())

    with ThreadPoolExecutor(max_workers=len(PAIRS)) as pool:
        report["frames"] = list(pool.map(simulate,enumerate(PAIRS)))
    (out/"frames.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    for frame in report["frames"]:
        print(f"Frame {frame['frame_id']}: {frame['elapsed_ns']/1e6:.6f} ms, scores {frame['logits']}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="New directory for logs and the kernel.json result")
    parser.add_argument("--iverilog")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--kernel-only",action="store_true",help="Check both CNN lane counts without the UART scenarios")
    modes.add_argument("--measure-link",action="store_true",help="Time one P8 right-eye request from first UART start to end of reply stop bit")
    modes.add_argument("--measure-pairs",action="store_true",help="Simulate and time the right-eye UART request for all four split frames")
    parser.add_argument("--build",type=Path,help="Use RTL and ROM files from a routed public P8 build with --measure-link")
    args = parser.parse_args()
    if args.build and not (args.measure_link or args.measure_pairs):
        parser.error("--build is supported with --measure-link or --measure-pairs")
    from simulator_tools import simulator_paths
    compiler, vvp, env = simulator_paths(args.iverilog)
    if args.output:
        out = args.output.resolve()
        out.mkdir(parents=True,exist_ok=False)
    else:
        out = Path(mkdtemp(prefix="spartan-kernel-"))
    print(f"Simulation results: {out}",flush=True)
    source = args.build if args.build else ROOT/"FPGA"
    if args.measure_pairs and not args.build:
        from windows_fpga import stage_stream_sources
        implementation = json.loads((ROOT/"docs/thesis/implementation.json").read_text())
        widths = {name:implementation["arithmetic"][name] for name in ("ACT_BITS","ACC_BITS","RESULT_BITS")}
        stage_stream_sources(out,source/"generated",8,widths)
    else:
        shutil.copytree(source/"rtl",out/"rtl")
        shutil.copytree(source/"generated",out/"generated")
    for name in ("inputs.hex","expected.hex"):
        shutil.copy2(ROOT/"tests/fixtures"/name,out)
    for name in ("tb_stream_cnn","tb_stream_wire"):
        shutil.copy2(ROOT/"tests/rtl"/(name+".v"),out)
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    deployment = json.loads((ROOT/"assets/open-closed-eye-0001/deployment.json").read_text())
    if args.build:
        config = json.loads((source/"build.json").read_text())
        if (config["status"]!="PASS" or not config["timing_met"] or config["lanes"]!=8 or
                config["model_sha256"]!=deployment["sha256"] or config["clock_hz"]!=50000000 or config["baud"]!=1000000):
            raise ValueError("Expected a timing-closed 50 MHz public P8 build with 1 Mbaud UART")
        for group in ("rtl","generated"):
            for file in (out/group).iterdir():
                if digest(file)!=config["sha256"].get(f"{group}/{file.name}"):
                    raise ValueError(f"Routed build input checksum mismatch: {file.name}")
    elif not args.measure_pairs:
        roms = json.loads((out/"generated/stream_assets.json").read_text())
        if any(digest(out/"generated"/name) != sha for name,sha in roms.items()):
            raise ValueError("Simulation ROMs disagree with the public model manifest")
    report = dict(source="rtl_simulation", clock_hz=50000000, model_sha256=deployment["sha256"],
                  rtl_sha256=digest(out/"rtl/stream_cnn.v"), inputs_sha256=digest(out/"inputs.hex"),
                  expected_sha256=digest(out/"expected.hex"), lanes={})
    if args.measure_pairs:
        return measure_pairs(out,compiler,vvp,env,report,args.build)
    jobs = [("tb_stream_wire",8)] if args.measure_link else [("tb_stream_cnn",4),("tb_stream_cnn",8)]
    if not (args.kernel_only or args.measure_link):
        jobs.append(("tb_stream_wire",4))
    for bench,lanes in jobs:
        serial = bench=="tb_stream_wire"
        params = [f"-P{bench}.LANES={lanes}"]
        rtl = ["stream_cnn"]
        if serial:
            plan = wire_plan(out,args.measure_link)
            rtl += ["stream_top","stream_controller","uart_rx","uart_tx","packet_rx","packet_tx","board_display","key_filter"]
            if args.measure_link:
                from fpga_host import BAUD, CLOCK_HZ, EYE_RX_BYTES, EYE_TX_BYTES
                params.append(f"-P{bench}.MEASURE_REPLY_BYTES={EYE_RX_BYTES}")
        name = f"{bench}-p{lanes}"
        execute([str(compiler),"-g2001","-s",bench,*params,"-o",name+".vvp",
                 *(f"rtl/{n}.v" for n in rtl),bench+".v"],out,name+"-compile.log",120,env)
        started = perf_counter()
        execute([str(vvp),name+".vvp"],out,name+".log",900,env)
        runtime = perf_counter()-started
        log = (out/(name+".log")).read_text()
        if ("STREAM_WIRE_PASS" if serial else "STREAM_CNN_PASS") not in log or "FAIL" in log:
            raise RuntimeError(f"Failed simulation. See {out/(name+'.log')}")
        if serial:
            replies = validate_wire(out,plan,lanes)
            if args.measure_link:
                match = re.search(r"^LINK_NS start=(\d+) end=(\d+) bytes=(\d+)$",log,re.M)
                if not match or len(replies)!=1:
                    raise RuntimeError("Single-eye UART trace incomplete")
                start,end,received = map(int,match.groups())
                transmitted = int((out/"wire_plan.hex").read_text().splitlines()[-1],16)
                if (transmitted,received)!=(EYE_TX_BYTES,EYE_RX_BYTES):
                    raise ValueError("Unexpected UART byte counts")
                elapsed = end-start
                link = dict(source="rtl_simulation", clock_hz=CLOCK_HZ, baud=BAUD, lanes=lanes,
                            model_sha256=report["model_sha256"], rtl_sha256=report["rtl_sha256"],
                            design_sha256={p.relative_to(out).as_posix():digest(p) for folder in ("rtl","generated")
                                           for p in sorted((out/folder).iterdir()) if p.is_file()},
                            testbench_sha256=digest(out/(bench+".v")), request_bytes=transmitted, reply_bytes=received,
                            start_ns=start, end_ns=end, elapsed_ns=elapsed, clock_periods=elapsed*CLOCK_HZ/1e9,
                            simulator_wall_seconds=runtime, result=replies[0],
                            scope="First input start bit through last output stop bit, after HELLO. Continuous host transmission.")
                if args.build:
                    link["build_sha256"] = digest(source/"build.json")
                (out/"link.json").write_text(json.dumps(link,indent=2)+"\n",encoding="utf-8")
                print(f"UART P8: {elapsed/1e6:.6f} simulated ms, {runtime:.2f} host seconds",flush=True)
                return 0
            print(f"PASS {name}",flush=True)
        else:
            result = re.search(rf"STREAM_CNN_PASS P{lanes} cycles_per_eye=(\d+) active_cycles=(\d+) eyes=4 macs_per_eye=647800",log)
            eyes = [tuple(map(int, fields)) for fields in re.findall(r"^EYE (\d+) (-?\d+) (-?\d+)$",log,re.M)]
            if not result or [row[0] for row in eyes] != [0,1,2,3]:
                raise RuntimeError(f"Incomplete RTL measurements. See {name}.log")
            report["lanes"][str(lanes)] = dict(cycles_per_eye=int(result[1]), active_cycles=int(result[2]),
                                               scores=[row[1:] for row in eyes])
            print(result[0],flush=True)
    (out/"kernel.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
