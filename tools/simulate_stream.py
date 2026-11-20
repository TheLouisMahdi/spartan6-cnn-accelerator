"""Owner-side Icarus driver for arithmetic scoreboards and bit-level UART scenarios."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"PC"))
from accelerator_link import (CAPABILITY, FIRST, HELLO, META, MODEL_ID, REPLY, SECOND,
                              Eye, decode_eye, eye_packets)
from fpga_host import PacketReader, encode_packet


def write_hex(path, words, width):
    path.write_text("".join(f"{v:0{width}x}\n" for v in words),encoding="ascii")


def wire_plan(out):
    images = np.array([int(x,16) for x in (out/"inputs.hex").read_text().split()],np.uint8).reshape(4,3,32,32)
    targets = np.array([int(x,16) for x in (out/"expected.hex").read_text().split()],np.uint32).view(np.int32).reshape(4,3772)
    commands, tx, expected = [], bytearray(), []

    def send(message):
        assert len(message)
        commands.append(len(message))
        tx.extend(message)

    def idle(clocks=65000):
        commands.append(0x80000000|clocks)

    def hello(sequence):
        send(encode_packet(HELLO,sequence))
        expected.append((0xB0,sequence,CAPABILITY.pack(0,2,4,2,MODEL_ID,50000000,3072,0)))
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

    hello(0xFFFFFFFE)
    for i,sequence in enumerate((0xFFFFFFFF,0)):
        record = eye(i)
        send(eye_packets(record,sequence))
        expected.append((0xB2,sequence,(record,i+1,tuple(map(int,targets[i,-2:][::-1])))))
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
    expected.append((0xB2,701,(eye(3),1,tuple(map(int,targets[3,-2:][::-1])))))
    write_hex(out/"wire_inputs.hex",tx,2)
    write_hex(out/"wire_plan.hex",commands,8)
    (out/"wire_plan.vh").write_text(f"`define INPUT_BYTES {len(tx)}\n`define PLAN_STEPS {len(commands)}\n",encoding="ascii")
    return expected


def validate_wire(out, expected):
    reader = PacketReader()
    replies = reader.feed(bytes(int(x,16) for x in (out/"wire_outputs.hex").read_text().split()))
    if reader.bad_packets or reader.pending or len(replies)!=len(expected):
        raise RuntimeError(f"UART response count or CRC mismatch. Expected {len(expected)}, got {len(replies)}")
    for (kind,seq,payload),(want_kind,want_seq,want) in zip(replies,expected):
        if (kind,seq)!=(want_kind,want_seq):
            raise RuntimeError(f"Wrong reply type/sample: {kind:02X} {seq}")
        if kind==0xB2:
            identity,count,logits = want
            actual,cycle,active,service,stall,_ = decode_eye(payload,identity,count)
            if actual!=logits or cycle!=199041 or active!=175940 or service-cycle>1545:
                raise RuntimeError(f"UART hardware model or service mismatch at {seq}")
        elif payload!=want:
            raise RuntimeError(f"Invalid status/capability at {seq}")


def execute(command, out, log, timeout, env):
    with (out/log).open("w",encoding="utf-8") as stream:
        subprocess.run(command,cwd=out,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--iverilog")
    args = parser.parse_args()
    from simulator_tools import simulator_paths
    compiler, vvp, env = simulator_paths(args.iverilog)
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/"FPGA/rtl",out/"rtl")
    shutil.copytree(ROOT/"FPGA/generated",out/"generated")
    for name in ("inputs.hex","expected.hex"):
        shutil.copy2(ROOT/"RESEARCH/fixtures"/name,out)
    for name in ("tb_stream_cnn","tb_stream_wire"):
        shutil.copy2(ROOT/"RESEARCH"/(name+".v"),out)
    plan = wire_plan(out)
    for bench,lanes in (("tb_stream_cnn",4),("tb_stream_cnn",8),("tb_stream_wire",4)):
        serial = bench=="tb_stream_wire"
        params = [] if serial else [f"-P{bench}.LANES={lanes}"]
        rtl = ["stream_cnn"]
        if serial:
            rtl += ["stream_top","stream_controller","uart_rx","uart_tx","packet_rx","packet_tx","board_display","key_filter"]
        name = f"{bench}-p{lanes}"
        execute([str(compiler),"-g2001","-s",bench,*params,"-o",name+".vvp",
                 *(f"rtl/{n}.v" for n in rtl),bench+".v"],out,name+"-compile.log",120,env)
        execute([str(vvp),name+".vvp"],out,name+".log",900,env)
        log = (out/(name+".log")).read_text()
        if ("STREAM_WIRE_PASS" if serial else "STREAM_CNN_PASS") not in log or "FAIL" in log:
            raise RuntimeError(f"Failed simulation. See {out/(name+'.log')}")
        if serial:
            validate_wire(out,plan)
        print(f"PASS {name}",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
