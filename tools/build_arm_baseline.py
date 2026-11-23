"""Compile the selected model for one Cortex-A9 core with real NEON instructions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'PC'))
from pretrained_eye import read_model,network,NODES,SHAPES


def build(output,compiler):
    output.mkdir(parents=True,exist_ok=False)
    raw=read_model()
    net=network(raw)
    lines=[]
    for i,(node,shape) in enumerate(zip(NODES,SHAPES)):
        blobs=net.getLayer(net.getLayerId('onnx_node_output_0!'+node)).blobs
        for name,values in ((f'w{i}',blobs[0]),(f'b{i}',blobs[1] if len(blobs)>1 else np.zeros(shape[0],np.float32))):
            words=[]
            for v in np.asarray(values,np.float32).ravel():
                word=f'{float(v):.9e}f'
                words.append(word)
            lines.append(f'static const float {name}[{len(words)}] __attribute__((aligned(16)))={{'+','.join(words)+'};')
    (output/'weights.h').write_text('\n'.join(lines)+'\n')
    source=ROOT/'PC/arm/eye_neon.c'
    (output/'memory.ld').write_text('ENTRY(infer)\nSECTIONS { . = 0x10000; .text : { *(.text*) } .rodata : { *(.rodata*) } .data : { *(.data*) } .bss (NOLOAD) : { *(.bss*) *(COMMON) } }\n')
    flags=['-O3','-mcpu=cortex-a9','-mfpu=neon','-mfloat-abi=hard','-marm','-ffast-math','-ffreestanding','-fno-builtin','-nostdlib',
           '-fno-unwind-tables','-fno-asynchronous-unwind-tables','-I.','-Wl,-T,memory.ld',os.path.relpath(source,output),'-o','eye.elf']
    with (output/'compile.log').open('w') as log:
        subprocess.run([str(compiler),*flags],cwd=output,check=True,stdout=log,stderr=subprocess.STDOUT)
    objcopy=compiler.with_name('arm-none-eabi-objcopy.exe')
    nm=compiler.with_name('arm-none-eabi-nm.exe')
    dump=compiler.with_name('arm-none-eabi-objdump.exe')
    subprocess.run([str(objcopy),'-O','binary',str(output/'eye.elf'),str(output/'eye.bin')],check=True)
    symbols={}
    for line in subprocess.check_output([str(nm),'-n',str(output/'eye.elf')],text=True).splitlines():
        parts=line.split()
        if len(parts)==3:
            symbols[parts[2]]=int(parts[0],16)
    disassembly=subprocess.check_output([str(dump),'-d',str(output/'eye.elf')],text=True)
    (output/'disassembly.txt').write_text(disassembly)
    assert 'vmla.f32' in disassembly,'No NEON multiply-accumulate instructions were generated'
    record=dict(status='PASS',model_sha256=hashlib.sha256(raw).hexdigest(),compiler=str(compiler),
                compiler_version=subprocess.check_output([str(compiler),'--version'],text=True).splitlines()[0],
                flags=flags,cpu='Cortex-A9',cores=1,frequency_hz=800000000,neon=True,precision='FP32',
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),binary_sha256=hashlib.sha256((output/'eye.bin').read_bytes()).hexdigest(),
                load_address=0x10000,symbols=symbols)
    (output/'arm-build.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('status','model_sha256','cpu','frequency_hz','neon','binary_sha256')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compiler',type=Path,required=True)
    a=p.parse_args()
    build(a.output.resolve(),a.compiler.resolve())
