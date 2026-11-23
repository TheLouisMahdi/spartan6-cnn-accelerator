"""ARMv7/NEON functional execution and an explicit, optimistic issue-work estimate.

Unicorn is an ISA emulator, NOT a cycle-accurate Cortex-A9 performance simulator.
The timing is a reproducible instruction-count model, never host execution time.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM, UC_HOOK_BLOCK
from unicorn.arm_const import (UC_CPU_ARM_CORTEX_A9, UC_ARM_REG_C1_C0_2,
    UC_ARM_REG_FPEXC, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_SP, UC_ARM_REG_LR)
from capstone import Cs, CS_ARCH_ARM, CS_MODE_ARM
from pretrained_eye import read_model

TIMING_KIND='ANALYTICAL_IDEAL_CACHE_ESTIMATE'
TRM='https://documentation-service.arm.com/static/5e8e176afd977155116a3c45'


def issue_work(instructions):
    """Serialized issue-work convention: integer=1, NEON D=1, Q=2 cycles.

    This deliberately simple convention excludes latency/dependency stalls and
    caches; it also excludes ARM/NEON dual issue. It is not a latency bound.
    FP32 NEON D/Q issue rates follow DDI0409I table 3-8. Other instructions use
    stated approximations, rather than invented hardware measurements.
    """
    histogram=Counter()
    cycles=0
    for ins in instructions:
        histogram[ins.mnemonic]+=1
        vector=ins.mnemonic.startswith('v')
        qregs='q' in ins.op_str
        if vector and ins.mnemonic.startswith(('vld','vst')):
            # NEON lists normally use D registers, even for a 128-bit transfer.
            import re
            ds=re.findall(r'\bd\d+\b',ins.op_str)
            cost=max(1,len(ds))
        else:
            cost=2 if vector and qregs else 1
        cycles+=cost
    return cycles,histogram


class CortexA9:
    threads=1
    timing_kind=TIMING_KIND
    backend='cortex-a9-neon'

    def __init__(self,directory):
        self.directory=Path(directory)
        self.build=json.loads((self.directory/'arm-build.json').read_text())
        binary=(self.directory/'eye.bin').read_bytes()
        if (hashlib.sha256(binary).hexdigest()!=self.build['binary_sha256'] or
            hashlib.sha256(read_model()).hexdigest()!=self.build['model_sha256']):
            raise ValueError('ARM executable/model SHA256 mismatch')
        self.uc=Uc(UC_ARCH_ARM,UC_MODE_ARM)
        self.uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_A9)
        self.uc.mem_map(0x10000,0x400000)
        self.uc.mem_write(self.build['load_address'],binary)
        self.uc.reg_write(UC_ARM_REG_C1_C0_2,0x00f00000)
        self.uc.reg_write(UC_ARM_REG_FPEXC,1<<30)
        self.input=0x200000
        self.output=0x201000
        self.end=0x3f0000
        self.blocks=Counter()
        self.decoded={}
        self.decoder=Cs(CS_ARCH_ARM,CS_MODE_ARM)
        self.last_host_ms=None
        self.profile=None
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='arm-neon')
        profile_path=self.directory/'timing-profile.json'
        if profile_path.is_file():
            self.profile=json.loads(profile_path.read_text())
            if self.profile['binary_sha256']!=self.build['binary_sha256']:
                raise ValueError('ARM timing profile binary mismatch')

    def _call(self,name,arg,trace=False):
        self.uc.reg_write(UC_ARM_REG_SP,0x3e0000)
        self.uc.reg_write(UC_ARM_REG_LR,self.end)
        self.uc.reg_write(UC_ARM_REG_R0,arg)
        handle=None
        if trace:
            self.blocks.clear()
            handle=self.uc.hook_add(UC_HOOK_BLOCK,lambda uc,address,size,data:self.blocks.update([(address,size)]))
        try:
            # A wall-time watchdog and the return PC check bound the call. An
            # additional instruction-count hook slows the normal live path.
            self.uc.emu_start(self.build['symbols'][name], self.end, timeout=10_000_000)
            from unicorn.arm_const import UC_ARM_REG_PC
            if self.uc.reg_read(UC_ARM_REG_PC)!=self.end:
                raise RuntimeError('ARM inference exceeded execution limit')
        finally:
            if handle is not None:
                self.uc.hook_del(handle)
        if not trace:
            return None
        cycles=0
        histogram=Counter()
        for (address,size),count in self.blocks.items():
            key=(address,size)
            if key not in self.decoded:
                self.decoded[key]=issue_work(self.decoder.disasm(bytes(self.uc.mem_read(address,size)),address))
            cost,hist=self.decoded[key]
            cycles+=cost*count
            histogram.update({k:v*count for k,v in hist.items()})
        return dict(issue_work_cycles=cycles,instructions=sum(histogram.values()),histogram=dict(histogram))

    def profile_input(self,pixels):
        self.uc.mem_write(self.input,np.ascontiguousarray(pixels,np.uint8).tobytes())
        prepare=self._call('prepare',self.input,True)
        cnn=self._call('cnn',self.output,True)
        return dict(prepare=prepare,cnn=cnn)

    def infer(self,pixels):
        if self.profile is None:
            raise ValueError('ARM timing profile missing; run tools/verify_arm_baseline.py first')
        if pixels.dtype!=np.uint8 or pixels.shape[1:]!=(3,32,32):
            raise ValueError('ARM expects uint8 NCHW 3x32x32 eye inputs')
        started=time.perf_counter_ns()
        result=[]
        for image in pixels:
            self.uc.mem_write(self.input,np.ascontiguousarray(image).tobytes())
            self._call('prepare',self.input)
            self._call('cnn',self.output)
            result.append(np.frombuffer(self.uc.mem_read(self.output,8),dtype='<f4').copy())
        self.last_host_ms=(time.perf_counter_ns()-started)/1e6
        scale=len(result)/self.build['frequency_hz']*1000
        return np.asarray(result),self.profile['prepare']['issue_work_cycles']*scale,self.profile['cnn']['issue_work_cycles']*scale

    @property
    def assumptions(self):
        return dict(timing_kind=TIMING_KIND,frequency_hz=800000000,cores=1,neon=True,
            instruction_source='actual compiled ARMv7 NEON binary, dynamic basic-block counts',
            timing_model='serialized issue work: integer 1; NEON D 1; NEON Q 2; NEON load/store D-register count',
            excluded=['cache/TLB misses','DRAM','instruction dependencies and latency stalls','branch misprediction',
                      'ARM/NEON dual issue','out-of-order scheduling','OS','camera/landmarks','host emulator overhead'],
            interpretation='optimistic instruction-work estimate, not a latency bound or measured A9 speed',source=TRM)

    def close(self):
        self.executor.shutdown(wait=True)
