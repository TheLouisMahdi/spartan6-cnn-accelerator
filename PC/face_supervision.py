"""Local, explicitly instructed eye-state samples with recording-block splits."""
import hashlib
import json
from pathlib import Path
from threading import Thread, Lock
import time

import cv2
import numpy as np


class FaceSupervision:
    phases=[('train',0),('train',1),('train',0),('train',1),('val',0),('val',1),('test',0),('test',1)]

    def __init__(self,directory):
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=False)
        self.started=None
        self.phase=-2
        self.records=[]
        self.last_sample=-1.
        self.done=False
        self.lock=Lock()
        self.message='GUIDED TEST: press D to begin'
        self.remaining=0
        self.preprocessing='square'

    @staticmethod
    def sound(closed):
        def play():
            try:
                import winsound
                for _ in range(2 if closed else 1):
                    winsound.Beep(1200 if closed else 700,160)
                    time.sleep(.08)
            except (ImportError,RuntimeError):
                pass
        Thread(target=play,daemon=True).start()

    def start(self):
        with self.lock:
            if self.started is None:
                self.started=time.perf_counter()
                self.message='GET READY: eyes OPEN, face camera'

    def observe(self,frame,bgr):
        if self.done:
            return
        if self.started is None:
            if (self.directory/'START').is_file():
                self.start()
            else:
                return
        now=time.perf_counter()
        elapsed=now-self.started
        if elapsed<5:
            self.remaining=5-elapsed
            return
        phase=int((elapsed-5)//6)
        if phase>=len(self.phases):
            self.finish()
            return
        split,target=self.phases[phase]
        age=(elapsed-5)-phase*6
        self.remaining=6-age
        if phase!=self.phase:
            self.phase=phase
            self.sound(target==1)
        self.message=f'{"CLOSE BOTH EYES - NO HAND" if target else "OPEN BOTH EYES"}  [{phase+1}/8]'
        if age<2 or now-self.last_sample<.2:
            return
        self.last_sample=now
        for side,pixels in enumerate(frame.eyes):
            name=('left','right')[side]
            box=(frame.boxes or {}).get(name)
            if pixels is None or box is None:
                continue
            if frame.adjustment:
                square=pixels.copy()
                self.preprocessing=frame.adjustment['preprocessing']
            else:
                x0,y0,x1,y1=box
                width=x1-x0
                center=(y0+y1)/2
                sy0=round(center-width/2)
                sy1=sy0+width
                if sy0<0 or sy1>bgr.shape[0]:
                    continue
                square=np.ascontiguousarray(cv2.resize(bgr[sy0:sy1,x0:x1],(32,32),interpolation=cv2.INTER_LINEAR).transpose(2,0,1))
            self.records.append((pixels.copy(),square,target,split,phase,frame.id,frame.capture_ns,side))

    def finish(self):
        if self.done:
            return
        self.done=True
        if not self.records:
            self.message='TEST FAILED: no visible eye samples'
            return
        arrays=dict(pixels=np.stack([r[0] for r in self.records]),square_pixels=np.stack([r[1] for r in self.records]),
                    labels=np.array([r[2] for r in self.records],np.int64),split=np.array([r[3] for r in self.records]),
                    block=np.array([r[4] for r in self.records],np.int64),frame_id=np.array([r[5] for r in self.records],np.uint32),
                    capture_ns=np.array([r[6] for r in self.records],np.uint64),side=np.array([r[7] for r in self.records],np.uint8))
        path=self.directory/'dataset.npz'
        np.savez_compressed(path,**arrays)
        counts={s:{str(y):int(np.sum((arrays['split']==s)&(arrays['labels']==y))) for y in (0,1)} for s in ('train','val','test')}
        complete=all(n>=10 for split in counts.values() for n in split.values())
        record=dict(status='PASS_COLLECTION' if complete else 'INSUFFICIENT_SAMPLES',samples=len(self.records),counts=counts,
                    labels={'0':'OPEN','1':'CLOSED'},label_source='User-followed timed instructions; no model-predicted labels',
                    split_policy='Separate recording blocks; no random adjacent-frame split',
                    variants={'pixels':'Original 2:1 ROI stretched to square','square_pixels':'Same center and width; square ROI'},
                    preprocessing=self.preprocessing,
                    dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (self.directory/'collection.json').write_text(json.dumps(record,indent=2)+'\n')
        self.message='COLLECTION SAVED - eyes OPEN' if complete else 'MORE SAMPLES NEEDED - eyes OPEN'
        self.sound(False)

    def status(self):
        return self.message,self.remaining,len(self.records)
