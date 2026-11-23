"""Presentation view; all timing values come from the current live session."""
from collections import deque
import statistics
import time

import cv2
import numpy as np

TEXT=(232,238,245)
MUTED=(151,169,188)
CPU=(250,177,101)
FPGA=(133,226,108)
AMBER=(92,190,250)
PANEL=(32,41,54)


def label(image, text, x, y, size=.6, color=TEXT, thickness=1):
    cv2.putText(image,str(text),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)


def state_color(value):
    return FPGA if value=='OPEN' else (102,139,255) if value=='CLOSED' else MUTED


class LivePresentation:
    def __init__(self,supervisor=None):
        self.samples=deque(maxlen=60)
        self.display_times=deque(maxlen=60)
        self.warmup=3
        self.supervisor=supervisor
        self.window_initialized=False

    def update(self,row,now=None):
        self.display_times.append(time.perf_counter() if now is None else now)
        valid=(row.get('compared_eyes')==2 and not row.get('stale') and not row.get('error')
               and all(row.get(k) is not None for k in ('cpu_model_batch_ms','cpu_request_batch_ms',
                         'fpga_kernel_batch_ms','fpga_request_batch_ms')))
        if valid:
            if self.warmup:
                self.warmup-=1
            else:
                self.samples.append({k:float(row[k]) for k in ('cpu_model_batch_ms','cpu_request_batch_ms',
                                    'fpga_kernel_batch_ms','fpga_request_batch_ms')})

    def medians(self):
        return {key:statistics.median(r[key] for r in self.samples) for key in self.samples[0]} if self.samples else {}

    def render(self,frame,row,mode):
        self.update(row)
        a9=row.get('cpu_target')=='cortex-a9'
        processor='A9' if a9 else 'CPU'
        canvas=np.full((820,1420,3),(18,24,33),np.uint8)
        label(canvas,'SPARTAN-6  /  LIVE EYE CNN',24,35,.85,TEXT,2)
        split = row.get('split_eyes', False)
        subtitle = 'Left eye on A9 / right eye on P8' if split else 'Webcam -> same eye crops -> '+('ARM NEON emulation + physical FPGA' if a9 else 'native CPU + physical FPGA')
        label(canvas,subtitle,24,60,.5,MUTED)
        label(canvas,'LIVE',1309,35,.65,FPGA,2)
        image=frame.preview.copy()
        for side,box in (frame.boxes or {}).items():
            x0,y0,x1,y1=box
            value=row.get(side+'_state','UNAVAILABLE')
            color=state_color(value)
            cv2.rectangle(image,(x0,y0),(x1-1,y1-1),color,3)
            text=f'{side.upper()}  {value}'
            (tw,th),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.62,2)
            ty=max(th+10,y0-8)
            cv2.rectangle(image,(x0,ty-th-6),(min(image.shape[1]-1,x0+tw+10),ty+5),(18,24,33),-1)
            label(image,text,x0+4,ty,.62,color,2)
        if not frame.boxes:
            label(image,'NO FACE / EYES - look towards the camera',20,40,.75,AMBER,2)
        video=cv2.resize(image,(900,round(image.shape[0]*900/image.shape[1])),interpolation=cv2.INTER_AREA)
        if video.shape[0]>510:
            video=cv2.resize(video,(round(video.shape[1]*510/video.shape[0]),510))
        canvas[78:78+video.shape[0],18:18+video.shape[1]]=video
        adjustment=frame.adjustment or {}
        if adjustment:
            roll=adjustment.get('roll_deg')
            angle=f'{roll:+.1f} deg' if roll is not None else '--'
            message=adjustment.get('reason') or adjustment['status']
            label(canvas,f'ADJUSTMENT: {message} | roll {angle} | {adjustment["profile"]}',26,587,.43,AMBER)
        age=row.get('frame_age_ms')
        times=self.display_times
        fps=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else None
        age_text=f'{age:.1f} ms' if age is not None else '--'
        fps_text=f'{fps:.1f}' if fps is not None else '--'
        label(canvas,f'Frame age: {age_text}     Live display: {fps_text} frames/s',26,610,.57,MUTED)
        for i,side in enumerate(('left','right')):
            x=18+i*456
            cv2.rectangle(canvas,(x,630),(x+438,795),PANEL,-1)
            label(canvas,'SUBJECT '+side.upper(),x+14,654,.55,TEXT,2)
            pixels=frame.eyes[i]
            if pixels is not None:
                crop=cv2.resize(np.ascontiguousarray(pixels.transpose(1,2,0)),(112,112),interpolation=cv2.INTER_NEAREST)
                canvas[668:780,x+14:x+126]=crop
            else:
                label(canvas,'NO ROI',x+22,730,.5,MUTED)
            label(canvas,'Exact CNN input: 32 x 32 BGR',x+140,680,.43,MUTED)
            if split:
                label(canvas,'A9' if i==0 else 'P8',x+140,730,.62,CPU if i==0 else FPGA,2)
                value=row.get(side+'_state','UNAVAILABLE')
                label(canvas,value,x+215,730,.57,state_color(value),2)
                continue
            for dy,prefix,color in ((35,'CPU',CPU),(72,'FPGA',FPGA)):
                value=row.get(('cpu_'+side+'_state') if prefix=='CPU' else side+'_state','UNAVAILABLE')
                label(canvas,processor if prefix=='CPU' else prefix,x+140,680+dy,.58,color,2)
                label(canvas,value,x+218,680+dy,.57,state_color(value),2)

        x=940
        cv2.rectangle(canvas,(x,78),(1402,795),PANEL,-1)
        if split:
            label(canvas,'PARALLEL EYE INFERENCE',x+20,120,.70,TEXT,2)
            label(canvas,'CNN compute per pair / ideal overlap',x+20,160,.50,MUTED)
            for y,title,key,color in (
                (236,'A9 only / estimate','cpu_only_pair_estimate_ms',CPU),
                (320,'A9 + P8 / estimate','hybrid_pair_estimate_ms',FPGA),
                (456,'P8 UART request / measured','fpga_request_batch_ms',TEXT),
                (540,'Host dispatch to join / measured','inference_envelope_ms',TEXT)):
                label(canvas,title,x+20,y-28,.52,color)
                value=row.get(key)
                label(canvas,f'{value:.3f} ms' if value is not None else '--',x+20,y+4,.73,color,2)
            label(canvas,'Compute estimates exclude host and link time.',x+20,376,.43,MUTED)
            label(canvas,f'Observed blinks: {row.get("hybrid_observed_blinks",0)}',x+20,655,.58,TEXT,2)
            label(canvas,'A9: 1 core / 800 MHz / FP32 NEON',x+20,720,.48,CPU)
            label(canvas,mode+' / 50 MHz',x+20,760,.48,FPGA)
            return canvas
        label(canvas,'SAME-FRAME COMPARISON',x+20,111,.67,TEXT,2)
        label(canvas,'Two eyes / one frame / identical CNN weights',x+20,139,.46,MUTED)
        label(canvas,processor,x+177,188,.74,CPU,2)
        label(canvas,'FPGA',x+318,188,.74,FPGA,2)
        label(canvas,'NEON FP32' if a9 else 'FP32',x+162,213,.41,CPU)
        label(canvas,'fixed point',x+310,213,.45,FPGA)
        label(canvas,'ESTIMATE' if a9 else 'MEASURED',x+166,234,.37,AMBER if a9 else CPU)
        label(canvas,'MEASURED',x+310,234,.37,FPGA)
        m=self.medians()
        active=(row.get('compared_eyes')==2 and not row.get('stale') and not row.get('error'))
        for title,cy,fy,y in (('CNN kernel','cpu_model_batch_ms','fpga_kernel_batch_ms',272),
                             ('ROI compute / UART request' if a9 else 'ROI request','cpu_request_batch_ms','fpga_request_batch_ms',342)):
            label(canvas,title,x+20,y-19,.53,TEXT)
            for key,dx,color in ((cy,170,CPU),(fy,310,FPGA)):
                label(canvas,f'{m[key]:.3f}' if key in m else '--',x+dx,y,.77,color,2)
                label(canvas,'ms / frame',x+dx,y+23,.39,MUTED)
        label(canvas,'A9: ideal-cache issue model; not hardware time.' if a9 else 'ROI request includes upload + reply for FPGA.',x+20,401,.43,AMBER if a9 else MUTED)
        label(canvas,'Kernel uses actual board cycles at 50 MHz.',x+20,425,.44,MUTED)
        label(canvas,'Cortex-A9 / 1 core / 800 MHz / NEON' if a9 else f'CPU: OpenCV DNN / {row.get("cpu_threads") or "--"} threads',x+20,460,.48,CPU)
        label(canvas,mode+' / UART 1 Mbaud',x+20,488,.50,FPGA)
        if m:
            ratio=m['fpga_kernel_batch_ms']/m['cpu_model_batch_ms'] if m['cpu_model_batch_ms']>0 else None
            if ratio:
                text=(f'FPGA / A9 kernel: {ratio:.2f}x (est.)' if a9 else (f'CPU kernel: {ratio:.1f}x faster' if ratio>=1 else f'FPGA kernel: {1/ratio:.1f}x faster'))
                label(canvas,text,x+20,542,.57,TEXT,2)
            ratio=m['fpga_request_batch_ms']/m['cpu_request_batch_ms'] if m['cpu_request_batch_ms']>0 else None
            if ratio and not a9:
                label(canvas,f'CPU request: {ratio:.1f}x faster' if ratio>=1 else f'FPGA request: {1/ratio:.1f}x faster',x+20,574,.55,MUTED)
            if a9:
                label(canvas,'No cache, dependency, OS or branch stalls.',x+20,574,.43,AMBER)
        else:
            label(canvas,'Warming up - show both eyes to the camera',x+20,542,.45,AMBER)
        label(canvas,f'Rolling median: {len(self.samples)} valid paired frames',x+20,625,.48,MUTED)
        label(canvas,'First 3 paired frames excluded as warm-up.',x+20,652,.44,MUTED)
        label(canvas,('A9 ESTIMATE + FPGA MEASURED' if a9 else 'LIVE MEASUREMENT') if active else 'WAITING FOR TWO EYES',x+20,699,.49,FPGA if active else AMBER,2)
        label(canvas,f'Blinks: {processor} {row.get("cpu_observed_blinks",0)} / FPGA {row.get("fpga_observed_blinks",0)}',x+20,726,.53,TEXT)
        label(canvas,f'Long closures: {processor} {row.get("cpu_long_closures",0)} / FPGA {row.get("fpga_long_closures",0)}',x+20,750,.45,MUTED)
        label(canvas,'Q / Esc: exit  |  Counts use sampled states',x+20,779,.43,MUTED)
        if self.supervisor:
            message,remaining,count=self.supervisor.status()
            cv2.rectangle(canvas,(18,78),(918,154),(15,20,30),-1)
            label(canvas,message,32,108,.64,AMBER,2)
            label(canvas,f'{remaining:.0f}s remaining in stage  |  {count} labeled eye samples',32,139,.53,TEXT)
        return canvas
