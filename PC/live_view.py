"""Presentation view; all timing values come from the current live session."""
from collections import deque
import statistics
import time

import cv2
import numpy as np
from developer_view import DeveloperView
from monitor_text import draw_text, text_size

TEXT=(232,238,245)
MUTED=(151,169,188)
CPU=(250,177,101)
FPGA=(133,226,108)
AMBER=(92,190,250)
PANEL=(32,41,54)

PORCELAIN = (250, 246, 242)
IVORY = (252, 252, 255)
INDIGO = (78, 52, 36)
LAPIS = (138, 108, 76)
MIST = (228, 217, 204)
GLAZE = (249, 239, 226)
PISTACHIO = (230, 241, 226)
POMEGRANATE = (235, 226, 250)
VERDIGRIS = (90, 107, 50)
ROSE = (100, 58, 134)
RUN_MODES = {1: "Split eyes", 2: "Compare both eyes", 3: "Cortex-A7 reference", 4: "FPGA only"}


def label(image, text, x, y, size=.6, color=TEXT, thickness=1):
    draw_text(image, text, x, y, size, color, thickness)


def state_color(value):
    return FPGA if value=='OPEN' else (102,139,255) if value=='CLOSED' else MUTED


def rounded(image, left, top, right, bottom, radius, color):
    cv2.rectangle(image, (left + radius, top), (right - radius, bottom), color, -1)
    cv2.rectangle(image, (left, top + radius), (right, bottom - radius), color, -1)
    for x in (left + radius, right - radius):
        for y in (top + radius, bottom - radius):
            cv2.circle(image, (x, y), radius, color, -1, cv2.LINE_AA)


def centered(image, text, center, baseline, size, color, thickness=1):
    width, _ = text_size(text, size, thickness)
    label(image, text, center - width // 2, baseline, size, color, thickness)


def sticker_pose(row):
    fatigue = row.get('fatigue')
    if fatigue == 'FATIGUED':
        return 'sleepy'
    if fatigue == 'NOT_FATIGUED':
        return 'blink' if row.get('closed_eyes') else 'bright'
    return 'focus' if fatigue == 'ACQUIRING' else 'search'


def face_sticker(image, x, y, pose, accent):
    """Small vector-drawn expressions that work without an emoji font."""
    cv2.circle(image, (x+2, y+5), 72, MIST, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 72, IVORY, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 61, (203, 227, 248), -1, cv2.LINE_AA)
    for offset in (-37, 37):
        cv2.ellipse(image, (x+offset, y+12), (10, 6), 0, 0, 360, (188, 200, 242), -1, cv2.LINE_AA)
    for index, offset in enumerate((-24, 24)):
        eye = x + offset
        if pose == 'sleepy' or (pose == 'blink' and index == 1):
            cv2.ellipse(image, (eye, y-14), (12, 7), 0, 12, 170, INDIGO, 3, cv2.LINE_AA)
        elif pose == 'focus':
            cv2.ellipse(image, (eye, y-8), (6, 9), 0, 0, 360, INDIGO, -1, cv2.LINE_AA)
            tilt = -3 if index == 0 else 3
            cv2.line(image, (eye-9, y-24-tilt), (eye+9, y-24+tilt), accent, 3, cv2.LINE_AA)
        else:
            pupil_x = eye + (4 if pose == 'search' else 0)
            cv2.ellipse(image, (pupil_x, y-12), (7, 11), 0, 0, 360, INDIGO, -1, cv2.LINE_AA)
            cv2.circle(image, (pupil_x+2, y-16), 2, IVORY, -1, cv2.LINE_AA)
    if pose in ('bright', 'blink'):
        cv2.ellipse(image, (x, y+15), (18, 15), 0, 10, 170, INDIGO, 3, cv2.LINE_AA)
    elif pose in ('sleepy', 'search'):
        axes = (10, 14) if pose == 'sleepy' else (6, 7)
        cv2.ellipse(image, (x, y+22), axes, 0, 0, 360, accent, -1, cv2.LINE_AA)
    else:
        cv2.line(image, (x-11, y+23), (x+11, y+23), INDIGO, 3, cv2.LINE_AA)


def exhibition_view(frame, row, processor, board):
    canvas = np.full((820, 1420, 3), PORCELAIN, np.uint8)
    cv2.rectangle(canvas, (0, 0), (1419, 8), LAPIS, -1)
    label(canvas, 'Fatigue monitor', 40, 69, 1.45, INDIGO, 3)
    split = row.get('split_eyes')
    engine_title = f'{processor} + Spartan-6 {board}' if split else f'Spartan-6 {board} / both eyes'
    label(canvas, f'Live camera   /   {engine_title}', 42, 103, .63, LAPIS, 1)
    run_mode = row.get('run_mode')
    if run_mode in RUN_MODES:
        label(canvas, f'{run_mode:02d}   {RUN_MODES[run_mode]}', 878, 59, .79, INDIGO, 2)
    if run_mode == 3:
        latency = row.get('pipeline_ms')
        label(canvas, 'Capture to decision', 878, 103, .55, LAPIS)
        label(canvas, '-- ms' if latency is None else f'{latency:.2f} ms', 1120, 103, .78, VERDIGRIS, 2)

    rounded(canvas, 36, 132, 822, 626, 22, MIST)
    rounded(canvas, 38, 134, 820, 624, 21, INDIGO)
    image = frame.preview.copy()
    for side, (x0, y0, x1, y1) in (frame.boxes or {}).items():
        value = row.get(side + '_state')
        color = POMEGRANATE if value == 'CLOSED' else PISTACHIO if value == 'OPEN' else GLAZE
        cv2.rectangle(image, (x0, y0), (x1-1, y1-1), color, 2, cv2.LINE_AA)
    scale = min(752 / image.shape[1], 462 / image.shape[0])
    video = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    left, top = (858 - video.shape[1]) // 2, (758 - video.shape[0]) // 2
    canvas[top:top+video.shape[0], left:left+video.shape[1]] = video

    for index, side in enumerate(('left', 'right')):
        x = 36 + 402 * index
        rounded(canvas, x, 648, x + 384, 749, 18, IVORY)
        pixels = frame.eyes[index]
        if pixels is not None:
            thumb = cv2.resize(np.ascontiguousarray(pixels.transpose(1, 2, 0)), (64, 64))
            canvas[667:731, x+18:x+82] = thumb
        else:
            rounded(canvas, x+18, 667, x+81, 730, 10, GLAZE)
        engine = processor if index == 0 and split else f'FPGA {board}'
        label(canvas, f'{side.title()} eye  /  {engine}', x+100, 682, .53, LAPIS)
        value = row.get(side + '_state', 'UNAVAILABLE')
        color = ROSE if value == 'CLOSED' else VERDIGRIS if value == 'OPEN' else LAPIS
        label(canvas, value.title(), x+100, 716, .83, color, 2)
        if run_mode == 2:
            label(canvas, f'CPU  {row.get("cpu_"+side+"_state","UNAVAILABLE").title()}', x+250, 715, .42, LAPIS)
        elif row.get(side + '_landmark_correction'):
            label(canvas, 'Landmark check', x+253, 715, .42, LAPIS)

    rounded(canvas, 846, 132, 1384, 749, 22, IVORY)
    label(canvas, 'Fatigue result', 877, 185, .86, INDIGO, 2)
    status, color, fill, hint = {
        'FATIGUED': ('Fatigued', ROSE, POMEGRANATE, ''),
        'NOT_FATIGUED': ('Not fatigued', VERDIGRIS, PISTACHIO, ''),
        'ACQUIRING': ('Getting ready', LAPIS, GLAZE, 'Hold both eyes in view'),
        'UNAVAILABLE': ('Waiting for eyes', LAPIS, GLAZE, 'Face the camera'),
    }.get(row.get('fatigue'), ('Waiting for eyes', LAPIS, GLAZE, 'Face the camera'))
    rounded(canvas, 875, 210, 1355, 512, 20, fill)
    center = 1115
    face_sticker(canvas, center, 317, sticker_pose(row), color)
    verdict = row.get('fatigue') in ('FATIGUED', 'NOT_FATIGUED')
    centered(canvas, status, center, 455, 1.48 if verdict else 1.18, color, 3)
    if hint:
        centered(canvas, hint, center, 487, .57, color)

    for x, title, metric, scale_label in ((875, 'PERCLOS', 'perclos', 'P80 / 60 s'),
                                          (1122, 'Fatigue trend', 'fatigue_trend', 'Smoothed EYEMEAN')):
        rounded(canvas, x, 532, x+233, 680, 16, GLAZE)
        label(canvas, title, x+17, 563, .53, LAPIS)
        value = row.get(metric)
        label(canvas, '--' if value is None else f'{value:.1%}', x+17, 619, 1.25, INDIGO, 2)
        label(canvas, scale_label, x+17, 656, .48, LAPIS)
    if row.get('ocular_status'):
        label(canvas, row['ocular_status'], 883, 719, .51, LAPIS)
    label(canvas, 'F  Full screen     T  Developer tools     Q / Esc  Close', 40, 792, .54, LAPIS)
    if run_mode in RUN_MODES:
        label(canvas, '1 Split    2 Compare    3 Cortex-A7    4 FPGA', 860, 792, .51, LAPIS)
    return canvas


class LivePresentation:
    def __init__(self,supervisor=None, *, dev_tools=False):
        self.samples=deque(maxlen=60)
        self.display_times=deque(maxlen=60)
        self.warmup=3
        self.supervisor=supervisor
        self.window_initialized=False
        self.fullscreen = False
        self.requested_mode = None
        self.developer = DeveloperView(dev_tools)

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
        board = f"P{row['fpga_lanes']}" if row.get('fpga_lanes') else 'FPGA'
        if row.get('exhibition', row.get('split_eyes')):
            return exhibition_view(frame, row, processor, board)
        canvas=np.full((820,1420,3),(18,24,33),np.uint8)
        label(canvas,'SPARTAN-6  /  LIVE EYE CNN',24,35,.85,TEXT,2)
        subtitle = 'Webcam -> same eye crops -> '+('ARM NEON emulation + physical FPGA' if a9 else 'native CPU + physical FPGA')
        label(canvas,subtitle,24,60,.5,MUTED)
        label(canvas,'LIVE',1309,35,.65,FPGA,2)
        image=frame.preview.copy()
        for side,box in (frame.boxes or {}).items():
            x0,y0,x1,y1=box
            value=row.get(side+'_state','UNAVAILABLE')
            color=state_color(value)
            cv2.rectangle(image,(x0,y0),(x1-1,y1-1),color,3)
            text=f'{side.upper()}  {value}'
            tw,th=text_size(text,.62,2)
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
            for dy,prefix,color in ((35,'CPU',CPU),(72,'FPGA',FPGA)):
                value=row.get(('cpu_'+side+'_state') if prefix=='CPU' else side+'_state','UNAVAILABLE')
                label(canvas,processor if prefix=='CPU' else prefix,x+140,680+dy,.58,color,2)
                label(canvas,value,x+218,680+dy,.57,state_color(value),2)

        x=940
        cv2.rectangle(canvas,(x,78),(1402,795),PANEL,-1)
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
