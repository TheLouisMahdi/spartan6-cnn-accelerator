"""Geometric eye alignment and conservative input-quality checks.

Profile selection is explicit; this module does not identify a person or infer
ground-truth eye labels. A changed camera requires a fresh labeled check.
"""
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
from pretrained_eye import read_model

VERSION='eye-square-roll-v2'
DEFAULTS=dict(max_roll_deg=35.,max_yaw_deg=40.,max_pitch_deg=35.,roll_deadband_deg=3.,
              min_eye_span_px=12.,min_face_focus=12.,min_face_mean=25.,max_face_mean=240.)


def aligned_eye(frame,landmarks,corners,deadband=3.,shared_roll=None):
    height,width=frame.shape[:2]
    points=sorted([(landmarks[i].x*width,landmarks[i].y*height) for i in corners])
    p,q=np.asarray(points,np.float32)
    if not np.isfinite([p,q]).all():
        return None,None,None,None
    span=float(np.linalg.norm(q-p))
    angle=math.degrees(math.atan2(q[1]-p[1],q[0]-p[0]))
    if shared_roll is not None:
        angle=float(shared_roll)
    if span<1:
        return None,None,angle,span
    from capture import color_eye_rois, EYE_CORNERS
    if abs(angle)<=deadband:
        side=next(k for k,v in EYE_CORNERS.items() if v==corners)
        rois,boxes=color_eye_rois(frame,landmarks,return_boxes=True,square=True)
        return rois.get(side),boxes.get(side),angle,span
    center=(p+q)/2
    ex=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))])
    ey=np.array([-ex[1],ex[0]])
    half=span*1.6/2
    quad=np.array([center-half*ex-half*ey,center+half*ex-half*ey,
                   center-half*ex+half*ey,center+half*ex+half*ey],np.float32)
    if (quad[:,0].min()<0 or quad[:,1].min()<0 or quad[:,0].max()>=width or quad[:,1].max()>=height):
        return None,None,angle,span
    transform=cv2.getAffineTransform(quad[:3],np.array([[0,0],[31,0],[0,31]],np.float32))
    roi=cv2.warpAffine(frame,transform,(32,32),flags=cv2.INTER_LINEAR)
    box=(int(np.floor(quad[:,0].min())),int(np.floor(quad[:,1].min())),
         int(np.ceil(quad[:,0].max()))+1,int(np.ceil(quad[:,1].max()))+1)
    return roi,box,angle,span


class Adjustment:
    def __init__(self,profile,camera_key):
        self.path=Path(profile)
        self.profile=json.loads(self.path.read_text())
        if self.profile['model_sha256']!=hashlib.sha256(read_model()).hexdigest():
            raise ValueError('Selected person profile does not match the active model')
        self.limits={**DEFAULTS,**self.profile.get('limits',{})}
        self.camera_key=camera_key
        self.camera_match=self.profile.get('camera_key')==camera_key
        self.seen=set()

    def extract(self,frame,result):
        from capture import EYE_CORNERS
        info=dict(profile=self.profile['id'],preprocessing=VERSION,camera_match=self.camera_match,
                  status='NO_FACE',reason='NO_FACE',yaw_deg=None,pitch_deg=None,roll_deg=None)
        if not result.face_landmarks:
            return {},{},info
        landmarks=result.face_landmarks[0]
        limits=self.limits
        h,w=frame.shape[:2]
        xy=np.array([(p.x*w,p.y*h) for p in landmarks])
        if not np.isfinite(xy).all():
            info['reason']='INVALID_LANDMARKS'
            return {},{},info
        x0,y0=np.maximum(np.floor(xy.min(0)),0).astype(int)
        x1,y1=np.minimum(np.ceil(xy.max(0)),[w,h]).astype(int)
        face=frame[y0:y1,x0:x1]
        if not face.size:
            return {},{},info
        gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
        focus=float(cv2.Laplacian(gray,cv2.CV_64F).var())
        brightness=float(gray.mean())
        info.update(face_focus=focus,face_brightness=brightness)
        reason=None
        if focus<limits['min_face_focus']:
            reason='BLUR - hold still / focus camera'
        elif not limits['min_face_mean']<=brightness<=limits['max_face_mean']:
            reason='LIGHT - adjust illumination'
        matrices=getattr(result,'facial_transformation_matrixes',[])
        if len(matrices):
            matrix=np.asarray(matrices[0])[:3,:3]
            u,_,vt=np.linalg.svd(matrix)
            r=u@vt
            yaw=math.degrees(math.atan2(r[0,2],r[2,2]))
            pitch=math.degrees(math.atan2(-r[1,2],math.hypot(r[0,2],r[2,2])))
            info.update(yaw_deg=yaw,pitch_deg=pitch)
            if abs(yaw)>limits['max_yaw_deg'] or abs(pitch)>limits['max_pitch_deg']:
                reason='POSE - face camera more directly'
        rois,boxes={},{}
        angles=[]
        centers=sorted([np.mean([(landmarks[i].x*w,landmarks[i].y*h) for i in corners],axis=0) for corners in EYE_CORNERS.values()],key=lambda p:p[0])
        delta=centers[1]-centers[0]
        shared_roll=math.degrees(math.atan2(delta[1],delta[0]))
        for side,corners in EYE_CORNERS.items():
            roi,box,angle,span=aligned_eye(frame,landmarks,corners,limits['roll_deadband_deg'],shared_roll)
            if angle is not None:
                angles.append(angle)
            if roi is not None and span>=limits['min_eye_span_px'] and abs(angle)<=limits['max_roll_deg']:
                rois[side],boxes[side]=roi,box
        if angles:
            info['roll_deg']=float(np.mean(angles))
        if reason:
            rois,boxes={},{}
        info['reason']=reason or ('DISTANCE / EDGE / ROLL - reposition' if len(rois)!=2 else '')
        info['status']='QUALITY_REJECTED' if reason or len(rois)!=2 else ('ALIGNED_NEEDS_CHECK' if any(abs(a)>3 for a in angles) else 'FRONTAL_PROFILE')
        if not self.camera_match:
            info['status']='CAMERA_CHANGED_NEEDS_CHECK'
        # Save camera geometry/identity once per configuration, with no face images.
        signature=(w,h,self.camera_key)
        if signature not in self.seen:
            self.seen.add(signature)
            record=dict(profile=info['profile'],camera_key=self.camera_key,width=w,height=h,
                        preprocessing=VERSION,limits=limits,model_sha256=self.profile['model_sha256'],
                        camera_match=self.camera_match,validation_status='PENDING_LABELED_CONDITION_CHECK')
            destination=self.path.parent/'camera-configurations'
            destination.mkdir(exist_ok=True)
            key=hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:12]
            (destination/(key+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        return rois,boxes,info
