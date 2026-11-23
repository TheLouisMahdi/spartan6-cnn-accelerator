"""Geometry and rejection contracts, independent of a person's eye labels."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'PC'))
from adjustment import Adjustment,aligned_eye
from capture import color_eye_rois,EYE_CORNERS


def landmarks():
    values=[SimpleNamespace(x=.5,y=.5) for _ in range(478)]
    for i,x,y in ((263,220,110),(362,180,110),(33,80,110),(133,120,110),(0,160,60),(1,160,180)):
        values[i]=SimpleNamespace(x=x/320,y=y/240)
    return values


class AdjustmentTests(unittest.TestCase):
    def test_frontal_keeps_reviewed_square_geometry(self):
        frame=np.random.default_rng(7).integers(0,256,(240,320,3),np.uint8)
        points=landmarks()
        original,boxes=color_eye_rois(frame,points,return_boxes=True,square=True)
        for side,corners in EYE_CORNERS.items():
            roi,box,angle,span=aligned_eye(frame,points,corners)
            np.testing.assert_array_equal(roi,original[side])
            self.assertEqual(box,boxes[side])
            self.assertEqual(angle,0.)

    def test_rotation_is_removed_without_mirroring_or_changing_color(self):
        yy,xx=np.mgrid[:240,:320]
        frame=np.stack((xx*.6,yy*.7,(xx+yy)*.3),axis=2).astype(np.uint8)
        points=landmarks()
        base=aligned_eye(frame,points,EYE_CORNERS['left'],deadband=-1)[0]
        matrix=cv2.getRotationMatrix2D((160,120),-20,1)
        rotated=cv2.warpAffine(frame,matrix,(320,240))
        transformed=[]
        for p in points:
            x,y=matrix@np.array([p.x*320,p.y*240,1])
            transformed.append(SimpleNamespace(x=x/320,y=y/240))
        roi,_,angle,_=aligned_eye(rotated,transformed,EYE_CORNERS['left'])
        self.assertAlmostEqual(angle,20,places=4)
        self.assertLess(float(np.abs(roi.astype(float)-base).max()),3)

    def test_profile_hash_pose_gate_and_camera_change(self):
        with tempfile.TemporaryDirectory() as temp,patch('adjustment.read_model',return_value=b'test'):
            path=Path(temp)/'person.json'
            path.write_text(json.dumps(dict(id='p',model_sha256=hashlib.sha256(b'test').hexdigest(),camera_key='camera-a',limits={'min_face_focus':0})))
            adjustment=Adjustment(path,'camera-b')
            image=np.full((240,320,3),100,np.uint8)
            result=SimpleNamespace(face_landmarks=[landmarks()],facial_transformation_matrixes=[np.eye(4)])
            rois,_,info=adjustment.extract(image,result)
            self.assertEqual(len(rois),2)
            self.assertEqual(info['status'],'CAMERA_CHANGED_NEEDS_CHECK')
            radians=np.radians(65)
            result.facial_transformation_matrixes[0][:3,:3]=[[np.cos(radians),0,np.sin(radians)],[0,1,0],[-np.sin(radians),0,np.cos(radians)]]
            rois,_,info=adjustment.extract(image,result)
            self.assertFalse(rois)
            self.assertIn('POSE',info['reason'])
            with patch('adjustment.read_model',return_value=b'wrong model'):
                with self.assertRaises(ValueError):
                    Adjustment(path,'camera-a')

    def test_no_face_and_outside_frame_are_unavailable(self):
        frame=np.zeros((240,320,3),np.uint8)
        points=landmarks()
        points[263].x=.01
        points[362].x=.04
        points[263].y=.01
        points[362].y=.04
        self.assertIsNone(aligned_eye(frame,points,EYE_CORNERS['left'])[0])

    def test_shared_face_axis_keeps_natural_eye_corner_slopes(self):
        points=landmarks()
        points[263].y=106/240
        points[362].y=114/240
        image=np.random.default_rng(12).integers(40,180,(240,320,3),np.uint8)
        expected=color_eye_rois(image,points,square=True)
        roi,_,angle,_=aligned_eye(image,points,EYE_CORNERS['left'],shared_roll=0)
        self.assertEqual(angle,0)
        np.testing.assert_array_equal(roi,expected['left'])

if __name__=='__main__':
    unittest.main()
