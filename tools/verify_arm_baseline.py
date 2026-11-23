"""Check ARM NEON outputs against ONNX on every independently reviewed image."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'PC'))
from accelerator_model import NativeCPU
from cortex_a9 import CortexA9


def verify(directory,session):
    arm=CortexA9(directory)
    native=NativeCPU(1)
    data=np.load(session/'dataset.npz')
    review=json.loads((session/'visual_review.json').read_text())
    accepted=~np.isin(np.arange(len(data['labels'])),review['excluded_indices'])
    images=data['square_pixels'][accepted]
    # Profile several contents. The graph should have a fixed instruction path;
    # pool/max compiler choices must be verified rather than assumed.
    traces=[arm.profile_input(image) for image in images[[0,len(images)//2,-1]]]
    assert all(t==traces[0] for t in traces),'Input-dependent instruction trace: a fixed timing profile would be invalid'
    arm.profile=dict(binary_sha256=arm.build['binary_sha256'],**traces[0],assumptions=arm.assumptions)
    (directory/'timing-profile.json').write_text(json.dumps(arm.profile,indent=2)+'\n')
    start=time.perf_counter()
    got,normal_ms,kernel_ms=arm.infer(images)
    expected,_,_=native.infer(images)
    error=float(np.abs(got-expected).max())
    np.testing.assert_allclose(got,expected,rtol=3e-4,atol=3e-4)
    assert np.array_equal(got.argmax(1),expected.argmax(1))
    report=dict(status='PASS',samples=len(images),class_mismatches=int(np.count_nonzero(got.argmax(1)!=expected.argmax(1))),
        max_absolute_logit_error=error,accuracy_on_reviewed_samples=float(np.mean(got.argmax(1)==data['labels'][accepted])),
        model_sha256=arm.build['model_sha256'],binary_sha256=arm.build['binary_sha256'],
        dataset_sha256=hashlib.sha256((session/'dataset.npz').read_bytes()).hexdigest(),
        pair_prepare_estimate_ms=normal_ms/len(images)*2,pair_cnn_estimate_ms=kernel_ms/len(images)*2,
        validation_wall_seconds=time.perf_counter()-start,assumptions=arm.assumptions)
    (directory/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--session',type=Path,required=True)
    a=p.parse_args()
    verify(a.directory,a.session)
