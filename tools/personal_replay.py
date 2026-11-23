"""Convert reviewed eye samples into the existing hardware acceptance ROI schema."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(source,output):
    d=np.load(source/'dataset.npz')
    review=json.loads((source/'visual_review.json').read_text())
    assert hashlib.sha256((source/'dataset.npz').read_bytes()).hexdigest()==review['dataset_sha256']
    groups={}
    for i in range(len(d['labels'])):
        if i in review['excluded_indices']:
            continue
        fid=int(d['frame_id'][i])
        group=groups.setdefault(fid,dict(stamp=int(d['capture_ns'][i]),pixels=np.zeros((2,3,32,32),np.uint8),
                                       valid=np.zeros(2,bool),labels=np.full(2,-1,np.int64)))
        side=int(d['side'][i])
        assert not group['valid'][side]
        group['pixels'][side]=d['square_pixels'][i]
        group['valid'][side]=True
        group['labels'][side]=review['samples'][i]['visually_reviewed_label']
    ids=sorted(groups)
    np.savez_compressed(output,frame_id=np.array(ids,np.uint32),capture_ns=np.array([groups[i]['stamp'] for i in ids],np.uint64),
                        pixels=np.stack([groups[i]['pixels'] for i in ids]),valid=np.stack([groups[i]['valid'] for i in ids]),
                        labels=np.stack([groups[i]['labels'] for i in ids]))
    print(json.dumps(dict(path=str(output),frames=len(ids),eyes=sum(int(g['valid'].sum()) for g in groups.values()))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prepare(args.source,args.output)
