"""Compare ROI variants on explicitly instructed, separate recording blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'PC'))
from accelerator_model import NativeCPU


def metrics(labels,predicted):
    matrix=np.bincount(labels*2+predicted,minlength=4).reshape(2,2)
    counts=matrix.sum(1)
    recall=np.divide(matrix.diagonal(),counts,out=np.zeros(2),where=counts>0)
    return dict(count=len(labels),accuracy=float(np.mean(labels==predicted)),balanced_accuracy=float(recall.mean()),
                open_recall=float(recall[0]),closed_recall=float(recall[1]),confusion_matrix=matrix.tolist())


def analyze(directory):
    collection=json.loads((directory/'collection.json').read_text())
    assert collection['status']=='PASS_COLLECTION',collection
    path=directory/'dataset.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==collection['dataset_sha256']
    data=np.load(path)
    cpu=NativeCPU(1)
    results={}
    outputs={}
    for key in ('pixels','square_pixels'):
        for gray in (False,True):
            images=data[key]
            if gray:
                images=np.stack([np.repeat(cv2.cvtColor(p.transpose(1,2,0),cv2.COLOR_BGR2GRAY)[None],3,axis=0) for p in images])
            name=key+('_gray' if gray else '')
            logits=np.concatenate([cpu.infer(images[i:i+32])[0] for i in range(0,len(images),32)])
            outputs[name]=logits
            predicted=logits.argmax(1)
            results[name]={}
            for split in ('train','val','test'):
                mask=data['split']==split
                results[name][split]=metrics(data['labels'][mask],predicted[mask])
    selected=max(results,key=lambda n:results[n]['val']['balanced_accuracy'])
    record=dict(dataset_sha256=collection['dataset_sha256'],label_provenance=collection['label_source'],
                selection_policy='ROI variant chosen by validation balanced accuracy; test blocks reported separately',
                selected_variant=selected,results=results)
    (directory/'analysis.json').write_text(json.dumps(record,indent=2)+'\n')
    np.savez_compressed(directory/'baseline_logits.npz',**outputs)
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    analyze(parser.parse_args().directory)
