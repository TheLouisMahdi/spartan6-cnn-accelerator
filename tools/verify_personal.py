"""Independently replay the exported ONNX and verify an isolated FPGA ROM export."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'PC'))
from pretrained_eye import SHAPES, canonical_logits, fixed_layers, write_hex


def metrics(labels,pred):
    m=np.bincount(labels*2+pred,minlength=4).reshape(2,2)
    return dict(samples=len(labels),correct=int(m.trace()),accuracy=float(m.trace()/m.sum()),
                confusion_matrix=m.tolist(),class_order=['OPEN','CLOSED'])


def verify(directory):
    record=json.loads((directory/'personal_training.json').read_text())
    review=json.loads((directory/'visual_review.json').read_text())
    raw=(directory/'personal.onnx').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==record['onnx_sha256']
    assert hashlib.sha256((directory/'dataset.npz').read_bytes()).hexdigest()==record['dataset_sha256']==review['dataset_sha256']
    d=np.load(directory/'dataset.npz')
    images=d['square_pixels']
    accepted=~np.isin(np.arange(len(images)),review['excluded_indices'])
    net=cv2.dnn.readNetFromONNX(np.frombuffer(raw,np.uint8))
    def infer(batch):
        net.setInput((batch.astype(np.float32)-127)/255)
        return canonical_logits(net.forward('onnx_node_output_0!16').reshape(-1,2))
    logits=np.concatenate([infer(images[i:i+32]) for i in range(0,len(images),32)])
    singles=np.concatenate([infer(image[None]) for image in images])
    assert np.array_equal(logits.argmax(1),singles.argmax(1))
    split_metrics={s:metrics(d['labels'][mask],logits[mask].argmax(1)) for s in ('train','val','test')
                   for mask in [(d['split']==s)&accepted]}
    ids={s:set(d['frame_id'][(d['split']==s)&accepted].tolist()) for s in ('train','val','test')}
    digests={s:{hashlib.sha256(image.tobytes()).hexdigest() for image in images[(d['split']==s)&accepted]} for s in ids}
    assert all(not ids[a]&ids[b] and not digests[a]&digests[b] for a,b in (('train','val'),('train','test'),('val','test')))

    # Use the existing stream RTL's declared fixed scales, never data-tuned scales.
    wf=record['fixed_quantization']['weight_fractions']
    fractions=record['fixed_quantization']['activation_fractions']
    shifts=[fractions[i]+wf[i]-fractions[i+1] for i in range(4)]
    assert shifts==[14,14,15,15] and fractions[-1]==14
    params={}
    bound=128/255
    bounds=[]
    for i,shape in enumerate(SHAPES):
        layer=net.getLayer(net.getLayerId('onnx_node_output_0!'+('8','11','14','15')[i]))
        weight=layer.blobs[0].astype(np.float64)
        bias=layer.blobs[1].reshape(-1).astype(np.float64) if len(layer.blobs)>1 else np.zeros(shape[0])
        wi=np.floor(weight*2.**wf[i]+.5)
        assert np.max(wi)<=32767 and np.min(wi)>=-32768
        bi=np.floor(bias*2.**(fractions[i]+wf[i])+.5).astype(np.int64)
        wi=wi.astype(np.int64)
        acc=int((int(np.ceil(bound*2.**fractions[i])+1)*np.abs(wi).reshape(shape[0],-1).sum(1)+np.abs(bi)).max())
        assert acc<2**47
        bound=acc/2.**(fractions[i]+wf[i])+2.**(-fractions[i+1])
        assert bound*2.**fractions[i+1]<2**31
        params[f'w{i}']=wi
        params[f'b{i}']=bi
        bounds.append(dict(layer=i,accumulator_absolute_bound=acc,activation_absolute_bound=bound))
    integer=canonical_logits(fixed_layers(images,params,shifts)[-1])
    assert np.array_equal(integer[accepted].argmax(1),logits[accepted].argmax(1))
    integer_metrics={s:metrics(d['labels'][mask],integer[mask].argmax(1)) for s in ids for mask in [(d['split']==s)&accepted]}
    export=directory/'fpga-export'
    export.mkdir(exist_ok=True)
    np.savez_compressed(export/'integer_parameters.npz',**params)
    weights=np.concatenate([params[f'w{i}'].ravel() for i in range(4)])
    biases=np.concatenate([params[f'b{i}'] for i in range(4)])
    write_hex(export/'omz_weights.hex',weights,16)
    for i in range(3):
        values=weights[i*4096:(i+1)*4096]
        write_hex(export/f'omz_weights{i}.hex',np.pad(values,(0,4096-len(values))),16)
    write_hex(export/'omz_biases.hex',np.pad(biases,(0,128-len(biases))),48)
    fingerprint=record['onnx_sha256'][:8]
    config=f"localparam [31:0] OMZ_FINGERPRINT=32'h{fingerprint};\nfunction [5:0] omz_shift;\ninput [1:0] layer;\nbegin\ncase(layer)\n"
    config+=''.join(f"2'd{i}:omz_shift=6'd{s};\n" for i,s in enumerate(shifts))+'endcase\nend\nendfunction\n'
    (export/'omz_config.vh').write_text(config)
    spec=importlib.util.spec_from_file_location('personal_packer',ROOT/'tools/pack_weights.py')
    packer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packer)
    packer.SOURCE=export
    packer.pack()
    rows=[]
    for i in range(len(images)):
        rows.append(dict(index=i,split=str(d['split'][i]),block=int(d['block'][i]),frame_id=int(d['frame_id'][i]),
                         side=int(d['side'][i]),accepted=bool(accepted[i]),instructed_label=int(d['labels'][i]),
                         visually_reviewed_label=review['samples'][i]['visually_reviewed_label'],
                         prediction=int(logits[i].argmax()),fixed_prediction=int(integer[i].argmax()),
                         open_logit=float(logits[i,0]),closed_logit=float(logits[i,1])))
    with (directory/'verified_predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    result=dict(status='PASS',model_sha256=record['onnx_sha256'],dataset_sha256=record['dataset_sha256'],
                visually_reviewed_samples=review['reviewed_count'],accepted_samples=int(accepted.sum()),excluded_samples=review['excluded_indices'],
                feedback_rounds=record['feedback_history'],fp32=split_metrics,fixed_point=integer_metrics,
                single_vs_batch_max_abs=float(np.max(np.abs(singles-logits))),
                fp32_vs_fixed_max_abs=float(np.max(np.abs(integer/2.**fractions[-1]-logits))),
                frame_overlap_between_splits=False,exact_image_overlap_between_splits=False,
                fixed_point_bounds=bounds,rom_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(export.iterdir()) if p.is_file()},
                webcam_status='STOPPED',personal_hardware_status='NOT_BUILT_OR_PROGRAMMED',
                limitation='Same person and recording session; block-held-out images do not establish new-session or short-blink accuracy.')
    (directory/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','accepted_samples','fp32','fixed_point','fp32_vs_fixed_max_abs','personal_hardware_status')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    verify(parser.parse_args().directory)
