"""Prepare a hash-verified model/ROM directory without replacing baseline assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def prepare(source,output):
    metadata=json.loads((source/'personal_training.json').read_text())
    verified=json.loads((source/'verification.json').read_text())
    assert verified['status']=='PASS' and verified['model_sha256']==metadata['onnx_sha256']
    assert metadata['fixed_quantization']['activation_fractions']==[16,16,16,16,14]
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'personal.onnx',output/'model.onnx')
    shutil.copy2(source/'personal_training.json',output/'personal_training.json')
    assert hashlib.sha256((output/'model.onnx').read_bytes()).hexdigest()==metadata['onnx_sha256']
    generated=output/'generated'
    generated.mkdir()
    for name,sha in verified['rom_sha256'].items():
        original=source/'fpga-export'/name
        assert hashlib.sha256(original.read_bytes()).hexdigest()==sha,name
        shutil.copy2(original,generated/name)
    record=dict(architecture=metadata['architecture'],sha256=metadata['onnx_sha256'],
                source='Reviewed personal supervised fine-tune',training_performed=True,
                input=[3,32,32],classes=['OPEN','CLOSED'],
                output_contract=dict(native_classes=['CLOSED','OPEN'],canonical_from_native=[1,0]),
                preprocessing='Square ROI; BGR; (pixel-127)/255',roi_geometry='square',
                shifts=[14,14,15,15],activation_fractions=[16,16,16,16,14],
                rtl_files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(generated.glob('omz_*'))},
                parent_model_sha256=metadata['parent_model_sha256'],dataset_sha256=metadata['dataset_sha256'])
    (output/'deployment.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(deployment=str(output.resolve()),model_sha256=metadata['onnx_sha256'],rom_files=len(verified['rom_sha256'])),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prepare(args.source,args.output)
