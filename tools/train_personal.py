"""Fine-tune the existing FPGA-compatible OMZ network on reviewed local blocks."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]


class EyeNet(nn.Module):
    def __init__(self,graph):
        super().__init__()
        for i,shape in enumerate(((10,3,3),(20,10,3),(50,20,3),(2,50,1)),1):
            layer=nn.Conv2d(shape[1],shape[0],shape[2],bias=i!=4)
            setattr(self,f'conv{i}',layer)
        weights={p.name:numpy_helper.to_array(p).copy() for p in graph.graph.initializer}
        self.load_state_dict({k:torch.from_numpy(weights[k]) for k in self.state_dict()})

    def forward(self,x):
        x=F.relu(F.max_pool2d(self.conv1(x),2))
        x=F.relu(F.max_pool2d(self.conv2(x),2))
        x=self.conv4(self.conv3(x)).amax((-1,-2))
        return x[:,[1,0]]


def metrics(y,logits):
    pred=logits.argmax(1)
    matrix=np.bincount(y*2+pred,minlength=4).reshape(2,2)
    recalls=matrix.diagonal()/matrix.sum(1)
    return dict(accuracy=float(np.mean(pred==y)),balanced_accuracy=float(recalls.mean()),
                open_recall=float(recalls[0]),closed_recall=float(recalls[1]),confusion_matrix=matrix.tolist())


def run(directory,feedback=False,geometry_augmentation=False):
    started=time.perf_counter()
    dataset=directory/'dataset.npz'
    collection=json.loads((directory/'collection.json').read_text())
    assert collection['status']=='PASS_COLLECTION'
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==collection['dataset_sha256']
    data=np.load(dataset)
    review=json.loads((directory/'visual_review.json').read_text())
    assert review['dataset_sha256']==collection['dataset_sha256']
    assert review['reviewed_count']==len(data['labels'])
    excluded=review['excluded_indices']
    if feedback:
        for name in ('personal.onnx','personal.pt','personal_training.json'):
            original=directory/name
            backup=directory/('initial-'+name)
            if original.is_file() and not backup.exists():
                shutil.copy2(original,backup)
    (directory/'review.json').write_text(json.dumps(dict(excluded_indices=excluded,
        reason='Excluded by explicit visual_review.json; no model-generated labels',
        dataset_sha256=collection['dataset_sha256']),indent=2)+'\n')
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    graph=onnx.load(str(ROOT/'RESULTS/models/open-closed-eye-0001/model.onnx'))
    model=EyeNet(graph).to(device)
    pixels=data['square_pixels']
    x=torch.from_numpy((pixels.astype(np.float32)-127)/255).to(device)
    y=torch.from_numpy(data['labels']).to(device)
    masks={s:torch.from_numpy((data['split']==s)&~np.isin(np.arange(len(pixels)),excluded)).to(device) for s in ('train','val','test')}
    net=cv2.dnn.readNetFromONNX(str(ROOT/'RESULTS/models/open-closed-eye-0001/model.onnx'))
    net.setInput((pixels[:8].astype(np.float32)-127)/255)
    original=net.forward('onnx_node_output_0!16').reshape(-1,2)[:,[1,0]]
    with torch.no_grad():
        delta=float(np.max(np.abs(model(x[:8]).cpu().numpy()-original)))
    assert delta<.002,('PyTorch/ONNX architecture mismatch',delta)
    for layer in (model.conv1,model.conv2):
        for parameter in layer.parameters():
            parameter.requires_grad=False
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.0003,weight_decay=.0001)
    train_ids=torch.where(masks['train'])[0]
    best_key=(-1.,float('-inf'))
    best=None
    best_epoch=0
    history=[]
    feedback_history=[]
    sampling_weights=torch.ones(len(train_ids),device=device)
    stable_rounds=0
    for epoch in range(1,101):
        model.train()
        ids=(train_ids[torch.multinomial(sampling_weights,len(train_ids),replacement=True)] if feedback and epoch>5
             else train_ids[torch.randperm(len(train_ids),device=device)])
        for offset in range(0,len(ids),32):
            chosen=ids[offset:offset+32]
            batch=x[chosen]
            if geometry_augmentation:
                # Residual misalignment only; this cannot synthesize a new face
                # or establish robustness to unseen cameras and severe pose.
                angle=torch.empty(len(batch),device=device).uniform_(-8,8)*np.pi/180
                scale=torch.empty(len(batch),device=device).uniform_(.94,1.06)
                theta=torch.zeros((len(batch),2,3),device=device)
                theta[:,0,0]=theta[:,1,1]=angle.cos()*scale
                theta[:,0,1]=-angle.sin()*scale
                theta[:,1,0]=angle.sin()*scale
                theta[:,:,2].uniform_(-.05,.05)
                grid=F.affine_grid(theta,batch.shape,align_corners=False)
                batch=F.grid_sample(batch,grid,padding_mode='border',align_corners=False)
            gain=torch.empty((len(batch),1,1,1),device=device).uniform_(.9,1.1)
            shift=torch.empty((len(batch),1,1,1),device=device).uniform_(-.025,.025)
            augmented=(batch*gain+shift+torch.randn_like(batch)*.008).clamp(-127/255,128/255)
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(augmented),y[chosen])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits=model(x[masks['val']])
            val_loss=float(F.cross_entropy(val_logits,y[masks['val']]).cpu())
            val=metrics(y[masks['val']].cpu().numpy(),val_logits.cpu().numpy())
            train_logits=model(x[train_ids])
            train_losses=F.cross_entropy(train_logits,y[train_ids],reduction='none')
            mistakes=train_logits.argmax(1)!=y[train_ids]
            hard_indices=train_ids[mistakes].cpu().tolist()
            train=metrics(y[train_ids].cpu().numpy(),train_logits.cpu().numpy())
        history.append(dict(epoch=epoch,val_loss=val_loss,validation=val,training=train,training_error_indices=hard_indices))
        key=(val['balanced_accuracy'],-val_loss)
        if key>best_key:
            best_key=key
            best=copy.deepcopy(model.state_dict())
            best_epoch=epoch
        if epoch%10==0:
            print(f'epoch={epoch} val_balanced_accuracy={val["balanced_accuracy"]:.3f} loss={val_loss:.4f}',flush=True)
        if feedback and epoch%5==0:
            sampling_weights=1+2*train_losses.clamp(0,2)+6*mistakes.float()
            stable_rounds=stable_rounds+1 if not hard_indices and val['balanced_accuracy']==1. else 0
            feedback_history.append(dict(round=len(feedback_history)+1,epoch=epoch,
                train_errors=len(hard_indices),training_error_indices=hard_indices,
                validation_errors=int((val_logits.argmax(1)!=y[masks['val']]).sum().cpu()),
                maximum_next_sampling_weight=float(sampling_weights.max().cpu()),
                stable_zero_error_rounds=stable_rounds))
            print('FEEDBACK '+json.dumps(feedback_history[-1]),flush=True)
            if stable_rounds>=3:
                break
        if epoch-best_epoch>=15:
            break
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        scores=model(x).cpu().numpy()
    report={s:metrics(data['labels'][mask.cpu().numpy()],scores[mask.cpu().numpy()]) for s,mask in masks.items()}
    state={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
    for i,initializer in enumerate(graph.graph.initializer):
        if initializer.name in state:
            graph.graph.initializer[i].CopyFrom(numpy_helper.from_array(state[initializer.name],initializer.name))
    onnx.checker.check_model(graph)
    output=directory/'personal.onnx'
    onnx.save(graph,str(output))
    deployed=cv2.dnn.readNetFromONNX(str(output))
    deployed.setInput((pixels.astype(np.float32)-127)/255)
    exported=deployed.forward('onnx_node_output_0!16').reshape(-1,2)[:,[1,0]]
    export_delta=float(np.max(np.abs(exported-scores)))
    assert export_delta<.002,('Export mismatch',export_delta)
    record=dict(architecture='open-closed-eye-0001',parent_model_sha256='4daa100034482525a26c9afb9297c16580a531189e66e3d2b2ac7d32becfd593',
                native_classes=['CLOSED','OPEN'],onnx_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                dataset_sha256=collection['dataset_sha256'],roi_geometry='square',training_performed=True,
                frozen_layers=['conv1','conv2'],trained_layers=['conv3','conv4'],selected_epoch=best_epoch,
                selection='Validation balanced accuracy, then validation cross entropy; test blocks not used for selection',
                excluded_training_indices=excluded,metrics=report,history=history,
                original_torch_opencv_max_abs=delta,export_max_abs=export_delta,
                torch=torch.__version__,gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                seed=2026,seconds=time.perf_counter()-started,
                optimizer=dict(name='Adam',learning_rate=.0003,weight_decay=.0001,batch_size=32,maximum_epochs=100),
                augmentation=dict(brightness_gain=[.9,1.1],normalized_offset=[-.025,.025],normalized_gaussian_noise_std=.008),
                preprocessing=collection.get('preprocessing','square'),
                geometry_augmentation=dict(enabled=geometry_augmentation,rotation_deg=[-8,8],scale=[.94,1.06],normalized_translation=[-.05,.05]),
                training_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                feedback_enabled=feedback,feedback_history=feedback_history,
                feedback_policy='Re-evaluate reviewed training images every 5 epochs; upweight training mistakes and high-loss samples; stop after 3 zero-error training+validation rounds or the bounded budget',
                fixed_quantization=dict(weight_fractions=[14,14,15,13],activation_fractions=[16,16,16,16,14]),
                scope='Personal same-session block-held-out validation, not unseen-person generalization')
    (directory/'personal_training.json').write_text(json.dumps(record,indent=2)+'\n')
    torch.save(dict(state_dict=best,metadata=record),directory/'personal.pt')
    print(json.dumps({k:record[k] for k in ('selected_epoch','metrics','seconds','onnx_sha256')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--feedback',action='store_true')
    parser.add_argument('--geometry-augmentation',action='store_true')
    args=parser.parse_args()
    run(args.directory,args.feedback,args.geometry_augmentation)
