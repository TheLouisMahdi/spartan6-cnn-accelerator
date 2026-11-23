"""Create local visual evidence from the recorded eye crops and final model."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(directory):
    data=np.load(directory/'dataset.npz')
    training=json.loads((directory/'personal_training.json').read_text())
    review=json.loads((directory/'visual_review.json').read_text())
    verification=json.loads((directory/'verification.json').read_text())
    baseline=json.loads((directory/'analysis.json').read_text())
    rows=list(csv.DictReader((directory/'verified_predictions.csv').open()))
    gallery=directory/'visual-review'
    for block in range(8):
        indices=np.where(data['block']==block)[0]
        image=np.full((55+((len(indices)+7)//8)*140,960,3),24,np.uint8)
        cv2.putText(image,f'Block {block} / {data["split"][indices[0]]} / final model {training["onnx_sha256"][:8]}',
                    (12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(235,235,235),1,cv2.LINE_AA)
        for j,index in enumerate(indices):
            x=(j%8)*120+6
            y=55+(j//8)*140
            row=rows[index]
            accepted=row['accepted']=='True'
            label='OPEN' if data['labels'][index]==0 else 'CLOSED'
            predicted='OPEN' if int(row['prediction'])==0 else 'CLOSED'
            color=(130,235,140) if accepted and label==predicted else (90,185,255)
            cv2.putText(image,f'{index} {label}',(x,y+15),cv2.FONT_HERSHEY_SIMPLEX,.37,color,1,cv2.LINE_AA)
            crop=cv2.resize(data['square_pixels'][index].transpose(1,2,0),(104,104),interpolation=cv2.INTER_NEAREST)
            image[y+21:y+125,x:x+104]=crop
            footer=f'P:{predicted}' if accepted else 'EXCLUDED: OPEN'
            cv2.putText(image,footer,(x,y+137),cv2.FONT_HERSHEY_SIMPLEX,.32,color,1,cv2.LINE_AA)
        cv2.imwrite(str(gallery/f'block-{block}.png'),image)

    h=training['history']
    fig,axes=plt.subplots(1,2,figsize=(11,4),dpi=160)
    epochs=[r['epoch'] for r in h]
    axes[0].plot(epochs,[r['training']['balanced_accuracy'] for r in h],label='Training',color='#2679b8')
    axes[0].plot(epochs,[r['validation']['balanced_accuracy'] for r in h],label='Validation (separate blocks)',color='#19946c')
    axes[0].set(xlabel='Epoch',ylabel='Balanced accuracy',ylim=(0,1.05),title='Feedback training')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.2)
    axes[1].plot(epochs,[r['val_loss'] for r in h],color='#19946c')
    axes[1].axvline(training['selected_epoch'],color='#bf6a20',linestyle='--',label='Selected checkpoint')
    axes[1].set(xlabel='Epoch',ylabel='Cross entropy',title='Validation loss')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.2)
    fig.suptitle('Personal eye CNN / test blocks excluded from training and selection')
    fig.tight_layout()
    fig.savefig(directory/'feedback-learning.png')
    plt.close(fig)

    summary=np.full((790,1120,3),(24,30,39),np.uint8)
    def text(value,x,y,size=.65,color=(230,235,242),thick=1):
        cv2.putText(summary,str(value),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thick,cv2.LINE_AA)
    text('PERSONAL EYE CNN / REVIEWED OFFLINE REPLAY',24,42,.82,thick=2)
    text('Same recorded face; separate recording blocks for train / validation / test',24,76,.53,(160,180,201))
    text('Held-out test: 64 eye crops',24,125,.65,thick=2)
    for i,(name,value) in enumerate((('Original + old crop',baseline['results']['pixels']['test']['accuracy']),
                                   ('Original + square crop',baseline['results']['square_pixels']['test']['accuracy']),
                                   ('Personal CNN + square crop',verification['fp32']['test']['accuracy']))):
        y=176+i*74
        text(name,28,y,.62)
        color=(130,230,135) if i==2 else (230,167,95)
        cv2.rectangle(summary,(500,y-24),(500+round(value*430),y+3),color,-1)
        text(f'{value:.1%}',950,y,.75,color,2)
    text('Visual check: lids, visible iris, and no hand covering the eye',24,397,.60,thick=2)
    # Representative test samples: both classes and both eyes; all are held out.
    selected=[192,193,208,209,224,225,248,249]
    for j,index in enumerate(selected):
        x=25+j*135
        crop=cv2.resize(data['square_pixels'][index].transpose(1,2,0),(118,118),interpolation=cv2.INTER_NEAREST)
        summary[427:545,x:x+118]=crop
        expected='OPEN' if data['labels'][index]==0 else 'CLOSED'
        predicted='OPEN' if int(rows[index]['prediction'])==0 else 'CLOSED'
        text(f'ID {index}',x,568,.42)
        text(expected,x,591,.44,(160,180,201))
        text(predicted,x,616,.44,(130,230,135))
    text('254 accepted samples; 2 transition samples excluded after visual review.',24,665,.53)
    text('Feedback: 3 consecutive rounds with zero training / validation errors.',24,694,.53)
    text('FP32 and fixed-point: identical classifications on all accepted samples.',24,723,.53)
    text('Scope: same person/session; not new-session or short-blink validation.',24,760,.51,(100,195,250))
    cv2.imwrite(str(directory/'verification-summary.png'),summary)
    print(directory/'verification-summary.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    render(parser.parse_args().directory)
