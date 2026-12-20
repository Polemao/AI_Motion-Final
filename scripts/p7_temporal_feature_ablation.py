"""P7: paired temporal-feature ablation on ONLY the already-fixed 04 validation clips.

Usage (from C:\\AI_Motion\\Final_Project):
    python scripts/p7_temporal_feature_ablation.py

Pre-trained models are frozen. No Test data is read, no training is done.
For chosen joint groups, replace every frame's xyz coordinates with that joint's
30-frame temporal mean. This suppresses motion, not static pose.
NOTE: This is an input-perturbation sensitivity analysis, NOT a faithful
simulation of camera occlusion or a causal attribution method.
"""
from pathlib import Path
import csv
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from p3_train_mlp import ActionMLP
from p3_train_temporal_cnn import TemporalCNN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 'feature_ablation'
BASE = ROOT / 'data' / 'experiments' / 'baseline'
AUG = ROOT / 'data' / 'experiments' / 'augmented'
GROUPS = {
    'original': (),
    'upper_motion_frozen': tuple(range(13, 23)), # elbows, wrists, hand landmarks
    'lower_motion_frozen': tuple(range(25, 33)), # knees, ankles, heel and foot indexes
}


def frozen_motion(x, joints):
    if not joints:
        return x.astype(np.float32, copy=True)
    z = x.copy().reshape(-1, 30, 33, 3)
    sel = list(joints)
    z[:, :, sel, :] = z[:, :, sel, :].mean(axis=1, keepdims=True)
    return np.asarray(z.reshape(-1, 30, 99), dtype=np.float32)


def get_model(family, mode, ncls, device):
    if family == 'MLP':
        filename = ROOT / 'checkpoints' / f'{mode}_mlp.pth'
        model = ActionMLP(num_classes=ncls)
        saved = torch.load(filename, map_location='cpu', weights_only=True)
        model.load_state_dict(saved)
    else:
        filename = ROOT / 'checkpoints' / f'temporal_cnn_{mode}.pth'
        model = TemporalCNN(num_classes=ncls)
        saved = torch.load(filename, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model_state_dict'])
    model = model.to(device).eval()
    return model


def main():
    x = np.load(BASE / 'X_val.npy', allow_pickle=False)
    y = np.load(BASE / 'y_val.npy', allow_pickle=False)
    xx = np.load(AUG / 'X_val.npy', allow_pickle=False)
    yy = np.load(AUG / 'y_val.npy', allow_pickle=False)
    if x.shape[1:] != (30, 99) or not np.array_equal(x, xx) or not np.array_equal(y, yy):
        raise ValueError('Fixed validation split mismatch or wrong data shape; stop.')
    labels = json.loads((BASE / 'labels.json').read_text(encoding='utf-8'))
    label2name = {i: name for name, i in labels.items()}
    if sorted(label2name) != list(range(len(label2name))):
        raise ValueError('Invalid label mapping')
    m = json.loads((BASE / 'split_manifest.json').read_text(encoding='utf-8'))
    segments, index = [], 0
    for name in sorted(labels, key=lambda s: labels[s]):
        for item in m['val'][name]:
            n = int(item['windows'])
            if not np.all(y[index:index + n] == labels[name]):
                raise ValueError('Manifest window order mismatch; stop.')
            segments.append((item['file'], name, index, index + n))
            index += n
    if index != len(x):
        raise ValueError('Manifest count mismatch; stop.')
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cpu')
    records, clips = [], []
    for family in ('MLP', 'CNN'):
        for mode in ('baseline', 'augmented'):
            model = get_model(family, mode, len(labels), device)
            for condition, group in GROUPS.items():
                xin = torch.from_numpy(frozen_motion(x, group))
                with torch.no_grad():
                    logits = model(xin)
                    probs = torch.softmax(logits, dim=1).numpy()
                    loss = float(torch.nn.functional.cross_entropy(logits,torch.from_numpy(y.astype(np.int64))).item())
                pred = probs.argmax(axis=1)
                per_cls = {f'recall_{n}':float(np.mean(pred[y == k] == k)) for n,k in labels.items()}
                video_correct = 0
                for filename,actual,start,end in segments:
                    avg = probs[start:end].mean(axis=0)
                    guess = label2name[int(avg.argmax())]
                    video_correct += (guess == actual)
                    clips.append(dict(model=f'{family}_{mode}',condition=condition,file=filename,
                                      actual=actual,predicted=guess,correct=int(guess == actual),
                                      p_true=round(float(avg[labels[actual]]),5)))
                row=dict(model=f'{family}_{mode}',condition=condition,
                         val_window_accuracy=round(float(np.mean(pred == y)),6),
                         val_window_loss=round(loss,6),
                         val_correct_windows=int(np.sum(pred == y)),total_windows=len(y),
                         val_video_accuracy=round(video_correct / len(segments),6),**per_cls)
                records.append(row)
                print(f"{row['model']:15} {condition:21} "
                      f"windows={row['val_correct_windows']:2d}/{len(y):2d} "
                      f"JJ_recall={per_cls.get('recall_JumpingJacks',float('nan')):5.1%} "
                      f"videos={video_correct}/{len(segments)}")
    with (OUT / 'feature_ablation_summary.csv').open('w', newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0].keys()));wr.writeheader();wr.writerows(records)
    with (OUT / 'feature_ablation_per_clip.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(clips[0].keys()));wr.writeheader();wr.writerows(clips)
    model_names = [f'{family}_{mode}' for family in ('MLP','CNN') for mode in ('baseline','augmented')]
    conditions = list(GROUPS)
    arr = np.asarray([[next(r['recall_JumpingJacks'] for r in records
                            if r['model']==name and r['condition']==condition)*100
                       for condition in conditions] for name in model_names])
    fig,ax=plt.subplots(figsize=(9.2,4.7))
    xs=np.arange(len(model_names)); width=.25
    for i,c in enumerate(conditions):
        ax.bar(xs+(i-1)*width,arr[:,i],width,label=c.replace('_',' '))
    ax.set_xticks(xs,model_names,rotation=14,ha='right')
    ax.set_ylim(0,105)
    ax.set_ylabel('JumpingJacks validation window recall (%)')
    ax.set_title('Temporal ablation of joint-group motion (04 validation only)')
    ax.grid(axis='y',alpha=.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'jumpingjacks_temporal_ablation.png',dpi=170)
    plt.close(fig)
    print('\nSaved:', OUT/'feature_ablation_summary.csv')
    print('Saved:', OUT/'feature_ablation_per_clip.csv')
    print('Saved:', OUT/'jumpingjacks_temporal_ablation.png')
    print('CAUTION: This is feature sensitivity analysis on three 04 validation videos, not')
    print('physical camera occlusion, a new independent Test, or causal proof.')

if __name__=='__main__':
    main()
