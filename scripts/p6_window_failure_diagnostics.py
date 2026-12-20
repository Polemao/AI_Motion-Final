"""Analyze *frozen* baseline/augmented MLP probability trajectories by 30-frame window.

Place in Final_Project/scripts/. Run from Final_Project:
    python scripts/p6_window_failure_diagnostics.py

Outputs:
  results/window_diagnostics/window_predictions.csv
  results/window_diagnostics/JumpingJacks_window_probabilities.png

This is POST-HOC diagnosis on an ALREADY INSPECTED final Test set.
Do not use these test results to tune/reselect models or claim an unbiased new test.
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from p1_2_post_processing import create_height_corrected_target
from p2_create_dataset import load_raw_keypoints, create_sequences, STRIDE, SEQ_LENGTH
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
OUT = ROOT / 'results' / 'window_diagnostics'
MODELS = ('baseline', 'augmented')
CLASSES = ('ArmRaise', 'JumpingJacks', 'Squat')
SOURCES = ('04', 'Test')


def input_path(cls, source):
    if source == 'Test':
        return DATA / 'test_keypoints' / cls / f'{cls}_Test.npz'
    return DATA / 'raw_keypoints' / cls / f'{cls}_{source}.npz'


def get_probs(model, filename, device):
    motion = create_height_corrected_target(load_raw_keypoints(filename))
    sequences = create_sequences(motion)
    if not sequences:
        raise ValueError(f'{filename}: fewer than {SEQ_LENGTH} valid frames')
    x = torch.as_tensor(np.asarray(sequences, dtype=np.float32), device=device)
    with torch.no_grad():
        # Batch to avoid unnecessary peak memory usage.
        probs = []
        for batch in x.split(64):
            probs.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    label_map = json.loads((DATA/'dataset'/'labels.json').read_text(encoding='utf-8'))
    if set(CLASSES) != set(label_map):
        raise ValueError(f'Expected class names {CLASSES}; labels.json has {label_map}')
    class_by_id = {int(i): name for name,i in label_map.items()}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = {}
    for name in MODELS:
        path= ROOT / 'checkpoints' / f'{name}_mlp.pth'
        if not path.exists():
            raise FileNotFoundError(f'No saved model: {path}')
        model=ActionMLP(num_classes=len(label_map)).to(device)
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        model.eval()
        models[name]=model

    records=[]
    trajectories={}
    for cls in CLASSES:
        for source in SOURCES:
            file=input_path(cls,source)
            if not file.exists():
                raise FileNotFoundError(file)
            for model_name, model in models.items():
                prob = get_probs(model, file, device)
                trajectories[(cls,source,model_name)] = prob
                preds = prob.argmax(axis=1)
                frac_correct = float((preds==label_map[cls]).mean())
                avg_prob = prob.mean(axis=0)
                clip_pred = class_by_id[int(avg_prob.argmax())]
                print(f'{cls:13} {source:4} {model_name:9} windows={len(prob):2} '
                      f'correct_windows={frac_correct:5.1%} clip_prediction={clip_pred:13} '
                      f'P(true)={avg_prob[label_map[cls]]:.3f}')
                for index, distribution in enumerate(prob):
                    row={
                        'class': cls, 'source': source, 'model': model_name,
                        'window_index': index,
                        'start_frame_index': index*STRIDE,
                        'end_frame_index': index*STRIDE+SEQ_LENGTH-1,
                        'prediction': class_by_id[int(preds[index])],
                        'correct': int(preds[index]==label_map[cls]),
                    }
                    for action,action_index in label_map.items():
                        row[f'P_{action}'] = round(float(distribution[action_index]), 6)
                    records.append(row)

    csv_path=OUT/'window_predictions.csv'
    with csv_path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print('Saved:',csv_path)

    # Four views: front vs test, baseline vs augmented; each plot shows all 3 predicted probabilities.
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True, constrained_layout=True)
    for i, source in enumerate(SOURCES):
        for j, model_name in enumerate(MODELS):
            ax=axes[i,j]
            probs=trajectories[('JumpingJacks',source,model_name)]
            xx=np.arange(len(probs))*STRIDE
            for action,action_index in sorted(label_map.items(),key=lambda item:item[1]):
                ax.plot(xx, probs[:,action_index], label=action, linewidth=1.4)
            ax.set_title(f'JumpingJacks {source} — {model_name}')
            ax.set_ylim(-0.02,1.02)
            ax.grid(alpha=.2)
            ax.set_xlabel('Window start (detected frame index)')
            ax.set_ylabel('Predicted probability')
            ax.legend(loc='best',fontsize=9)
    path=OUT/'JumpingJacks_window_probabilities.png'
    fig.suptitle('Frozen models | video-level result = average window probabilities', fontsize=13)
    fig.savefig(path,dpi=160,bbox_inches='tight')
    plt.close(fig)
    print('Saved:',path)
    print('NOTE: Test is already seen. This is descriptive failure analysis, NOT a new independent experiment.')

if __name__=='__main__':
    main()
