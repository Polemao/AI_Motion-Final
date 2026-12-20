"""One-time independent test of BOTH frozen models on the same held-out clips.
DO NOT use test results to iteratively tune a new model. Save baseline/final models
as checkpoints/baseline_mlp.pth and checkpoints/augmented_mlp.pth first.
"""
from pathlib import Path
import csv,json
import numpy as np
import torch
from p2_create_dataset import load_raw_keypoints, create_sequences
from p1_2_post_processing import create_height_corrected_target
from p3_train_mlp import ActionMLP
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'data'; CKPT=ROOT/'checkpoints'; OUT=ROOT/'results'
TEST=DATA/'test_keypoints'; LABELS=['ArmRaise','JumpingJacks','Squat']


def main():
    labels=json.loads((DATA/'dataset'/'labels.json').read_text(encoding='utf-8'))
    ids={v:k for k,v in labels.items()}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows=[]
    for model_name in ('baseline','augmented'):
        path=CKPT/f'{model_name}_mlp.pth'
        if not path.exists():raise FileNotFoundError(f'Missing checkpoint: {path}')
        model=ActionMLP(num_classes=len(labels)).to(device)
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        model.eval()
        for cl in LABELS:
            file=TEST/cl/f'{cl}_Test.npz'
            if not file.exists():raise FileNotFoundError(f'Missing independent test keypoints: {file}')
            seqs=create_sequences(create_height_corrected_target(load_raw_keypoints(file)))
            if not seqs:raise ValueError(f'No full 30-frame sequence for {file}')
            with torch.no_grad():
                x=torch.tensor(np.asarray(seqs,dtype=np.float32),device=device)
                probs=torch.softmax(model(x),dim=1).mean(0).cpu().numpy()
            pred=ids[int(probs.argmax())]
            row={'model':model_name,'video':file.name,'ground_truth':cl,'prediction':pred,
                 'confidence':round(float(probs.max()),4),'correct':int(pred==cl)}
            row.update({f'P_{c}':round(float(probs[i]),4) for c,i in labels.items()})
            rows.append(row)
            print(f'{model_name:9s} {cl:13s} -> {pred:13s}  confidence={row["confidence"]:.3f}  correct={bool(row["correct"])}')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'independent_test_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
    for model_name in ('baseline','augmented'):
        selected=[r for r in rows if r['model']==model_name]
        print(f'{model_name} test accuracy: {sum(r["correct"] for r in selected)}/{len(selected)}')
    print('Saved:', OUT/'independent_test_comparison.csv')

if __name__=='__main__':
    main()
