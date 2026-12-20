"""Reproducible dataset builder for controlled front-only vs +diagonal experiment.
Place beside p2_create_dataset.py in scripts/.
Baseline: train clips 01-03, validation clip 04.
Augmented: train clips 01-03 and diagonal clip 05, same validation clip 04.
Test videos are *never* included in this builder.
Writes current data/dataset (for existing p3_train_mlp.py), plus a snapshot in
 data/experiments/{mode} for reproducibility.
"""
from pathlib import Path
import argparse, json, shutil
import numpy as np
from p2_create_dataset import load_raw_keypoints, create_sequences
from p1_2_post_processing import create_height_corrected_target

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'data'/'raw_keypoints'
DATASET=ROOT/'data'/'dataset'
LABELS=['ArmRaise','JumpingJacks','Squat']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',required=True,choices=['baseline','augmented'])
    a=parser.parse_args()
    train_ids=['01','02','03'] + (['05'] if a.mode=='augmented' else [])
    val_ids=['04']
    names={name:i for i,name in enumerate(LABELS)}
    X={'train':[],'val':[]}; y={'train':[],'val':[]}
    manifest={'experiment':a.mode,'labels':names,'train':{},'val':{},
              'note':'Test clips excluded. Height correction applied to each input. No sample leakage across source videos.'}
    for cls in LABELS:
        for subset,indices in [('train',train_ids),('val',val_ids)]:
            manifest[subset][cls]=[]
            for ix in indices:
                file=SRC/cls/f'{cls}_{ix}.npz'
                if not file.exists():
                    parser.error(f'Missing keypoints: {file}. Run the P1 batch extractor first.')
                motion=load_raw_keypoints(file)
                motion=create_height_corrected_target(motion)
                seqs=create_sequences(motion)
                if not seqs:
                    parser.error(f'{file.name} is too short (< 30 detected poses).')
                X[subset].extend(seqs)
                y[subset].extend([names[cls]]*len(seqs))
                manifest[subset][cls].append({'file':file.name,'frames':len(motion),'windows':len(seqs)})
                print(f'{subset:5} | {cls:13} | {file.name:24} | {len(motion):4} poses -> {len(seqs):3} windows')
    DATASET.mkdir(parents=True,exist_ok=True)
    SNAPSHOT=ROOT/'data'/'experiments'/a.mode
    SNAPSHOT.mkdir(parents=True,exist_ok=True)
    for subset in ('train','val'):
        xx=np.asarray(X[subset],dtype=np.float32)
        yy=np.asarray(y[subset],dtype=np.int64)
        for dest in (DATASET,SNAPSHOT):
            np.save(dest/f'X_{subset}.npy',xx)
            np.save(dest/f'y_{subset}.npy',yy)
        print(f'{subset} shape: X={xx.shape}, y={yy.shape}')
    for dest in (DATASET,SNAPSHOT):
        (dest/'labels.json').write_text(json.dumps(names,indent=2),encoding='utf-8')
        (dest/'split_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'\nReady: {a.mode} dataset under {DATASET}. Snapshot: {SNAPSHOT}')

if __name__=='__main__':
    main()
