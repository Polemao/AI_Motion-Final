"""Final project: diagnose motion signatures and landmark reliability.

Install: python -m pip install numpy matplotlib
Place this file at Final_Project/scripts/p5_motion_diagnostics.py
Run from Final_Project:
    python scripts/p5_motion_diagnostics.py

Reads original saved .npz files without modifying them or retraining the model.
Analyzes 04 (front validation), 05 (diagonal training), and Test (held-out).
Produces three class-specific PNG comparison charts and a CSV of kinematic indicators.

IMPORTANT: Test clips have ALREADY been used for a final evaluation. Charts are for
post-hoc failure interpretation only, not for iterative model selection/tuning.
"""
from pathlib import Path
import argparse
import csv
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
OUT = ROOT / 'results' / 'motion_diagnostics'
CLASSES = ('ArmRaise', 'JumpingJacks', 'Squat')
SLOTS = ('04', '05', 'Test')
SLOT_NAMES = {'04':'04 / Front validation', '05':'05 / Diagonal training', 'Test':'Test / Dim, cropped'}


def read_keypoints(path):
    """Return 3D coords and visibilities as (frames, 33, channels)."""
    with np.load(path, allow_pickle=True) as archive:
        data = np.asarray(archive['data'], dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError(f'{path.name}: expected columns frame,landmark,x,y,z,visibility; got {data.shape}')
    frames, coords, vis = [], [], []
    for frame in np.unique(data[:, 0]):
        section = data[data[:, 0] == frame]
        section = section[np.argsort(section[:, 1])]
        if len(section) != 33 or not np.array_equal(section[:,1], np.arange(33)):
            continue
        frames.append(int(frame))
        coords.append(section[:, 2:5])
        vis.append(section[:, 5])
    if len(frames) < 3:
        raise ValueError(f'{path.name}: too few complete frames')
    coords = np.stack(coords)
    vis = np.stack(vis)
    if not (np.isfinite(coords).all() and np.isfinite(vis).all()):
        raise ValueError(f'{path.name}: NaN/Inf in keypoints')
    return np.asarray(frames), coords, vis


def moving_average(arr, n=5):
    n=min(n, max(1,len(arr)))
    left=n//2; right=n-1-left
    padded=np.pad(arr, (left,right), mode='edge')
    return np.convolve(padded,np.ones(n)/n,mode='valid')


def measure(path):
    frames, p, vis = read_keypoints(path)
    shoulder_mid = (p[:,11,:]+p[:,12,:]) / 2
    hip_mid = (p[:,23,:]+p[:,24,:]) / 2
    torso = np.maximum(np.linalg.norm(shoulder_mid - hip_mid,axis=1), 1e-4)
    # Extractor negates MediaPipe's y: positive here means vertically UP.
    left_wrist = (p[:,15,1]-p[:,11,1]) / torso
    right_wrist = (p[:,16,1]-p[:,12,1]) / torso
    arm_height = (left_wrist+right_wrist)/2
    smoothed_arm=moving_average(arm_height,5)
    arm_frame_change = np.abs(np.diff(smoothed_arm))
    hip_width = np.maximum(np.linalg.norm(p[:,23,:]-p[:,24,:],axis=1), 1e-4)
    # 3D joint separation is less sensitive to camera yaw than x-only spread.
    ankle_sep = np.linalg.norm(p[:,27,:]-p[:,28,:],axis=1)/hip_width
    ankle_vis = np.minimum(vis[:,27],vis[:,28])
    foot_vis = np.minimum(vis[:,31],vis[:,32])
    wrist_vis = np.minimum(vis[:,15],vis[:,16])
    def robust_range(a): return float(np.percentile(a,90)-np.percentile(a,10))
    values = {
        'detected_pose_frames':len(frames),
        'wrist_height_p10':float(np.percentile(arm_height,10)),
        'wrist_height_p90':float(np.percentile(arm_height,90)),
        'wrist_height_p10_p90_range':robust_range(arm_height),
        'wrist_motion_change_per_frame':float(np.mean(arm_frame_change)),
        'ankle_separation_p10_p90_range':robust_range(ankle_sep),
        'ankle_separation_mean':float(np.mean(ankle_sep)),
        'ankle_visibility_mean_min_LR':float(np.mean(ankle_vis)),
        'ankle_low_visibility_fraction_below_0_5':float(np.mean(ankle_vis<0.5)),
        'foot_visibility_mean_min_LR':float(np.mean(foot_vis)),
        'wrist_visibility_mean_min_LR':float(np.mean(wrist_vis)),
    }
    return {'frame':frames,'left':left_wrist,'right':right_wrist,'arm':arm_height,
            'arm_change':np.r_[np.nan,arm_frame_change], 'ankle_sep':ankle_sep,
            'ankle_vis':ankle_vis,'foot_vis':foot_vis,'metrics':values}


def save_comparison(cls, items):
    fig,axes=plt.subplots(4,3,figsize=(16,11),constrained_layout=True)
    rows=[('arm','Wrist height relative to shoulder / torso',None),
          ('arm_change','Wrist height movement per detected frame',None),
          ('ankle_sep','Ankle distance / hip width',None),
          ('ankle_vis','Min(left,right) ankle visibility',(0,1.05))]
    for j,slot in enumerate(SLOTS):
        entry=items[slot]
        if entry is None:
            for i in range(4):
                axes[i,j].text(.5,.5,'Missing or unreadable file',ha='center',va='center',transform=axes[i,j].transAxes)
                axes[i,j].set_axis_off()
            continue
        f=entry['frame']
        for i,(key,ylabel,limits) in enumerate(rows):
            ax=axes[i,j]
            if key=='arm':
                ax.plot(f,entry['left'],lw=0.9,alpha=.6,label='Left wrist')
                ax.plot(f,entry['right'],lw=0.9,alpha=.6,label='Right wrist')
                ax.plot(f,moving_average(entry['arm']),lw=1.65,label='Mean (smoothed)')
                if j==0:ax.legend(loc='best',fontsize=8)
            else:
                ax.plot(f,entry[key],lw=1.1)
            if key=='ankle_vis':ax.axhline(.5,linestyle='--',linewidth=.8,label='0.5 reference')
            ax.grid(alpha=.2)
            if limits:ax.set_ylim(*limits)
            if j==0:ax.set_ylabel(ylabel,fontsize=9)
            if i==0:ax.set_title(SLOT_NAMES[slot],fontsize=11)
            if i==3:ax.set_xlabel('Detected video frame index',fontsize=9)
    fig.suptitle(f'{cls} — motion & detection diagnostics (NOT model training)',fontsize=15)
    out=OUT/f'{cls}_motion_comparison.png'
    fig.savefig(out,dpi=160,bbox_inches='tight')
    plt.close(fig)
    print('Saved chart:',out)


def main():
    parser=argparse.ArgumentParser(description='Generate motion diagnostics from existing .npz files')
    parser.add_argument('--classes',nargs='+',choices=CLASSES,default=list(CLASSES))
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    result_rows=[]
    for cls in args.classes:
        items={}
        for slot in SLOTS:
            folder = 'test_keypoints' if slot=='Test' else 'raw_keypoints'
            path=DATA/folder/cls/f'{cls}_{slot}.npz'
            if not path.is_file():
                print('WARNING: missing',path,file=sys.stderr)
                items[slot]=None
                continue
            try:
                entry=measure(path)
                items[slot]=entry
                row={'class':cls,'clip':path.name,'role':SLOT_NAMES[slot],**entry['metrics']}
                result_rows.append(row)
                print(f'{cls:13} {slot:4} frames={row["detected_pose_frames"]:4}  wrist_move/frame={row["wrist_motion_change_per_frame"]:.4f}  ankle_lowvis={row["ankle_low_visibility_fraction_below_0_5"]:.1%}')
            except Exception as err:
                print(f'WARNING: {path}: {err}',file=sys.stderr)
                items[slot]=None
        save_comparison(cls,items)
    if result_rows:
        csv_path=OUT/'motion_signals_summary.csv'
        with csv_path.open('w',newline='',encoding='utf-8-sig') as fh:
            writer=csv.DictWriter(fh,fieldnames=list(result_rows[0].keys()))
            writer.writeheader();writer.writerows(result_rows)
        print('Saved summary:',csv_path)
    print('IMPORTANT: this post-hoc diagnosis is descriptive. Do not tune a new model against already-viewed Test clips.')

if __name__=='__main__':
    main()
