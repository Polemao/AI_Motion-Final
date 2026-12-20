"""Batch-extract locally recorded MP4 files for the final project.
Place this file beside p1_create_raw_keypoints.py inside scripts/.
Video filenames: ArmRaise_01.mp4 ... ArmRaise_05.mp4, ArmRaise_Test.mp4,
                 JumpingJacks_01..05/Test.mp4, Squat_01..05/Test.mp4.
"""
from pathlib import Path
import argparse
import numpy as np
from p1_create_raw_keypoints import extract_3d_keypoints, pose_model

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / 'data' / 'raw_videos'
CLASSES = ['ArmRaise', 'JumpingJacks', 'Squat']


def main():
    parser = argparse.ArgumentParser(description='Extract 3D keypoints from local MP4 files.')
    parser.add_argument('--scope', choices=['train', 'test', 'all'], default='all')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing .npz files')
    args = parser.parse_args()
    if not VIDEO_DIR.is_dir():
        parser.error(f'Input video folder does not exist: {VIDEO_DIR}')

    tasks = []
    for cls in CLASSES:
        if args.scope in ('train','all'):
            for n in range(1,6):
                stem = f'{cls}_{n:02d}'
                tasks.append((cls,stem, ROOT/'data'/'raw_keypoints'/cls))
        if args.scope in ('test','all'):
            stem = f'{cls}_Test'
            tasks.append((cls,stem, ROOT/'data'/'test_keypoints'/cls))

    succeeded=[]; failed=[]; missing=[]
    for index,(cls,stem,outdir) in enumerate(tasks,1):
        src = VIDEO_DIR/f'{stem}.mp4'
        dst = outdir/f'{stem}.npz'
        print(f'\n[{index}/{len(tasks)}] {stem}')
        if not src.exists():
            print(f'  NOT FOUND: {src}')
            missing.append(stem)
            continue
        outdir.mkdir(parents=True,exist_ok=True)
        if dst.exists() and not args.overwrite:
            print(f'  Already exists (skipped): {dst}')
            succeeded.append(stem)
            continue
        try:
            if hasattr(pose_model,'reset'):
                pose_model.reset()  # Avoid carrying tracker state across different videos
            extract_3d_keypoints(str(src),dir_path=str(outdir),name=stem)
            a=np.load(dst,allow_pickle=True)['data']
            if a.ndim!=2 or a.shape[1]!=6 or len(a)==0 or len(a)%33:
                raise ValueError(f'Unexpected extracted shape: {a.shape}')
            frames=np.unique(a[:,0].astype(int))
            print(f'  OK: {len(frames)} detected poses / {len(a)} landmark rows')
            succeeded.append(stem)
        except Exception as e:
            print(f'  ERROR: {type(e).__name__}: {e}')
            failed.append(stem)
    print('\n======= SUMMARY =======')
    print('OK/previously extracted:',len(succeeded),'  Missing:',len(missing),'  Failed:',len(failed))
    if missing:print('Missing:', ', '.join(missing))
    if failed:print('Failed:', ', '.join(failed))
    if missing or failed: raise SystemExit(1)

if __name__=='__main__':
    main()
