r"""On-screen demo of ACTUAL PyTorch inference; RECORD THE APP WINDOW WITH OBS.

From C:\AI_Motion\Final_Project:
    python scripts/p9_live_inference_screen_demo.py --check
    python scripts/p9_live_inference_screen_demo.py

This does NOT render a new video or read predicted labels from a CSV.
It opens the already-recorded, held-out Test videos and performs PyTorch
inference on saved MediaPipe 3D keypoints as each 30-frame window arrives.
Two passes over the SAME three unique test videos: Baseline and Augmented MLP.
The keypoints were previously extracted; this is NOT webcam pose extraction.
Press ESC to quit. Record the application window / desktop with OBS Studio.
"""
from pathlib import Path
import argparse
import time
import cv2
import numpy as np
import torch
from p2_create_dataset import load_raw_keypoints
from p1_2_post_processing import create_height_corrected_target
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / 'data' / 'raw_videos'
KEYS = ROOT / 'data' / 'test_keypoints'
CKPT = ROOT / 'checkpoints'
CLASSES = ('ArmRaise', 'JumpingJacks', 'Squat')
MODES = ('baseline', 'augmented')
W, H = 1280, 720
WINDOW, STRIDE = 30, 15
TITLE = '3D Motion - LIVE Model Inference (record this window)'


def put(frame, string, pos, scale=.72, color=(244,244,244), thick=2):
    cv2.putText(frame, string, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def panel(frame, mode, actual, prediction, p, window_pred, frame_id, total):
    canvas = np.full((H,W,3), (18,18,23), dtype=np.uint8)
    h, w = frame.shape[:2]
    scale = min((W-60)/w, (H-230)/h)
    rw, rh = int(w*scale), int(h*scale)
    img = cv2.resize(frame,(rw,rh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas[138+(H-235-rh)//2:138+(H-235-rh)//2+rh, (W-rw)//2:(W-rw)//2+rw] = img
    cv2.rectangle(canvas,(0,0),(W,122),(28,31,40),-1)
    cv2.rectangle(canvas,(0,H-84),(W,H),(28,31,40),-1)
    put(canvas,f'MODEL RUNNING: MLP {mode.upper()}    |    INPUT: held-out {actual}_Test.mp4',(28,40),.76)
    put(canvas,'PyTorch inference from saved MediaPipe keypoints  |  30 frames / stride 15',(28,78),.61,(196,201,209),1)
    if prediction is None:
        put(canvas,'Collecting first 30 frames...', (28,H-51),.8,(196,201,209))
    else:
        col=(85,225,115) if prediction==actual else (100,125,255)
        put(canvas,f'CURRENT PREDICTION: {prediction} ({p:.1%})', (28,H-51),.85,col)
        put(canvas,f'LATEST WINDOW: {window_pred}  |  '+('CORRECT' if prediction==actual else 'WRONG'),
            (28,H-21),.60,col,1)
    put(canvas,f'{frame_id}/{total}',(W-205,H-23),.60,(198,201,208),1)
    return canvas


def title_screen(lines, secs=2.0, fps=30):
    im=np.full((H,W,3),(18,18,24),np.uint8)
    for i,s in enumerate(lines):
        put(im,s,(68,285+i*62),.96 if i==0 else .72)
    end=time.perf_counter()+secs
    while time.perf_counter()<end:
        cv2.imshow(TITLE,im)
        if cv2.waitKey(max(1,int(1000/fps)))&255==27:
            return False
    return True


def load_model(mode):
    path=CKPT/f'{mode}_mlp.pth'
    model=ActionMLP(num_classes=3).eval()
    state=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(state)
    return model


def paths():
    return [(mode,cl,VIDEO/f'{cl}_Test.mp4',KEYS/cl/f'{cl}_Test.npz')
            for mode in MODES for cl in CLASSES]


def validate():
    missing=[str(p) for x in paths() for p in x[2:] if not p.is_file()]
    missing += [str(CKPT/f'{m}_mlp.pth') for m in MODES if not (CKPT/f'{m}_mlp.pth').is_file()]
    if missing:
        raise FileNotFoundError('Required file(s) missing:\n'+'\n'.join(missing))
    print('Files found: 3 original Test MP4 + 3 saved keypoint .npz + 2 MLP checkpoints')
    for m in MODES:
        load_model(m)
        print('Model checkpoint loaded:',m)


def run_clip(model, mode, actual, video, keypoints):
    motion = create_height_corrected_target(load_raw_keypoints(keypoints))
    if motion.ndim!=3 or motion.shape[1:]!=(33,3) or not np.isfinite(motion).all():
        raise ValueError(f'Bad 3D keypoints: {keypoints}')
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video}')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not 1<=fps<=120: fps=30
    expected_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if expected_frames>0 and abs(expected_frames-len(motion))>2:
        cap.release()
        raise ValueError(f'Video/keypoint frame count mismatch for {actual}: {expected_frames} vs {len(motion)}')
    print(f'  {mode:9s}  {actual:13s}: processing windows during playback...',flush=True)
    probs=[]; last_window='—'; i=0; prediction=None; confidence=None
    start=time.perf_counter()
    try:
        while True:
            good,frame=cap.read()
            if not good: break
            if i>=len(motion): break
            # Starts 0,15,30 ...; predictions become available at frames 29,44,59 ...
            if i>=WINDOW-1 and (i-(WINDOW-1))%STRIDE==0:
                pose=motion[i-WINDOW+1:i+1].reshape(1,WINDOW,99).astype(np.float32)
                with torch.no_grad():
                    pr=torch.softmax(model(torch.from_numpy(pose)),dim=1).cpu().numpy()[0]
                probs.append(pr)
                last_window=CLASSES[int(np.argmax(pr))]
                mean=np.mean(probs,axis=0)
                prediction=CLASSES[int(np.argmax(mean))]
                confidence=float(np.max(mean))
            frame_out=panel(frame,mode,actual,prediction,confidence,last_window,i+1,len(motion))
            cv2.imshow(TITLE,frame_out)
            if cv2.waitKey(1)&255==27: return None
            i+=1
            # Render each video at its original frame rate, independent of processing latency
            delay=(i/fps)-(time.perf_counter()-start)
            if delay>0:time.sleep(delay)
    finally:
        cap.release()
    if not probs:
        raise ValueError(f'Clip too short for 30-frame prediction: {video}')
    print(f'  RESULT {mode:9s} {actual:13s} => {prediction:13s} '
          f'({confidence:.1%}) {"CORRECT" if prediction==actual else "WRONG"}',flush=True)
    return prediction==actual


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true',help='Only verify input files and checkpoint loading')
    args=ap.parse_args()
    validate()
    if args.check:
        print('Checks passed. Run without --check and screen-record the opened window.')
        return
    cv2.namedWindow(TITLE,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TITLE,W,H)
    try:
        if not title_screen(['3D Human Action Classification','Actual PyTorch execution  /  held-out video clips',
                            '3 classes   |   MLP Baseline vs MLP Augmented'],3): return
        tally={}
        for mode in MODES:
            model=load_model(mode)
            count=0
            if not title_screen([f'RUNNING MLP {mode.upper()}',
                                 'The window predictions will update during each video'],1.2):return
            for cls in CLASSES:
                if not title_screen([f'INPUT: {cls}_Test.mp4',f'MODEL: MLP {mode.upper()}'],.8):return
                outcome=run_clip(model,mode,cls,VIDEO/f'{cls}_Test.mp4',KEYS/cls/f'{cls}_Test.npz')
                if outcome is None:return
                count+=int(outcome)
            tally[mode]=count
        title_screen(['COMPLETE: actual model execution',
                      f'MLP Baseline: {tally["baseline"]}/3   |   MLP Augmented: {tally["augmented"]}/3',
                      '3 distinct videos repeated for 2 model comparisons'],3)
        print('Finished. Screen recording is your demo MP4; no offline demo was generated.')
    finally:
        cv2.destroyAllWindows()

if __name__=='__main__':main()
