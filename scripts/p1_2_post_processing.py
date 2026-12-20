import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Post-process raw keypoints and optionally visualize before/after")
    parser.add_argument("--name", default="motion", help="Input file prefix, e.g. motion")
    parser.add_argument("--visualize", action="store_true", help="Open Viser with both motions")
    parser.add_argument("--fps", type=float, default=30.0, help="Playback fps")
    args = parser.parse_args()
    path = os.path.join(RAW_KEYPOINTS_DIR, f"{args.name}.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Raw data not found: {path}. Run extraction first.")
    raw_seq = load_raw_keypoints(path)
    if raw_seq.ndim != 3 or raw_seq.shape[1:] != (33, 3):
        raise ValueError(f"Unexpected keypoint array shape: {raw_seq.shape}")
    raw_seq = raw_seq.astype(np.float64)
    raw_out_path = os.path.join(OUT_DIR, f"{args.name}_raw.npy")
    np.save(raw_out_path, raw_seq)
    target_seq = create_height_corrected_target(raw_seq)
    target_out_path = os.path.join(OUT_DIR, f"{args.name}_target.npy")
    np.save(target_out_path, target_seq)
    export_unity_csv(target_seq, os.path.join(OUT_DIR, f"{args.name}_target.csv"))
    print(f"Saved raw: {raw_out_path}")
    print(f"Saved target: {target_out_path}")
    print(f"Frames: {raw_seq.shape[0]}, Landmarks: {raw_seq.shape[1]}")
    if args.visualize:
        vis = PoseViser(fps=args.fps)
        print("Open http://localhost:4242 in your browser. Press Ctrl+C to stop.")
        vis.play_two_sequences(raw_seq, target_seq, offset=1.5)

if __name__ == "__main__":
    main()
