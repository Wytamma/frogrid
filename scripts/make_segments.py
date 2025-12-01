#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import cv2

def cv2_fps(video_path: str) -> float:
    # Returns FPS as float using OpenCV
    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise RuntimeError(f"Could not determine FPS from video: {video_path}")
        return fps
    finally:
        cap.release()

def find_label_column(df: pd.DataFrame, search_rows: int = 6) -> int:
    # Scan first few rows to find the column whose cell equals 'B-SOiD labels'
    for r in range(min(search_rows, len(df))):
        for c in range(df.shape[1]):
            val = str(df.iat[r, c])
            if val.strip() == "B-SOiD labels":
                return c
    raise RuntimeError("Could not find 'B-SOiD labels' column.")

def detect_first_data_row(df: pd.DataFrame, label_col: int, start_row_hint: int = 0) -> int:
    # Find the first row where label cell is parseable as integer
    for r in range(start_row_hint, len(df)):
        try:
            v = str(df.iat[r, label_col]).strip()
            if v == "" or v.lower() == "nan":
                continue
            int(float(v))  # accept "3" or "3.0"
            return r
        except Exception:
            continue
    raise RuntimeError("Could not detect first data row for labels.")

def compress_runs(labels):
    # Return list of (label, start_idx, end_idx_inclusive)
    runs = []
    if len(labels) == 0:
        return runs
    cur_label = labels[0]
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur_label:
            runs.append((cur_label, start, i-1))
            cur_label = labels[i]
            start = i
    runs.append((cur_label, start, len(labels)-1))
    return runs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--fps-override", type=float, default=None)
    ap.add_argument("--min-duration-sec", type=float, default=0.0)
    ap.add_argument("--max-duration-sec", type=float, default=0.0)
    args = ap.parse_args()

    # print csv path
    print(f"Processing CSV: {args.csv}")

    # Determine fps
    fps = args.fps_override if args.fps_override else cv2_fps(args.video)
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS: {fps}")

    # Read CSV without assuming header shape
    df = pd.read_csv(args.csv, header=None, low_memory=False)
    label_col = find_label_column(df)
    first_data_row = detect_first_data_row(df, label_col, start_row_hint=0)

    # Extract label series as integers
    # We do not trust any index column; we map rows 0..N-1 to frames.
    raw = df.iloc[first_data_row:, label_col].astype(str).str.strip()
    labels = []
    for v in raw:
        if v == "" or v.lower() == "nan":
            labels.append(None)
        else:
            try:
                labels.append(int(float(v)))
            except Exception:
                labels.append(None)

    # Replace None by previous valid label to avoid breaking runs, or drop rows?
    # Here we drop rows with None (rare in B-SOiD outputs). If present, this
    # will split runs around them.
    clean = [x for x in labels if x is not None]
    if len(clean) == 0:
        raise RuntimeError("No numeric labels found after header.")

    runs = compress_runs(clean)

    # Build segments list
    segments = []
    seg_idx_counter = 0
    for lab, start_f, end_f in runs:
        # end is inclusive, so duration is (end+1-start)/fps
        start_t = start_f / fps
        end_t = (end_f + 1) / fps
        dur = end_t - start_t

        if dur + 1e-9 < args.min_duration_sec:
            continue

        # If max_duration_sec is set and segment is too long, split it
        if args.max_duration_sec > 0 and dur > args.max_duration_sec:
            # Split into multiple segments
            current_start_f = start_f
            while current_start_f <= end_f:
                # Calculate frames for this sub-segment
                max_frames = int(args.max_duration_sec * fps)
                current_end_f = min(current_start_f + max_frames - 1, end_f)
                
                # Calculate timing for this sub-segment
                sub_start_t = current_start_f / fps
                sub_end_t = (current_end_f + 1) / fps
                sub_dur = sub_end_t - sub_start_t
                
                # Only add if it meets minimum duration
                if sub_dur + 1e-9 >= args.min_duration_sec:
                    segments.append({
                        "seg_idx": seg_idx_counter,
                        "label": int(lab),
                        "start_frame": int(current_start_f),
                        "end_frame": int(current_end_f),
                        "start_time": float(sub_start_t),
                        "end_time": float(sub_end_t),
                        "duration": float(sub_dur),
                    })
                    seg_idx_counter += 1
                
                # Move to next sub-segment
                current_start_f = current_end_f + 1
        else:
            # Segment is within max duration, add as-is
            segments.append({
                "seg_idx": seg_idx_counter,
                "label": int(lab),
                "start_frame": int(start_f),
                "end_frame": int(end_f),
                "start_time": float(start_t),
                "end_time": float(end_t),
                "duration": float(dur),
            })
            seg_idx_counter += 1

    # Write outputs
    out_tsv = Path(args.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(segments).to_csv(out_tsv, sep="\t", index=False)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w") as f:
        json.dump({"fps": fps, "segments": segments}, f, indent=2)

if __name__ == "__main__":
    sys.exit(main())
