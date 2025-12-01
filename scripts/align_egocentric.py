#!/usr/bin/env python3
import argparse
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import math


def extract_pose_data(csv_path):
    """Extract head and tail positions from DLC CSV file
    This implementation assumes DLC-style 3 header rows but falls back to simple indexing.
    """
    # Try DLC style first (3 header rows: scorer, bodyparts, coords)
    try:
        df = pd.read_csv(csv_path, header=[0, 1, 2])
        # Normalize columns: MultiIndex (scorer, part, coord)
        cols = df.columns
        # Heuristic: find columns for head and tail x,y,likelihood
        def find_part(part_name):
            # Try exact and case-insensitive matches
            candidates = [c for c in cols if isinstance(c, tuple) and c[1] and str(c[1]).lower() == part_name]
            if not candidates:
                # Try contains
                candidates = [c for c in cols if isinstance(c, tuple) and c[1] and part_name in str(c[1]).lower()]
            return candidates

        head_cols = find_part("head")
        tail_cols = find_part("tail")
        def get_xyL(part_cols):
            # Map coord -> series
            mapping = {str(c[2]).lower(): df[c].values for c in part_cols if len(c) >= 3}
            return mapping.get('x'), mapping.get('y'), mapping.get('likelihood')

        hx, hy, hl = get_xyL(head_cols)
        tx, ty, tl = get_xyL(tail_cols)
        if hx is not None and hy is not None and hl is not None and tx is not None and ty is not None and tl is not None:
            return {
                'head_x': np.asarray(hx),
                'head_y': np.asarray(hy),
                'head_likelihood': np.asarray(hl),
                'tail_x': np.asarray(tx),
                'tail_y': np.asarray(ty),
                'tail_likelihood': np.asarray(tl)
            }
    except Exception:
        pass

    # Fallback: skip header rows and use fixed column indices as previously
    data_start_row = 3
    pose_df = pd.read_csv(csv_path, skiprows=data_start_row)
    # Guard for short columns
    if pose_df.shape[1] < 9:
        raise RuntimeError(f"Pose CSV has insufficient columns: {pose_df.shape[1]}")
    head_x = pose_df.iloc[:, 3]
    head_y = pose_df.iloc[:, 4]
    head_likelihood = pose_df.iloc[:, 5]
    tail_x = pose_df.iloc[:, 6]
    tail_y = pose_df.iloc[:, 7]
    tail_likelihood = pose_df.iloc[:, 8]
    return {
        'head_x': head_x.values,
        'head_y': head_y.values,
        'head_likelihood': head_likelihood.values,
        'tail_x': tail_x.values,
        'tail_y': tail_y.values,
        'tail_likelihood': tail_likelihood.values
    }


def normalize_angle_deg(a):
    """Normalize angle in degrees to [-180, 180)."""
    a = (a + 180.0) % 360.0 - 180.0
    return a


def smooth_angle(prev_deg, curr_deg, alpha):
    """EMA smoothing for angles in degrees, handling wrap-around.
    new = prev + alpha * shortest_delta(prev->curr)
    """
    if prev_deg is None:
        return curr_deg
    delta = normalize_angle_deg(curr_deg - prev_deg)
    return normalize_angle_deg(prev_deg + alpha * delta)


def clamp(val, low, high):
    return max(low, min(high, val))


def apply_rotation(img, center, angle_deg, border_mode):
    """Rotate image around center by angle_deg. Returns rotated image and rotation matrix."""
    (h, w) = img.shape[:2]
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    border = cv2.BORDER_REPLICATE
    if border_mode == 'reflect':
        border = cv2.BORDER_REFLECT
    elif border_mode == 'constant':
        border = cv2.BORDER_CONSTANT
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)
    return rotated, M


def transform_point(M, x, y):
    nx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    ny = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    return nx, ny


def crop_square(img, center_x, center_y, crop_size):
    """Crop a square around center; pad if needed to ensure exact size."""
    h, w = img.shape[:2]
    half = crop_size // 2
    x1 = int(math.floor(center_x - half))
    y1 = int(math.floor(center_y - half))
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    pad_left = pad_top = pad_right = pad_bottom = 0
    if x1 < 0:
        pad_left = -x1
        x1 = 0
    if y1 < 0:
        pad_top = -y1
        y1 = 0
    if x2 > w:
        pad_right = x2 - w
        x2 = w
    if y2 > h:
        pad_bottom = y2 - h
        y2 = h

    crop = img[y1:y2, x1:x2]

    if any(p > 0 for p in (pad_left, pad_top, pad_right, pad_bottom)):
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_REPLICATE
        )

    # Ensure exact size
    if crop.shape[0] != crop_size or crop.shape[1] != crop_size:
        crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return crop, (x1 - pad_left, y1 - pad_top, x2 + pad_right, y2 + pad_bottom)


def main():
    parser = argparse.ArgumentParser(description="Apply egocentric alignment to video")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--csv", required=True, help="CSV file with pose data")
    parser.add_argument("--out", required=True, help="Output video path")
    parser.add_argument("--crop-size", type=int, default=300, help="Size of crop box")
    parser.add_argument("--confidence-threshold", type=float, default=0.5, help="Min confidence for pose points")
    parser.add_argument("--min-vector", type=float, default=5.0, help="Min head-tail distance to be reliable (pixels)")
    parser.add_argument("--enable-rotation", action="store_true", help="Enable rotation to align head-tail vertically")
    parser.add_argument("--ema-center-alpha", type=float, default=0.4, help="EMA alpha for center smoothing (0..1)")
    parser.add_argument("--ema-angle-alpha", type=float, default=0.4, help="EMA alpha for angle smoothing (0..1)")
    parser.add_argument("--hold-frames", type=int, default=5, help="Frames to hold last good pose before full fallback")
    parser.add_argument("--border-mode", type=str, default="replicate", choices=["replicate", "reflect", "constant"], help="Border mode for rotation/cropping")
    parser.add_argument("--debug-points", action="store_true", help="Write debug video with overlays (rotated frame)")
    args = parser.parse_args()

    # Extract pose data
    pose = extract_pose_data(args.csv)

    # Open input video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (args.crop_size, args.crop_size))

    debug_writer = None
    if args.debug_points:
        # Debug video same size as input, using rotated frame for accurate crop visualization
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, sample = cap.read()
        if ok:
            h0, w0 = sample.shape[:2]
            debug_path = out_path.parent / f"{out_path.stem}_debug{out_path.suffix}"
            debug_writer = cv2.VideoWriter(str(debug_path), fourcc, fps, (w0, h0))
            print(f"Debug video will be saved to: {debug_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if not writer.isOpened():
        raise RuntimeError("Failed to open output writer for aligned video")

    # State for smoothing/hold
    prev_center = None  # (x,y)
    prev_angle = None   # degrees in [-180,180)
    hold_left = 0

    frame_idx = 0
    processed_frames = 0
    fallback_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]

        # Read pose for this frame if available
        reliable = False
        raw_head = raw_tail = None
        head_conf = tail_conf = 0.0
        if frame_idx < len(pose['head_x']):
            hx = pose['head_x'][frame_idx]
            hy = pose['head_y'][frame_idx]
            tx = pose['tail_x'][frame_idx]
            ty = pose['tail_y'][frame_idx]
            head_conf = float(pose['head_likelihood'][frame_idx])
            tail_conf = float(pose['tail_likelihood'][frame_idx])
            if not (np.isnan(hx) or np.isnan(hy) or np.isnan(tx) or np.isnan(ty)):
                if head_conf >= args.confidence_threshold and tail_conf >= args.confidence_threshold:
                    if 0 <= hx < w and 0 <= hy < h and 0 <= tx < w and 0 <= ty < h:
                        # Check vector magnitude
                        vdx = hx - tx
                        vdy = hy - ty
                        dist = math.hypot(vdx, vdy)
                        if dist >= args.min_vector:
                            reliable = True
                            raw_head = (float(hx), float(hy))
                            raw_tail = (float(tx), float(ty))
        
        status = "reliable" if reliable else ("hold" if hold_left > 0 else "fallback")

        if reliable:
            cx = (raw_head[0] + raw_tail[0]) * 0.5
            cy = (raw_head[1] + raw_tail[1]) * 0.5
            # Angle of vector tail->head in degrees (atan2 gives angle from +x)
            angle = math.degrees(math.atan2(raw_head[1] - raw_tail[1], raw_head[0] - raw_tail[0]))
            # Target: head above tail => vector pointing up => 90 degrees
            rot_needed = 90.0 - angle
            # Smooth center and rotation
            if prev_center is None:
                sm_cx, sm_cy = cx, cy
            else:
                sm_cx = (1.0 - args.ema_center_alpha) * prev_center[0] + args.ema_center_alpha * cx
                sm_cy = (1.0 - args.ema_center_alpha) * prev_center[1] + args.ema_center_alpha * cy
            sm_angle = smooth_angle(prev_angle, rot_needed, args.ema_angle_alpha)
            prev_center = (sm_cx, sm_cy)
            prev_angle = sm_angle
            hold_left = args.hold_frames
        elif hold_left > 0 and prev_center is not None and prev_angle is not None:
            sm_cx, sm_cy = prev_center
            sm_angle = prev_angle
            hold_left -= 1
        else:
            # Full fallback to center frame, no rotation
            sm_cx, sm_cy = w * 0.5, h * 0.5
            sm_angle = 0.0
            prev_center = (sm_cx, sm_cy)
            prev_angle = sm_angle
            hold_left = 0

        # Rotate around smoothed center if enabled
        rot_deg = sm_angle if args.enable_rotation else 0.0
        rotated, M = apply_rotation(frame, (sm_cx, sm_cy), rot_deg, args.border_mode)

        # Crop in rotated frame centered at same point
        crop, crop_rect = crop_square(rotated, sm_cx, sm_cy, args.crop_size)
        processed_frames += 1 if reliable else 0
        fallback_frames += 0 if reliable or hold_left > 0 else 1

        # Debug overlays on rotated frame (so crop box is exact)
        if debug_writer is not None:
            dbg = rotated.copy()
            # Draw crop box
            half = args.crop_size // 2
            tl = (int(round(sm_cx - half)), int(round(sm_cy - half)))
            br = (int(round(sm_cx + half)), int(round(sm_cy + half)))
            cv2.rectangle(dbg, tl, br, (0, 255, 255), 2)
            # Draw center
            cv2.circle(dbg, (int(round(sm_cx)), int(round(sm_cy))), 6, (0, 255, 0), -1)
            # Draw head/tail transformed if available
            if raw_head is not None and raw_tail is not None:
                hx_r, hy_r = transform_point(M, raw_head[0], raw_head[1])
                tx_r, ty_r = transform_point(M, raw_tail[0], raw_tail[1])
                cv2.circle(dbg, (int(round(hx_r)), int(round(hy_r))), 8, (0, 0, 255), -1)
                cv2.circle(dbg, (int(round(tx_r)), int(round(ty_r))), 8, (255, 0, 0), -1)
                cv2.line(dbg, (int(round(hx_r)), int(round(hy_r))), (int(round(tx_r)), int(round(ty_r))), (0, 255, 0), 2)
            # Text
            cv2.putText(dbg, f"frame {frame_idx} | {status} | rot={rot_deg:.1f} deg", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if not reliable:
                cv2.putText(dbg, "POSE UNRELIABLE" if hold_left == 0 else "USING HOLD", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            debug_writer.write(dbg)

        # Ensure correct format
        if crop.dtype != np.uint8:
            crop = crop.astype(np.uint8)
        writer.write(crop)
        frame_idx += 1

    cap.release()
    writer.release()
    if debug_writer is not None:
        debug_writer.release()
        print("Debug video saved with rotated overlays")

    print(f"Egocentric alignment complete: {args.out}")
    print(f"Processed {processed_frames} frames with reliable pose, {fallback_frames} full fallbacks")
    total_frames = processed_frames + fallback_frames
    if total_frames > 0:
        print(f"Reliable pose rate: {processed_frames/total_frames*100:.1f}%")


if __name__ == "__main__":
    main()
