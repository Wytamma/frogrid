#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.start < 0 or args.duration <= 0:
        raise RuntimeError("start must be >= 0 and duration > 0")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Re-encode video for accurate cuts; leave audio to ffmpeg defaults.
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{args.start:.6f}",
        "-i", args.video,
        "-t", f"{args.duration:.6f}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-movflags", "+faststart",
        out_path.as_posix(),
    ]
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    sys.exit(main())
