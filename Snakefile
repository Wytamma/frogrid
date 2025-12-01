import os
import pandas as pd
from pathlib import Path
import glob

configfile: "config.yaml"

def get_csv_from_video(video_path):
    """Derive CSV path from video path"""
    video_path = Path(video_path)
    # Extract the base filename without extension
    base_name = video_path.stem
    # Look for CSV files in the BSOID subdirectory that contain the base name
    bsoid_dir = video_path.parent / "BSOID"
    if not bsoid_dir.exists():
        raise FileNotFoundError(f"BSOID directory not found: {bsoid_dir}")
    
    # Find CSV files that contain the base name
    csv_files = list(bsoid_dir.glob(f"*_pose_*{base_name}*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found for {base_name} in {bsoid_dir}")
    
    return str(csv_files[0])

def generate_samples_from_pattern():
    """Generate samples dict from video_pattern"""
    if "samples" in config and config["samples"]:
        # If samples are explicitly defined, use them
        return config["samples"]
    
    if "video_pattern" not in config:
        raise ValueError("Either 'samples' or 'video_pattern' must be defined in config")
    
    pattern = config["video_pattern"]
    video_files = glob.glob(pattern)
    
    if not video_files:
        raise ValueError(f"No video files found matching pattern: {pattern}")
    
    samples = {}
    skipped_videos = []
    
    for video_path in sorted(video_files):
        # Use the filename without extension as the sample name
        sample_name = Path(video_path).stem
        
        # Check if corresponding CSV file exists
        try:
            csv_path = get_csv_from_video(video_path)
            if Path(csv_path).exists():
                samples[sample_name] = {"video": video_path}
            else:
                skipped_videos.append(f"{video_path} (CSV not found: {csv_path})")
        except FileNotFoundError as e:
            skipped_videos.append(f"{video_path} ({str(e)})")
    
    if skipped_videos:
        print(f"Skipped {len(skipped_videos)} videos due to missing CSV files:")
        for skipped in skipped_videos[:10]:  # Show first 10
            print(f"  - {skipped}")
        if len(skipped_videos) > 10:
            print(f"  ... and {len(skipped_videos) - 10} more")
    
    if not samples:
        raise ValueError("No valid video-CSV pairs found")
    
    print(f"Found {len(samples)} valid video-CSV pairs")
    return samples

# Generate samples automatically
config["samples"] = generate_samples_from_pattern()
SAMPLES = list(config["samples"].keys())
OUTDIR = Path(config.get("outdir", "clips"))
WORKDIR = Path(config.get("workdir", "work"))
MIN_DUR = float(config.get("min_duration_sec", 0.0))
FPS_OVERRIDE = config.get("fps_override", None)

def get_segment_start(segments_tsv_path, seg_idx):
    """Get start time for a specific segment index"""
    df = pd.read_csv(segments_tsv_path, sep="\t")
    row = df.loc[df["seg_idx"] == seg_idx]
    if row.empty:
        raise ValueError(f"Segment {seg_idx} not found in {segments_tsv_path}")
    return f"{float(row.iloc[0]['start_time']):.6f}"

def get_segment_duration(segments_tsv_path, seg_idx):
    """Get duration for a specific segment index"""
    df = pd.read_csv(segments_tsv_path, sep="\t")
    row = df.loc[df["seg_idx"] == seg_idx]
    if row.empty:
        raise ValueError(f"Segment {seg_idx} not found in {segments_tsv_path}")
    return f"{float(row.iloc[0]['duration']):.6f}"

def get_all_labels():
    """Get all unique labels across all samples"""
    labels = set()
    for sample in SAMPLES:
        ckpt = checkpoints.compute_segments.get(sample=sample)
        seg_tsv = ckpt.output.segments_tsv
        df = pd.read_csv(seg_tsv, sep="\t")
        labels.update(df['label'].unique())
    return sorted(labels)

def get_clips_for_label(label):
    """Get all clip files for a specific label"""
    clips = []
    for sample in SAMPLES:
        ckpt = checkpoints.compute_segments.get(sample=sample)
        seg_tsv = ckpt.output.segments_tsv
        df = pd.read_csv(seg_tsv, sep="\t")
        label_rows = df[df['label'] == label]
        for row in label_rows.itertuples(index=False):
            clip_path = OUTDIR / str(label) / f"{sample}_seg{row.seg_idx}_frames{row.start_frame}-{row.end_frame}.mp4"
            clips.append(str(clip_path))
    return clips

ruleorder: all > cut_segment > align_egocentric > compute_segments

rule all:
    input:
        lambda wildcards: expand_outputs()

def expand_outputs():
    # After checkpoint runs, read its segments.tsv to expand outputs.
    outs = []
    for sample in SAMPLES:
        ckpt = checkpoints.compute_segments.get(sample=sample)
        seg_tsv = ckpt.output.segments_tsv
        df = pd.read_csv(seg_tsv, sep="\t")
        for row in df.itertuples(index=False):
            # Example output file name:
            # clips/{label}/{sample}_seg{seg_idx}_frames{start}-{end}.mp4
            out = OUTDIR / str(row.label) / f"{sample}_seg{row.seg_idx}_frames{row.start_frame}-{row.end_frame}.mp4"
            outs.append(str(out))
    
    # Add grid videos for each label
    labels = get_all_labels()
    for label in labels:
        grid_out = OUTDIR / f"grid_label_{label}.mp4"
        outs.append(str(grid_out))
    
    return outs

checkpoint compute_segments:
    input:
        video=lambda wc: config["samples"][wc.sample]["video"]
    output:
        segments_tsv=str(WORKDIR / "{sample}" / "segments.tsv"),
        segments_json=str(WORKDIR / "{sample}" / "segments.json")
    params:
        csv=lambda wc: get_csv_from_video(config["samples"][wc.sample]["video"]),
        fps_override=lambda wc: f"--fps-override {config['fps_override']}" if config.get('fps_override') else "",
        min_dur=lambda wc: f"--min-duration-sec {config.get('min_duration_sec', 0.0)}",
        max_dur=lambda wc: f"--max-duration-sec {config.get('max_duration_sec', 0.0)}"
    conda:
        "envs/workflow.yaml"
    shell:
        """
        python scripts/make_segments.py \
          --csv {params.csv} \
          --video {input.video} \
          --out-tsv {output.segments_tsv} \
          --out-json {output.segments_json} \
          {params.fps_override} \
          {params.min_dur} \
          {params.max_dur}
        """

rule align_egocentric:
    input:
        video=lambda wc: config["samples"][wc.sample]["video"],
        segments_tsv=str(WORKDIR / "{sample}" / "segments.tsv")
    output:
        aligned_video=str(WORKDIR / "{sample}" / "aligned.mp4")
    params:
        csv=lambda wc: get_csv_from_video(config["samples"][wc.sample]["video"]),
        crop_size=lambda wc: config.get('crop_box_size', 300),
        conf=lambda wc: config.get('confidence_threshold', 0.5),
        min_vec=lambda wc: config.get('min_vector_px', 5.0),
        rotate_flag=lambda wc: "--enable-rotation" if config.get('enable_rotation', True) else "",
        ema_center=lambda wc: config.get('ema_center_alpha', 0.4),
        ema_angle=lambda wc: config.get('ema_angle_alpha', 0.4),
        hold=lambda wc: config.get('hold_frames', 5),
        border=lambda wc: config.get('border_mode', 'replicate')
    conda:
        "envs/workflow.yaml"
    shell:
        """
        python scripts/align_egocentric.py \
          --video {input.video} \
          --csv {params.csv} \
          --out {output.aligned_video} \
          --crop-size {params.crop_size} \
          --confidence-threshold {params.conf} \
          --min-vector {params.min_vec} \
          {params.rotate_flag} \
          --ema-center-alpha {params.ema_center} \
          --ema-angle-alpha {params.ema_angle} \
          --hold-frames {params.hold} \
          --border-mode {params.border} \
          --debug-points
        """

rule cut_segment:
    input:
        video=str(WORKDIR / "{sample}" / "aligned.mp4"),
        segments_tsv=str(WORKDIR / "{sample}" / "segments.tsv")
    output:
        clip=str(OUTDIR / "{label}" / "{sample}_seg{seg_idx}_frames{start}-{end}.mp4")
    params:
        seg_idx=lambda wc: int(wc.seg_idx),
        start_time=lambda wc: get_segment_start(str(WORKDIR / wc.sample / "segments.tsv"), int(wc.seg_idx)),
        duration=lambda wc: get_segment_duration(str(WORKDIR / wc.sample / "segments.tsv"), int(wc.seg_idx))
    conda:
        "envs/workflow.yaml"
    shell:
        """
        python scripts/split_segment.py \
          --video {input.video} \
          --start {params.start_time} \
          --duration {params.duration} \
          --out {output.clip}
        """

rule create_grid:
    input:
        clips=lambda wc: get_clips_for_label(int(wc.label))
    output:
        grid=str(OUTDIR / "grid_label_{label}.mp4")
    params:
        segments_dir=lambda wc: str(OUTDIR / wc.label),
        fps=lambda wc: config.get('fps_override', 15.0),
        cell_size=lambda wc: config.get('grid_cell_size', '320x320'),
        cols=lambda wc: config.get('grid_cols', 0)
    conda:
        "envs/workflow.yaml"
    shell:
        """
        python scripts/create_segment_grid.py \
          --segments {params.segments_dir} \
          --out {output.grid} \
          --fps {params.fps} \
          --cell {params.cell_size} \
          --cols {params.cols}
        """
