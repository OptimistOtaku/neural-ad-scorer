#!/usr/bin/env python3
"""
scripts/validate_study.py
Correlation study: neural impact score vs. YouTube Ad Leaderboard recall rates.
"""
import sys, os, argparse, json, csv
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from pipeline.extractor       import extract_frames, extract_audio, extract_transcript
from pipeline.encoders        import encode_video, encode_audio, encode_text
from pipeline.tribe_inference import predict_voxels
from pipeline.roi_mapper      import voxels_to_roi_scores
from pipeline.scorer          import compute_neural_impact_score

def run_ad(video_path):
    frames     = extract_frames(video_path, fps=1)
    audio_path = extract_audio(video_path, out_path="/tmp/val_audio.wav")
    transcript = extract_transcript(audio_path)
    vid_feat   = encode_video(frames)
    aud_feat   = encode_audio(audio_path)
    text_feat  = encode_text(transcript)
    voxels     = predict_voxels(vid_feat, aud_feat, text_feat)
    roi_scores = voxels_to_roi_scores(voxels)
    return compute_neural_impact_score(roi_scores)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ads_dir",        required=True)
    parser.add_argument("--benchmark_csv",  required=True)
    parser.add_argument("--output",         required=True)
    args = parser.parse_args()

    # Load benchmark
    benchmark = {}
    with open(args.benchmark_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            benchmark[row["ad_filename"]] = float(row["recall_rate"])

    # Score each ad
    nis_scores, recall_rates = [], []
    for fname, recall in benchmark.items():
        video_path = os.path.join(args.ads_dir, fname)
        if not os.path.exists(video_path):
            print(f"  Skipping (not found): {fname}")
            continue
        print(f"  Scoring: {fname}...")
        try:
            result = run_ad(video_path)
            nis_scores.append(result["neural_impact_score"])
            recall_rates.append(recall)
            print(f"    NIS={result['neural_impact_score']}, Recall={recall:.2f}")
        except Exception as e:
            print(f"    ERROR: {e}")

    if len(nis_scores) < 2:
        print("Not enough data points to compute correlation.")
        return

    # Pearson correlation
    from scipy.stats import pearsonr
    r, p = pearsonr(nis_scores, recall_rates)
    summary = {
        "n_ads":       len(nis_scores),
        "pearson_r":   round(r, 4),
        "p_value":     round(p, 6),
        "nis_mean":    round(np.mean(nis_scores), 2),
        "recall_mean": round(np.mean(recall_rates), 4),
    }
    print(f"\nPearson r = {r:.4f}, p = {p:.6f}, n = {len(nis_scores)}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Validation report saved: {args.output}\n")

if __name__ == "__main__":
    main()
