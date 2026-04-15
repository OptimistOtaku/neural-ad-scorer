#!/usr/bin/env python3
"""
scripts/test_pipeline.py
End-to-end test of the full Neural Ad pipeline without the frontend.
"""
import sys, os, argparse

# Make sure backend/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from pipeline.extractor      import extract_frames, extract_audio, extract_transcript
from pipeline.encoders       import encode_video, encode_audio, encode_text
from pipeline.tribe_inference import predict_voxels
from pipeline.roi_mapper     import voxels_to_roi_scores
from pipeline.scorer         import compute_neural_impact_score
from report.generator        import generate_pdf_report

def bar(score, width=9):
    filled = int(round(score / 100 * width))
    return "█" * filled + "░" * (width - filled)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to .mp4 ad file")
    args = parser.parse_args()

    video_path = args.video
    if not os.path.exists(video_path):
        print(f"Error: file not found: {video_path}")
        sys.exit(1)

    print(f"\nProcessing: {video_path}\n")

    print("Extracting frames...", end="  ", flush=True)
    frames = extract_frames(video_path, fps=1)
    print(f"done ({len(frames)} frames)")

    print("Extracting audio...", end="   ", flush=True)
    audio_path = extract_audio(video_path, out_path="/tmp/test_audio.wav")
    print("done")

    print("Transcribing...", end="        ", flush=True)
    transcript = extract_transcript(audio_path)
    print(f"done ({len(transcript.split())} words)")

    print("Encoding video...", end="      ", flush=True)
    vid_feat = encode_video(frames)
    print(f"done (shape: {vid_feat.shape})")

    print("Encoding audio...", end="      ", flush=True)
    aud_feat = encode_audio(audio_path)
    print(f"done (shape: {aud_feat.shape})")

    print("Encoding text...", end="       ", flush=True)
    text_feat = encode_text(transcript)
    print(f"done (shape: {text_feat.shape})")

    print("TRIBE v2 inference...", end="  ", flush=True)
    voxels = predict_voxels(vid_feat, aud_feat, text_feat)
    print(f"done ({len(voxels)} voxels)")

    print("ROI mapping...", end="         ", flush=True)
    roi_scores = voxels_to_roi_scores(voxels)
    result = compute_neural_impact_score(roi_scores)
    print("done\n")

    name_map = {
        "amygdala_zone":      "Amygdala Zone         ",
        "vmPFC":              "vmPFC (Decision)      ",
        "nucleus_accumbens":  "Nucleus Accumbens     ",
        "fusiform_face_area": "Fusiform Face Area    ",
        "hippocampal":        "Hippocampal Formation ",
        "anterior_cingulate": "Anterior Cingulate    ",
    }

    print("─" * 44)
    print(f"  NEURAL IMPACT SCORE:   {result['neural_impact_score']} / 100")
    print(f"  Grade:                 {result['grade']}")
    print("─" * 44)
    for k, v in roi_scores.items():
        alert = "  ✓ (below alert threshold)" if k == "anterior_cingulate" and not result["annoyance_alert"] else ""
        print(f"  {name_map.get(k, k)}{v:5.1f}   {bar(v)}{alert}")
    print()

    pdf_path = generate_pdf_report(result, os.path.basename(video_path))
    print(f"  PDF report saved: {pdf_path}")
    print("─" * 44 + "\n")

if __name__ == "__main__":
    main()
