import subprocess, os, tempfile
import numpy as np
import cv2

def extract_frames(video_path: str, fps: int = 1) -> list[np.ndarray]:
    """Extract frames from video at given fps using ffmpeg."""
    tmp_dir = tempfile.mkdtemp()
    out_pattern = os.path.join(tmp_dir, "frame_%04d.jpg")
    subprocess.run([
        "ffmpeg", "-i", video_path,
        "-vf", f"fps={fps}",
        "-q:v", "2", out_pattern,
        "-loglevel", "error"
    ], check=True)
    frames = []
    for fname in sorted(os.listdir(tmp_dir)):
        if fname.endswith(".jpg"):
            img = cv2.imread(os.path.join(tmp_dir, fname))
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames  # list of (H, W, 3) uint8 arrays

def extract_audio(video_path: str, out_path: str = "/tmp/audio.wav") -> str:
    """Extract mono 16kHz audio from video."""
    subprocess.run([
        "ffmpeg", "-i", video_path,
        "-ar", "16000", "-ac", "1",
        "-y", out_path,
        "-loglevel", "error"
    ], check=True)
    return out_path

def extract_transcript(audio_path: str) -> str:
    """Transcribe audio using Whisper."""
    import whisper
    model = whisper.load_model("base", download_root="models/whisper")
    result = model.transcribe(audio_path)
    return result["text"].strip()
