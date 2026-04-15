import sys, torch
import numpy as np
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../tribev2")))

from tribe.model import TribeV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_tribe_model = None

def load_tribe():
    global _tribe_model
    if _tribe_model is None:
        print("Loading TRIBE v2 (one-time, ~10 seconds)...")
        _tribe_model = TribeV2.from_pretrained("../models/tribe_v2_weights")
        _tribe_model = _tribe_model.to(DEVICE).eval()
    return _tribe_model

def predict_voxels(
    video_features: np.ndarray,
    audio_features: np.ndarray,
    text_features: np.ndarray,
) -> np.ndarray:
    """
    Run TRIBE v2 forward pass.
    Returns: voxel_predictions of shape (70000,) — predicted fMRI activation.
    """
    model = load_tribe()
    # Align temporal dimensions by interpolating to common length
    T = min(len(video_features), len(audio_features))
    if T == 0:
        T = 1
        if len(video_features) == 0: video_features = np.zeros((1, 768))
        if len(audio_features) == 0: audio_features = np.zeros((1, 768))

    vf = torch.tensor(video_features[:T], dtype=torch.float32).unsqueeze(0).to(DEVICE)
    af = torch.tensor(audio_features[:T], dtype=torch.float32).unsqueeze(0).to(DEVICE)
    # Text is sentence-level, not time-aligned — use mean pooled representation
    tf = torch.tensor(text_features.mean(axis=0), dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(
            video_features=vf,
            audio_features=af,
            text_features=tf,
        )
    # TRIBE v2 output is a dict with key "brain_response" of shape (1, n_voxels)
    voxels = output["brain_response"].squeeze().cpu().numpy()
    return voxels  # shape: (70000,)
