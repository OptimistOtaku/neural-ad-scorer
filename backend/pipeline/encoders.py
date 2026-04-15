import torch
import numpy as np
from transformers import (
    VideoMAEModel, VideoMAEFeatureExtractor,
    Wav2Vec2Model, Wav2Vec2Processor,
    RobertaModel, RobertaTokenizer,
)
import soundfile as sf

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Video encoder ─────────────────────────────────────────────────────────────
_videomae_extractor = None
_videomae_model = None

def encode_video(frames: list) -> np.ndarray:
    """Encode video frames → (T, D) feature array using VideoMAE."""
    global _videomae_extractor, _videomae_model
    if _videomae_model is None:
        _videomae_extractor = VideoMAEFeatureExtractor.from_pretrained(
            "MCG-NJU/videomae-base", cache_dir="../models/videomae")
        _videomae_model = VideoMAEModel.from_pretrained(
            "MCG-NJU/videomae-base", cache_dir="../models/videomae").to(DEVICE).eval()
    # VideoMAE expects clips of 16 frames; we chunk and average
    features = []
    chunk_size = 16
    for i in range(0, max(len(frames) - chunk_size + 1, 1), chunk_size // 2):
        chunk = frames[i:i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = chunk + [chunk[-1]] * (chunk_size - len(chunk))
        inputs = _videomae_extractor(chunk, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = _videomae_model(**inputs)
        features.append(out.last_hidden_state.mean(dim=1).squeeze().cpu().numpy())
    return np.stack(features)  # (T_chunks, 768)

# ── Audio encoder ─────────────────────────────────────────────────────────────
_wav2vec_processor = None
_wav2vec_model = None

def encode_audio(audio_path: str) -> np.ndarray:
    """Encode audio → (T, D) feature array using Wav2Vec2."""
    global _wav2vec_processor, _wav2vec_model
    if _wav2vec_model is None:
        _wav2vec_processor = Wav2Vec2Processor.from_pretrained(
            "facebook/wav2vec2-base-960h", cache_dir="../models/wav2vec2")
        _wav2vec_model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base-960h", cache_dir="../models/wav2vec2").to(DEVICE).eval()
    audio, sr = sf.read(audio_path)
    assert sr == 16000, "Audio must be 16kHz mono"
    # Process in 5-second chunks
    chunk_samples = 16000 * 5
    features = []
    for i in range(0, len(audio), chunk_samples):
        chunk = audio[i:i + chunk_samples]
        inputs = _wav2vec_processor(
            chunk, sampling_rate=16000, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = _wav2vec_model(**inputs)
        features.append(out.last_hidden_state.mean(dim=1).squeeze().cpu().numpy())
    return np.stack(features)  # (T_chunks, 768)

# ── Text encoder ──────────────────────────────────────────────────────────────
_roberta_tokenizer = None
_roberta_model = None

def encode_text(transcript: str) -> np.ndarray:
    """Encode transcript → (1, D) feature array using RoBERTa."""
    global _roberta_tokenizer, _roberta_model
    if _roberta_model is None:
        _roberta_tokenizer = RobertaTokenizer.from_pretrained(
            "roberta-base", cache_dir="../models/roberta")
        _roberta_model = RobertaModel.from_pretrained(
            "roberta-base", cache_dir="../models/roberta").to(DEVICE).eval()
    # Split into 512-token chunks if needed
    sentences = transcript.split(". ")
    all_features = []
    for sentence in sentences:
        if not sentence.strip(): continue
        inputs = _roberta_tokenizer(
            sentence, return_tensors="pt",
            max_length=512, truncation=True, padding="max_length").to(DEVICE)
        with torch.no_grad():
            out = _roberta_model(**inputs)
        all_features.append(out.last_hidden_state[:, 0, :].squeeze().cpu().numpy())
    if not all_features:
        # fallback empty
        all_features.append(np.zeros(768, dtype=np.float32))
    return np.stack(all_features)  # (N_sentences, 768)
