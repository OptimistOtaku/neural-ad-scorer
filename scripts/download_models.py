#!/usr/bin/env python3
"""
scripts/download_models.py
One-shot download of all model weights needed by the pipeline.
"""
import os
from huggingface_hub import snapshot_download
from transformers import (
    VideoMAEModel, VideoMAEFeatureExtractor,
    Wav2Vec2Model, Wav2Vec2Processor,
    RobertaModel, RobertaTokenizer,
)
import whisper
import nilearn.datasets as nds

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def p(label, done=False):
    status = "✓" if done else "→"
    print(f"  [{status}] {label}")

print("\n=== Neural Ad Impact Scorer — Model Download ===\n")

# TRIBE v2
p("Downloading TRIBE v2 weights (~4.2 GB)...")
snapshot_download(
    repo_id="facebook/tribe-v2",
    local_dir=os.path.join(BASE, "models", "tribe_v2_weights"),
    ignore_patterns=["*.msgpack", "*.h5"],
)
p("TRIBE v2 weights downloaded.", done=True)

# VideoMAE
p("Downloading VideoMAE (MCG-NJU/videomae-base)...")
VideoMAEFeatureExtractor.from_pretrained("MCG-NJU/videomae-base",
    cache_dir=os.path.join(BASE, "models", "videomae"))
VideoMAEModel.from_pretrained("MCG-NJU/videomae-base",
    cache_dir=os.path.join(BASE, "models", "videomae"))
p("VideoMAE downloaded.", done=True)

# Wav2Vec2
p("Downloading Wav2Vec2 (facebook/wav2vec2-base-960h)...")
Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h",
    cache_dir=os.path.join(BASE, "models", "wav2vec2"))
Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h",
    cache_dir=os.path.join(BASE, "models", "wav2vec2"))
p("Wav2Vec2 downloaded.", done=True)

# RoBERTa
p("Downloading RoBERTa (roberta-base)...")
RobertaTokenizer.from_pretrained("roberta-base",
    cache_dir=os.path.join(BASE, "models", "roberta"))
RobertaModel.from_pretrained("roberta-base",
    cache_dir=os.path.join(BASE, "models", "roberta"))
p("RoBERTa downloaded.", done=True)

# Whisper
p("Downloading Whisper (base)...")
whisper.load_model("base", download_root=os.path.join(BASE, "models", "whisper"))
p("Whisper downloaded.", done=True)

# Brain atlases
p("Pre-fetching brain atlases (nilearn)...")
nds.fetch_atlas_destrieux_2009(data_dir=os.path.join(BASE, "atlases"))
nds.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm",
    data_dir=os.path.join(BASE, "atlases"))
p("Brain atlases ready.", done=True)

print("\n=== All downloads complete ===\n")
