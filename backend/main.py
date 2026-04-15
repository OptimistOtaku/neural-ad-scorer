import os, shutil, tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pipeline.extractor  import extract_frames, extract_audio, extract_transcript
from pipeline.encoders   import encode_video, encode_audio, encode_text
from pipeline.tribe_inference import predict_voxels
from pipeline.roi_mapper import voxels_to_roi_scores
from pipeline.scorer     import compute_neural_impact_score
from report.generator    import generate_pdf_report

app = FastAPI(title="Neural Ad Impact Scorer API")

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

@app.post("/analyze")
async def analyze_ad(video: UploadFile = File(...)):
    if not video.filename.endswith((".mp4", ".mov", ".avi", ".webm")):
        raise HTTPException(400, "Unsupported format. Upload .mp4, .mov, .avi, or .webm")
    # Save upload to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        shutil.copyfileobj(video.file, tmp)
        tmp_path = tmp.name
    try:
        # 1. Extract
        frames     = extract_frames(tmp_path, fps=1)
        audio_path = extract_audio(tmp_path, out_path=tmp_path + "_audio.wav")
        transcript = extract_transcript(audio_path)
        # 2. Encode
        vid_feat  = encode_video(frames)
        aud_feat  = encode_audio(audio_path)
        text_feat = encode_text(transcript)
        # 3. TRIBE v2 inference
        voxels = predict_voxels(vid_feat, aud_feat, text_feat)
        # 4. ROI mapping + scoring
        roi_scores = voxels_to_roi_scores(voxels)
        result     = compute_neural_impact_score(roi_scores)
        result["transcript"] = transcript
        result["ad_name"]    = video.filename
        # 5. Generate PDF
        pdf_path = generate_pdf_report(result, video.filename)
        result["pdf_url"] = f"/report/{os.path.basename(pdf_path)}"
        return result
    finally:
        os.unlink(tmp_path)

@app.get("/report/{filename}")
def get_report(filename: str):
    path = os.path.join("/tmp/reports", filename)
    if not os.path.exists(path):
        raise HTTPException(404, "Report not found")
    return FileResponse(path, media_type="application/pdf", filename=filename)

@app.get("/health")
def health():
    return {"status": "ok"}
