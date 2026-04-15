import axios from 'axios';

const BASE = 'http://localhost:8000';

export async function analyzeAd(videoFile, onProgress) {
  const form = new FormData();
  form.append('video', videoFile);
  const res = await axios.post(`${BASE}/analyze`, form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: e =>
      onProgress && onProgress(Math.round((e.loaded * 100) / e.total)),
  });
  return res.data;
}

export async function healthCheck() {
  const res = await axios.get(`${BASE}/health`);
  return res.data;
}
