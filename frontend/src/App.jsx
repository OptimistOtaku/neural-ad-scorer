import { useState, useCallback, useRef } from 'react';
import './index.css';
import NeuralRadar from './components/RadarChart';
import { analyzeAd } from './api';

const ROI_LABELS = {
  amygdala_zone:      'Amygdala Zone',
  vmPFC:              'vmPFC (Decision)',
  nucleus_accumbens:  'Nucleus Accumbens',
  fusiform_face_area: 'Fusiform Face Area',
  hippocampal:        'Hippocampal Formation',
  anterior_cingulate: 'Anterior Cingulate',
};

const STEPS = [
  'Extracting frames & audio',
  'Running encoders',
  'TRIBE v2 inference',
  'Mapping brain regions',
  'Generating report',
];

export default function App() {
  const [file, setFile]         = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading]   = useState(false);
  const [progress, setProgress] = useState(0);
  const [stepIdx, setStepIdx]   = useState(0);
  const [result, setResult]     = useState(null);
  const [error, setError]       = useState(null);
  const inputRef                = useRef();

  /* Simulate step advancement while backend works */
  const advanceSteps = useCallback(() => {
    let idx = 0;
    const iv = setInterval(() => {
      idx = Math.min(idx + 1, STEPS.length - 1);
      setStepIdx(idx);
      if (idx === STEPS.length - 1) clearInterval(iv);
    }, 15000); // each step ~15s
    return iv;
  }, []);

  const handleFile = useCallback((f) => {
    if (!f) return;
    const ext = f.name.split('.').pop().toLowerCase();
    if (!['mp4', 'mov', 'avi', 'webm'].includes(ext)) {
      setError('Please upload a .mp4, .mov, .avi, or .webm file.');
      return;
    }
    setFile(f);
    setError(null);
    setResult(null);
  }, []);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files[0];
    handleFile(f);
  }, [handleFile]);

  const onDragOver = (e) => { e.preventDefault(); setDragOver(true); };
  const onDragLeave = () => setDragOver(false);

  const runAnalysis = async () => {
    if (!file) return;
    setLoading(true);
    setProgress(0);
    setStepIdx(0);
    setError(null);
    setResult(null);

    const stepTimer = advanceSteps();
    try {
      const data = await analyzeAd(file, (pct) => setProgress(pct));
      setResult(data);
    } catch (err) {
      setError(
        err?.response?.data?.detail ||
        err?.message ||
        'An unknown error occurred. Is the backend running?'
      );
    } finally {
      clearInterval(stepTimer);
      setLoading(false);
    }
  };

  const reset = () => {
    setFile(null); setResult(null); setError(null);
    setProgress(0); setStepIdx(0);
  };

  return (
    <div className="app">
      {/* ── Hero ─────────────────────────────────────────────────── */}
      <header className="hero">
        <div className="hero-badge">🧠 Powered by TRIBE v2 · Meta FAIR</div>
        <h1>Neural Ad Impact Scorer</h1>
        <p>
          Predict how a human brain responds to any advertisement —
          no fMRI machine required. Results in under 2 minutes.
        </p>
      </header>

      {/* ── Upload ───────────────────────────────────────────────── */}
      {!loading && !result && (
        <div
          id="upload-zone"
          className={`upload-zone${dragOver ? ' drag-over' : ''}`}
          onDrop={onDrop}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onClick={() => inputRef.current?.click()}
          role="button"
          aria-label="Upload video"
        >
          <div className="upload-icon">🎬</div>
          {file ? (
            <>
              <h3>{file.name}</h3>
              <p>{(file.size / 1e6).toFixed(1)} MB · ready to analyze</p>
            </>
          ) : (
            <>
              <h3>Drop your ad here or click to browse</h3>
              <p>MP4, MOV, AVI, WEBM · up to 60 seconds</p>
            </>
          )}
          <input
            ref={inputRef}
            type="file"
            accept=".mp4,.mov,.avi,.webm"
            style={{ display: 'none' }}
            onChange={(e) => handleFile(e.target.files[0])}
            id="video-input"
          />
        </div>
      )}

      {/* ── Error ────────────────────────────────────────────────── */}
      {error && <div className="error-box">⚠️ {error}</div>}

      {/* ── CTA ──────────────────────────────────────────────────── */}
      {!loading && !result && file && (
        <div className="actions">
          <button id="analyze-btn" className="btn btn-primary" onClick={runAnalysis}>
            Run Neural Analysis
          </button>
          <button className="btn btn-outline" onClick={reset}>Clear</button>
        </div>
      )}

      {/* ── Loading ───────────────────────────────────────────────── */}
      {loading && (
        <div className="progress-wrap">
          <div className="progress-label">
            🧠 Analyzing — <strong>{STEPS[stepIdx]}</strong>
          </div>
          <div className="progress-bar-bg">
            <div className="progress-bar-fill" style={{ width: `${Math.max(progress, 5)}%` }} />
          </div>
          <div className="progress-steps">
            {STEPS.map((s, i) => (
              <span
                key={s}
                className={`progress-step${i < stepIdx ? ' done' : i === stepIdx ? ' active' : ''}`}
              >
                {i < stepIdx ? '✓' : i === stepIdx ? '⟳' : '○'} {s}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* ── Results ──────────────────────────────────────────────── */}
      {result && (
        <div className="results">
          {/* NIS banner */}
          <div className="nis-banner">
            <div className="nis-left">
              <h2>Neural Impact Score</h2>
              <div className="nis-score">{result.neural_impact_score} <span style={{ fontSize:'1.5rem', color:'#8090b0' }}>/100</span></div>
              <div style={{ color: 'var(--muted)', fontSize: '0.875rem', marginTop: '0.4rem' }}>
                Ad: <strong style={{ color: 'var(--text)' }}>{result.ad_name}</strong>
              </div>
            </div>
            <div className="nis-grade">{result.grade}</div>
          </div>

          {/* Annoyance alert */}
          {result.annoyance_alert && (
            <div className="annoyance-alert">
              ⚠️ High Anterior Cingulate Score ({result.annoyance_score}/100) —
              the ad may cause <strong>viewer annoyance or cognitive conflict</strong>.
              Consider shortening or softening the message.
            </div>
          )}

          {/* Radar + ROI bars */}
          <div className="grid-2">
            <div className="card">
              <h3>Brain Activation Radar</h3>
              <NeuralRadar roiScores={result.roi_scores} />
            </div>

            <div className="card">
              <h3>Region Breakdown</h3>
              <div className="roi-list">
                {Object.entries(result.roi_scores).map(([key, val]) => (
                  <div key={key} className="roi-row">
                    <span className="roi-label">{ROI_LABELS[key] || key}</span>
                    <div className="roi-bar-bg">
                      <div className="roi-bar-fill" style={{ width: `${val}%` }} />
                    </div>
                    <span className="roi-val">{val}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Transcript */}
          {result.transcript && (
            <div className="card">
              <h3>Ad Transcript (Whisper)</h3>
              <p className="transcript-text">{result.transcript}</p>
            </div>
          )}

          {/* Actions */}
          <div className="actions">
            {result.pdf_url && (
              <a
                id="download-pdf-btn"
                className="btn btn-primary"
                href={`http://localhost:8000${result.pdf_url}`}
                target="_blank"
                rel="noreferrer"
              >
                📄 Download PDF Report
              </a>
            )}
            <button id="new-analysis-btn" className="btn btn-outline" onClick={reset}>
              Analyze Another Ad
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
