# Sinhala Meeting Analyzer

> Transcribe, diarize, and analyze Microsoft Teams `.mp4` recordings conducted in **Sinhala** (and mixed Sinhala–English) using a multi-model AI pipeline: **Google Cloud Speech-to-Text Chirp 2** for transcription, **pyannote.audio 3.1** for speaker diarization, **OpenAI GPT-4o-mini** for normalization and analysis, and **Google Gemini 2.5 Flash (Vertex AI)** or **OpenAI GPT-4o Vision** for emotion detection.

---

## What This Tool Does

Given a Teams `.mp4` recording, the pipeline:

1. **Extracts audio** from the MP4 using ffmpeg
2. **Uploads audio and video** to Google Cloud Storage
3. **Transcribes** the meeting in Sinhala + English using Google Chirp 2 BatchRecognize
4. **Filters ASR hallucinations** — removes repeated-word loops produced by Chirp 2
5. **Diarizes speakers** using pyannote.audio 3.1 with cross-chunk label consistency
6. **Re-splits long monologue segments** using word-level evidence to recover missed turns
7. **Detects emotions** from video / audio / transcript (OpenAI Vision or Gemini)
8. **Normalizes** the transcript — converts English loanwords in Sinhala script back to English
9. **Analyzes** the transcript with OpenAI GPT-4o-mini and produces a bilingual report

**Output files:**
- `outputs/<meeting>_transcript.txt` — diarized Sinhala transcript with timestamps
- `outputs/<meeting>_analysis.md` — full bilingual meeting analysis report (English + Sinhala)
- `outputs/<meeting>_analysis.json` — structured JSON data
- `outputs/<meeting>_emotions.json` — emotion analysis data (if `--emotions` used)
- `outputs/<meeting>_diarization_quality.json` — pseudo-DER accuracy report (if `--quality-report` used)

---

## Project Structure

```
sinhala-meeting-analyzer-gc/
├── .env                              # Environment variables (never commit)
├── .env.example                      # Template — copy to .env and fill in
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
├── input/                            # Drop your .mp4 files here
├── outputs/                          # Generated transcripts and reports
├── temp/                             # Temporary audio files (auto-cleaned)
└── src/
    ├── main.py                       # CLI entry point — orchestrates all steps
    ├── audio_extractor.py            # Extract .flac audio from .mp4 using ffmpeg
    ├── gcs_uploader.py               # Upload to GCS — resumable chunked upload with WSL SSL fix
    ├── transcriber.py                # Chirp 2 BatchRecognize (si-LK + en-US)
    ├── transcript_formatter.py       # Build segments, format timestamps, merge splits
    ├── speaker_diarizer_pyannote.py  # pyannote.audio 3.1 — overlapping chunks + cross-chunk alignment
    ├── diarization_accuracy.py       # DER calculator and self-diagnostic accuracy tool
    ├── analyzer_openai.py            # OpenAI: normalize + analyze transcript
    ├── emotion_analyzer_gemini.py    # Gemini 2.5 Flash emotion analysis (Vertex AI)
    ├── emotion_analyzer_openai_vision.py  # GPT-4o Vision emotion analysis (alternative)
    ├── split_video.py                # Splits long videos into 15-min segments
    ├── server.py                     # FastAPI server for frontend integration
    ├── diarizer_gemini.py            # Gemini-based diarization (earlier approach, kept for fallback)
    └── analyzer_groq.py              # Groq analyzer (optional alternative to OpenAI)
```

---

## Quick Start

### 1. Clone and set up environment

```bash
cd sinhala-meeting-analyzer-gc

python -m venv venv
source venv/bin/activate        # Linux / WSL
# venv\Scripts\activate         # Windows CMD

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in all required keys
```

### 3. Authenticate with Google Cloud

```bash
# Recommended for production:
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"

# For local development:
gcloud auth application-default login
```

### 4. Drop your MP4 into the input folder

```
input/
└── your-meeting-recording.mp4
```

### 5. Run the analyzer

```bash
# Basic — transcription + diarization + analysis
python src/main.py --input "your-meeting-recording"

# With emotion detection
python src/main.py --input "your-meeting-recording" --emotions

# With speaker diarization accuracy report
python src/main.py --input "your-meeting-recording" --quality-report

# Transcript only, skip AI analysis
python src/main.py --input "your-meeting-recording" --transcript-only

# Skip GCS upload if audio already uploaded
python src/main.py --gcs-uri "gs://your-bucket/file.flac"

# Keep temporary files for debugging
python src/main.py --input "your-meeting-recording" --skip-cleanup
```

---

## CLI Options Reference

| Flag | Description |
|------|-------------|
| `--input NAME` | Name of the `.mp4` file in `input/` (no extension needed) |
| `--output DIR` | Output directory (default: `outputs/`) |
| `--speakers N` | Fix speaker count for diarization (default: auto-detect) |
| `--emotions` | Enable emotion detection |
| `--transcript-only` | Skip AI analysis, produce transcript only |
| `--quality-report` | Compute and save diarization accuracy report |
| `--gcs-uri URI` | Provide existing GCS URI to skip upload |
| `--skip-cleanup` | Keep temporary GCS files after run |
| `--language CODE` | Override primary transcription language (default: `si-LK`) |

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_CLOUD_PROJECT` | ✅ | GCP project ID |
| `GCS_BUCKET_NAME` | ✅ | GCS bucket for audio/video storage |
| `GOOGLE_APPLICATION_CREDENTIALS` | ✅ | Path to service account JSON |
| `OPENAI_API_KEY` | ✅ | OpenAI key for normalization and analysis |
| `GCP_REGION` | ✅ | Chirp transcription region (`asia-southeast1`) |
| `VERTEX_GEMINI_REGION` | Gemini only | Vertex AI region (`us-central1`) |
| `GEMINI_VERTEX_MODEL` | Optional | Gemini model (default: `gemini-2.5-flash`) |
| `PRIMARY_LANGUAGE` | Optional | Primary language (default: `si-LK`) |
| `SECONDARY_LANGUAGE` | Optional | Secondary language (default: `en-US`) |
| `HUGGINGFACE_TOKEN` | Diarize only | Required for pyannote speaker diarization |

---

## Speaker Diarization — How It Works

Chirp 2 does not support native speaker diarization, so a separate pyannote.audio 3.1 model is run locally.

### GPU Policy
The diarizer automatically selects the best available device:

| Hardware | CUDA Capability | Result |
|----------|----------------|--------|
| Azure T4 | sm_75 | ✅ GPU used |
| Azure V100 | sm_70 | ✅ GPU used |
| Azure A10/A100 | sm_86/sm_80 | ✅ GPU used |
| Local MX350 | sm_61 | ⚠️ CPU fallback |
| Azure M60 | sm_52 | ⚠️ CPU fallback |

PyTorch ≥ 2.0 requires sm_70+. Any GPU below that is silently bypassed — no crash.

### Cross-Chunk Label Consistency
Long files are split into 10-minute overlapping chunks (1-minute overlap). Each chunk is diarized independently. A greedy bipartite matching algorithm aligns speaker labels across chunk boundaries using the shared overlap window, so `SPEAKER_00` stays the same person throughout the full recording.

### Long Monologue Recovery
Any segment longer than 90 seconds is flagged and re-examined using Chirp 2's word-level speaker tags. If a different speaker has 5+ consecutive words inside that window, the segment is split to recover missed short turns (e.g. brief interjections that pyannote merged into the adjacent speaker's block).

---

## Emotion Detection — Choose Your Model

### Option A — OpenAI GPT-4o Vision

```python
# In src/main.py:
from emotion_analyzer_openai_vision import (
    extract_emotions_from_video, summarize_emotions,
    format_emotions_for_llm, save_emotion_data,
)
```

- Extracts one video frame every 30 seconds via ffmpeg
- Sends frames in batches to GPT-4o Vision
- Returns a 2–3 sentence narrative per interval covering facial expression, posture, gestures
- **Requires:** `OPENAI_API_KEY` only — no extra GCP setup

**Best for:** Meetings where cameras are on and faces are visible.

---

### Option B — Gemini 2.5 Flash (Vertex AI) — default

```python
# In src/main.py:
from emotion_analyzer_gemini import (
    extract_emotions_from_video, summarize_emotions,
    format_emotions_for_llm, save_emotion_data,
)
```

Automatic three-mode fallback chain:

| Mode | Trigger | What Gemini Analyzes |
|------|---------|---------------------|
| **1 — Video** | Camera on, faces visible | Facial expressions, body language, eye contact, gestures |
| **2 — Audio + Transcript** | Camera off | Vocal tone, pace, hesitations, volume cross-referenced with transcript |
| **3 — Transcript only** | No media | Language patterns, urgency markers, emotional cues in text |

**Requires:** Vertex AI API enabled, `gcloud auth application-default login` run once.

**Best for:** Camera-off meetings, or richest possible combined video + audio + text analysis.

---

## Diarization Accuracy Measurement

### Mode A — Self-Diagnostic (no reference needed)

```bash
python src/diarization_accuracy.py \
    --mode selfcheck \
    --hypothesis outputs/meeting_transcript.txt
```

Analyses the output for structural issues: speaker imbalance, suspiciously long segments, over-splitting, transition rate. Returns a 0–100 confidence score with a grade.

### Mode B — True DER (requires manual annotation)

```bash
python src/diarization_accuracy.py \
    --mode der \
    --hypothesis outputs/meeting_transcript.txt \
    --reference  annotations/meeting_ref.txt
```

Reference file format (one line per segment):
```
HH:MM:SS  HH:MM:SS  Speaker Name
00:00:00  00:00:45  Speaker 1
00:00:45  00:01:10  Speaker 2
```

**DER benchmark:**

| DER | Meaning |
|-----|---------|
| ≤ 15% | State-of-the-art (clean studio audio) |
| 15–25% | Good for real meeting recordings |
| 25–35% | Acceptable — tune `MIN_DURATION_OFF` |
| > 35% | Re-run with `--speakers N` (fixed count) |

---

## Pipeline Architecture

```
input/*.mp4
     │
     ▼
┌─────────────────────────┐
│  STEP 1                 │  ffmpeg → 16kHz mono .flac
│  Audio Extraction       │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  STEP 2                 │  Resumable chunked upload
│  GCS Upload             │  WSL SSL fix applied
│  (FLAC + MP4)           │  5 MB chunks, 5× retry with backoff
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  STEP 3                 │  Chirp 2 BatchRecognize
│  Transcription          │  si-LK primary + en-US secondary
│                         │  Word-level timestamps + auto-punctuation
└──────────┬──────────────┘
           │
           ▼  [filter_repeated_words — remove ASR hallucination loops]
           │
           ▼
┌─────────────────────────┐
│  STEP 3.5               │  pyannote.audio 3.1
│  Speaker Diarization    │  GPU (sm_70+) or CPU auto-selected
│                         │  10-min overlapping chunks
│                         │  Cross-chunk label alignment
│                         │  Long-segment re-split with word evidence
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────┐
│  STEP 4 (optional — --emotions flag)                │
│  Emotion Detection                                  │
│                                                     │
│  Option A: GPT-4o Vision                            │
│    → Frame every 30s → narrative per interval       │
│                                                     │
│  Option B: Gemini 2.5 Flash (Vertex AI)             │
│    → Mode 1: Full video  |  Mode 2: Audio+text      │
│    → Mode 3: Text only (camera-off fallback)        │
└──────────┬──────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────┐
│  STEP 5                 │  OpenAI GPT-4o-mini
│  Normalize + Analyze    │  1. Normalize Sinhala-script English → English
│                         │  2. Analyze transcript → bilingual report
└──────────┬──────────────┘
           │
           ▼
outputs/
  ├── *_transcript.txt
  ├── *_analysis.md          ← English + Sinhala bilingual report
  ├── *_analysis.json
  ├── *_emotions.json        ← if --emotions used
  └── *_diarization_quality.json  ← if --quality-report used
```

---

## GCP Setup (One-Time)

```bash
# Enable required APIs
gcloud services enable speech.googleapis.com
gcloud services enable storage.googleapis.com
gcloud services enable aiplatform.googleapis.com

# Create service account
gcloud iam service-accounts create meeting-analyzer-sa \
  --display-name="Meeting Analyzer Service Account"

# Grant roles
for ROLE in roles/speech.client roles/storage.admin roles/aiplatform.user; do
  gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
    --member="serviceAccount:meeting-analyzer-sa@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
    --role="$ROLE"
done

# Download key
gcloud iam service-accounts keys create service-account.json \
  --iam-account=meeting-analyzer-sa@YOUR_PROJECT_ID.iam.gserviceaccount.com

# Create GCS bucket
gsutil mb -l asia-southeast1 gs://your-bucket-name/

# Authenticate for Gemini Vertex AI
gcloud auth application-default login
```

---

## Known Issues and Fixes

| Issue | Cause | Fix Applied |
|-------|-------|-------------|
| Speaker labels swap mid-video | Each chunk re-clusters independently | Overlapping chunks + bipartite label alignment |
| Transcript stops with word repeating | Chirp 2 ASR hallucination loop | `filter_repeated_words()` collapses runs > 3 |
| Long single-speaker block, short turns missed | pyannote merges segments < 500ms gap | `MIN_DURATION_OFF=0.1s` + `split_long_segments_with_words()` |
| SSL EOF error on GCS upload (WSL) | WSL TLS stack drops connection mid-handshake | Resumable chunked upload + `OP_IGNORE_UNEXPECTED_EOF` patch |
| GPU crash on MX350 (sm_61) | PyTorch ≥ 2.0 requires sm_70+ | Runtime capability check, auto CPU fallback |

---

## Requirements

- Python 3.10+
- ffmpeg installed and in PATH (`ffmpeg -version` to verify)
- Google Cloud SDK (`gcloud`) installed
- GCP project with billing enabled

---

## Cost Estimate

| Service | Unit Cost | Typical 1-Hour Meeting |
|---------|-----------|----------------------|
| Chirp 2 BatchRecognize | ~$0.016/min | ~$0.96 |
| Cloud Storage | Negligible | < $0.01 |
| OpenAI GPT-4o-mini (analysis) | ~$0.002/meeting | $0.002 |
| OpenAI GPT-4o Vision (emotions) | ~$0.05–0.15/meeting | ~$0.10 |
| Gemini 2.5 Flash Vertex AI (emotions) | ~$0.10/meeting | ~$0.10 |
| **Total** | | **~$1.00–1.20 USD** |

---

## Notes

- Chirp 2 does **not** support built-in speaker diarization — pyannote runs as a separate local step.
- Gemini Vertex AI region (`us-central1`) and Chirp transcription region (`asia-southeast1`) are intentionally different — Gemini 2.5 Flash is not yet available in Asia regions.
- Run `gcloud auth application-default login` once before using Gemini Vertex AI.
- The `--speakers N` flag forces a fixed speaker count. Use it if auto-detect produces too many speakers on noisy audio.