# 🔑 Google Cloud Platform Setup Guide

Follow these steps exactly to get your API keys and configure the project.

---

## STEP 1 — Create a Google Cloud Project

1. Go to https://console.cloud.google.com/
2. Click **"Select a project"** → **"New Project"**
3. Name it (e.g. `sinhala-meeting-analyzer-gc`) → Click **Create**
4. Note your **Project ID** (shown in the console, e.g. `sinhala-meeting-analyzer-123456`)

---

## STEP 2 — Enable Required APIs

In the Cloud Console, go to **APIs & Services → Library** and enable:

| API | Purpose |
|-----|---------|
| **Cloud Speech-to-Text API** | Sinhala transcription (Chirp 2) |
| **Cloud Storage API** | Store audio files for BatchRecognize |
| **Vertex AI API** (optional) | If using Gemini via Vertex |

Or use the CLI:
```bash
gcloud services enable speech.googleapis.com
gcloud services enable storage.googleapis.com
```

---

## STEP 3 — Create a Service Account & Download Key

1. Go to **IAM & Admin → Service Accounts**
2. Click **"Create Service Account"**
   - Name: `meeting-analyzer-audio-asia`
   - Click **Create and Continue**
3. Grant these roles:
   - `Cloud Speech Client` (roles/speech.client)
   - `Storage Object Admin` (roles/storage.objectAdmin)
   - `Storage Buckets Admin` (roles/storage.admin) — for creating bucket
4. Click **Done**
5. Click on the service account → **Keys tab** → **Add Key → JSON**
6. Download the `.json` key file — **keep this secret, never commit it to git!**
7. Set the environment variable:
   ```bash
   export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your-key.json"
   ```
   Or add to your `.env`:
   ```
   GOOGLE_APPLICATION_CREDENTIALS=/path/to/your-key.json
   ```

---

## STEP 4 — Create a Google Cloud Storage Bucket

The Chirp 3 BatchRecognize API requires audio to be stored in GCS (not sent inline for long files).

1. Go to **Cloud Storage → Buckets → Create**
2. Name: `sinhala-meeting-audio-<yourname>` (must be globally unique)
3. Region: `asia-southeast1` (Chirp 2 is available here)
4. Leave other settings as default → **Create**

Or via CLI:
```bash
gsutil mb -l us-central1 gs://your-bucket-name/
```

Note your bucket name — add it to your `.env` file.

---

## STEP 5 — Get a Gemini API Key (for Analysis)

1. Go to https://aistudio.google.com/app/apikey
2. Click **"Create API Key"**
3. Copy the key and add it to your `.env` file

---

## STEP 6 — Install ffmpeg (for Audio Extraction)

ffmpeg is required to extract audio from .mp4 files.

**Windows:**
```bash
winget install ffmpeg
# OR download from https://ffmpeg.org/download.html and add to PATH
```

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt-get install ffmpeg
```

Verify: `ffmpeg -version`

---

## STEP 7 — Fill in Your `.env` File

```env
GOOGLE_CLOUD_PROJECT=your-project-id-here
GCS_BUCKET_NAME=your-bucket-name-here
GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/your-service-account.json
GEMINI_API_KEY=your-gemini-api-key-here
GCP_REGION=us-central1
```

---

## 💰 Pricing Note (as of 2025)

- **Speech-to-Text Chirp 3**: ~$0.016/minute for BatchRecognize
- **Cloud Storage**: Negligible for audio files
- **Gemini 2.5 Flash**: Very affordable for text analysis
- **Free Tier**: 60 minutes/month free for Speech-to-Text

A 1-hour Teams meeting costs approximately **$0.96 USD** to transcribe.

---

## ✅ Checklist Before Running

- [ ] Google Cloud Project created
- [ ] Speech-to-Text API enabled
- [ ] Cloud Storage API enabled
- [ ] Service Account created with correct roles
- [ ] Service Account JSON key downloaded
- [ ] GCS bucket created in `us-central1`
- [ ] Gemini API key obtained
- [ ] `.env` file filled in
- [ ] `ffmpeg` installed and in PATH
- [ ] `GOOGLE_APPLICATION_CREDENTIALS` environment variable set
