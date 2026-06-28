"""
server.py — FastAPI server for Sinhala Meeting Analyzer

KEY FIX:
  Previous code used `uvicorn src.server:app --reload` (no --host flag),
  which defaults to 127.0.0.1 (loopback only).
  Azure Container Apps' load balancer connects from outside the container
  → connection refused.

  Fix: always bind to 0.0.0.0 so the container accepts external traffic.
  The __main__ block and entrypoint.sh both enforce this.
"""

from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os, uuid, subprocess, threading, json, time

app = FastAPI(title="Sinhala Meeting Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "input"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Serve the frontend — must come AFTER all @app routes are defined
# so /upload, /progress, /results are not masked by the static mount.
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
def root():
    """Serve the frontend SPA."""
    return FileResponse("frontend/index.html")

# In-memory job store
jobs: dict = {}


def run_pipeline(job_id: str, filename: str, emotions: bool, transcript_only: bool):
    """Run main.py as a subprocess and stream progress into the jobs dict."""
    try:
        jobs[job_id].update({"status": "running", "progress": 5, "step": "Starting pipeline..."})

        name = filename.rsplit(".", 1)[0]
        cmd = ["python", "src/main.py", "--input", name]
        if emotions:
            cmd.append("--emotions")
        if transcript_only:
            cmd.append("--transcript-only")

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Map log lines → progress steps
        PROGRESS_MAP = [
            ("STEP 1",                      10,  "Extracting audio from video..."),
            ("STEP 2",                      18,  "Uploading to Google Cloud Storage..."),
            ("STEP 3/5",                    28,  "Transcribing speech (Chirp 2) — may take a while for long videos..."),
            ("Transcription complete",      50,  "Transcription complete ✓"),
            ("STEP 3.5",                    53,  "Identifying speakers..."),
            ("Video diarization",           55,  "Watching video to identify speakers..."),
            ("Audio diarization",           55,  "Listening to audio to identify speakers..."),
            ("Pass 2",                      60,  "Characterizing speaker voices..."),
            ("[Split]",                     62,  "Re-splitting long speaker segments..."),
            ("STEP 4/5",                    65,  "Normalizing transcript with OpenAI..."),
            ("Normalization complete",      70,  "Transcript normalized ✓"),
            ("uploading to gcs for analysis", 72, "Uploading video for emotion analysis..."),
            ("STEP 4.5",                    75,  "Analyzing emotions with Gemini..."),
            ("Video analysis",              83,  "Emotion analysis complete ✓"),
            ("audio+transcript analysis",   83,  "Emotion analysis complete ✓"),
            ("STEP 5",                      87,  "Generating meeting analysis report..."),
            ("Analysis complete",           95,  "Analysis complete ✓"),
            ("Cleanup",                     98,  "Cleaning up temporary files..."),
        ]

        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            print(line, flush=True)

            j = jobs[job_id]
            for keyword, pct, step_msg in PROGRESS_MAP:
                if keyword.lower() in line.lower():
                    # Only advance progress, never go backwards
                    if pct > j.get("progress", 0):
                        j.update({"progress": pct, "step": step_msg})
                    break

            if "❌" in line:
                j["step"] = line[:140]

        process.wait()

        if process.returncode != 0:
            jobs[job_id].update({
                "status": "error",
                "error":  f"Pipeline exited with code {process.returncode}. "
                          f"Check server logs for details.",
            })
        else:
            jobs[job_id].update({"progress": 100, "status": "completed", "step": "Done ✅"})

    except Exception as e:
        jobs[job_id].update({"status": "error", "error": str(e)})


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    emotions: bool = Query(True),
    transcript_only: bool = Query(False),
):
    """Accept an MP4 upload, save it, start the pipeline, return job_id."""
    job_id = str(uuid.uuid4())
    size_label = f"{(file.size or 0) / 1024 / 1024:.1f} MB"

    # Register job immediately so SSE has something to read right away
    jobs[job_id] = {
        "status":   "uploading",
        "progress": 2,
        "step":     f"Saving {file.filename} ({size_label})...",
        "filename": file.filename,
    }

    # Read entire file content then write — most reliable on WSL and Azure
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    content   = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    actual_mb = len(content) / 1024 / 1024
    jobs[job_id].update({
        "progress": 4,
        "step":     f"File saved ({actual_mb:.1f} MB) — starting pipeline...",
    })

    # Launch pipeline in a daemon thread
    t = threading.Thread(
        target=run_pipeline,
        args=(job_id, file.filename, emotions, transcript_only),
        daemon=True,
    )
    t.start()

    return {"job_id": job_id}


@app.get("/progress/{job_id}")
def progress(job_id: str):
    """
    Server-Sent Events stream for job progress.
    Polls the in-memory jobs dict every 3 seconds.
    The frontend reconnects automatically if this stream drops.
    """
    def event_stream():
        while True:
            job = jobs.get(job_id)
            if not job:
                yield f"data: {json.dumps({'status':'error','error':'Job not found'})}\n\n"
                break

            yield f"data: {json.dumps(job)}\n\n"

            if job["status"] in ("completed", "error"):
                break

            time.sleep(3)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",     # tells nginx/Azure not to buffer SSE
            "Connection":       "keep-alive",
        },
    )


@app.get("/results/{filename}")
def get_results(filename: str):
    """Return transcript, analysis, and emotion data for a completed job."""
    base = f"outputs/{filename}"

    def read_file(path: str):
        try:
            with open(path, encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            return None
        except Exception as e:
            return f"Error reading file: {e}"

    return {
        "transcript": read_file(base + "_transcript.txt"),
        "analysis":   read_file(base + "_analysis.md"),
        "emotions":   read_file(base + "_emotions.json"),
    }


# ── Entrypoint when run directly ───────────────────────────────────
# Always bind to 0.0.0.0 — required for Docker / Azure Container Apps.
# 127.0.0.1 (the default) only accepts loopback connections and is
# unreachable from Azure's load balancer.
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "server:app",
        host="0.0.0.0",   # ← THE FIX: accept connections from anywhere
        port=port,
        reload=False,      # reload=True is unsafe in production containers
        workers=1,         # single worker — pipeline uses threads internally
    )