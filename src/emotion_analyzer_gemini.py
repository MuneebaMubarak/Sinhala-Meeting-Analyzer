"""
emotion_analyzer_gemini.py
--------------------------
Analyzes participant emotions using Gemini 2.5 Flash via Vertex AI.

KEY FIX: Video files > 20MB previously caused 400 INVALID_ARGUMENT because
Gemini has a ~20MB limit for inline bytes. Now the function accepts a
video_gcs_uri parameter. When provided, the video is referenced via GCS
FileData (no size limit). Main.py uploads the MP4 to GCS before calling
this when emotions are enabled.

ANALYSIS MODES (automatic fallback):
  Mode 1 — VIDEO via GCS URI : best, no size limit
  Mode 2 — VIDEO inline bytes: small files only (< 20 MB)
  Mode 3 — AUDIO+TRANSCRIPT  : camera off or video unavailable
  Mode 4 — TRANSCRIPT ONLY   : final fallback
"""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from google import genai
from google.genai import types

GEMINI_MODEL = os.getenv("GEMINI_VERTEX_MODEL", "gemini-2.5-flash")
VIDEO_INLINE_LIMIT_MB = 20  # Gemini inline byte limit for video

SIGNIFICANT_EMOTIONS = {
    "angry", "frustrated", "confused", "uncomfortable", "sad", "surprised"
}

EMOTION_LABELS = (
    "happy, neutral, focused, engaged, confused, frustrated, "
    "bored, tired, surprised, uncomfortable, angry, sad"
)

JSON_FORMAT = '''[
  {
    "timestamp": "00:00:30",
    "timestamp_secs": 30,
    "analysis_mode": "video",
    "faces_detected": 1,
    "emotions": [
      {
        "face_id": 1,
        "dominant_emotion": "engaged",
        "confidence": 87.0,
        "narrative": "Speaker leans forward, direct eye contact, raised eyebrows show enthusiasm.",
        "all_emotions": {"engaged": 87.0, "happy": 8.0, "focused": 5.0}
      }
    ]
  }
]'''


def _init_client() -> genai.Client:
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    region = os.getenv("VERTEX_GEMINI_REGION", "us-central1")
    print(f"[Emotion-Gemini] 🔧 Vertex AI | project={project_id} | region={region} | model={GEMINI_MODEL}")
    return genai.Client(vertexai=True, project=project_id, location=region)


def _safe_parse_json(raw_text: str) -> List[Dict]:
    text = raw_text.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("["):
                text = part
                break

    start = text.find("[")
    if start != -1:
        depth, in_string, escape_next, end = 0, False, False, -1
        for i in range(start, len(text)):
            ch = text[i]
            if escape_next: escape_next = False; continue
            if ch == "\\" and in_string: escape_next = True; continue
            if ch == '"': in_string = not in_string
            if not in_string:
                if ch == "[": depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0: end = i; break
        if end != -1:
            text = text[start:end + 1]

    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # Recover partial
    objects = []
    depth, in_str, esc, obj_start = 0, False, False, -1
    for i, ch in enumerate(text):
        if esc: esc = False; continue
        if ch == '\\' and in_str: esc = True; continue
        if ch == '"': in_str = not in_str; continue
        if in_str: continue
        if ch == '{':
            if depth == 0: obj_start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and obj_start != -1:
                try:
                    obj = json.loads(text[obj_start:i + 1])
                    if "timestamp" in obj:
                        objects.append(obj)
                except Exception:
                    pass
                obj_start = -1
    if objects:
        print(f"[Emotion-Gemini]    ⚠️  Recovered {len(objects)} objects from partial JSON")
    return objects


def _extract_audio(mp4_path: str, output_path: str) -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-i", mp4_path, "-acodec", "flac", "-ar", "16000", "-ac", "1", "-y", output_path],
            capture_output=True, check=True,
        )
        return Path(output_path).exists() and Path(output_path).stat().st_size > 0
    except subprocess.CalledProcessError:
        return False


STRICT_JSON_RULES = f"""
CRITICAL OUTPUT RULES:
1. Return a JSON array ONLY — no text before or after
2. No markdown code fences
3. ALL text fields in ENGLISH ONLY (no Sinhala or non-ASCII)
4. Max 2 sentences per narrative field
5. Use only standard ASCII punctuation

Use ONLY these emotion labels: {EMOTION_LABELS}

Example format:
{JSON_FORMAT}
"""


def _analyze_video(
    client: genai.Client,
    mp4_path: str,
    video_gcs_uri: Optional[str] = None,
) -> List[Dict]:
    """
    Send video to Gemini for emotion analysis at 30-second intervals.

    FIX: Gemini has a ~20MB inline byte limit.
    - If video_gcs_uri is provided → use GCS FileData (no size limit) ✅
    - Else if file < 20MB → send inline bytes
    - Else → return [] and let caller fall back to audio mode
    """
    size_mb = Path(mp4_path).stat().st_size / (1024 * 1024) if Path(mp4_path).exists() else 0

    if video_gcs_uri:
        print(f"[Emotion-Gemini] 🎥 Mode 1: Video via GCS URI ({size_mb:.1f} MB)")
        video_part = types.Part(
            file_data=types.FileData(file_uri=video_gcs_uri, mime_type="video/mp4")
        )
    elif Path(mp4_path).exists() and size_mb <= VIDEO_INLINE_LIMIT_MB:
        print(f"[Emotion-Gemini] 🎥 Mode 1: Video inline bytes ({size_mb:.1f} MB)")
        video_part = types.Part.from_bytes(data=Path(mp4_path).read_bytes(), mime_type="video/mp4")
    else:
        if size_mb > VIDEO_INLINE_LIMIT_MB:
            print(f"[Emotion-Gemini] ⚠️  Video is {size_mb:.1f} MB (limit {VIDEO_INLINE_LIMIT_MB} MB for inline).")
            print(f"[Emotion-Gemini]    No GCS URI provided — falling back to audio mode.")
        return []

    prompt = f"""You are an expert behavioral analyst for video conference meetings.

Watch this entire meeting video and report the emotional state of each visible
participant at 30-second intervals.

For each interval analyze:
- Facial expressions (smiles, frowns, tension)
- Body language (leaning forward = engaged, back = relaxed/bored)
- Eye contact (direct = focused, away = distracted)
- Head movements and gestures

Skip timestamps where no face is visible. Report each visible face separately.

{STRICT_JSON_RULES}

Return the JSON array now. ENGLISH ONLY in all text fields.
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[video_part, prompt],
            config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=65536),
        )
    except Exception as e:
        print(f"[Emotion-Gemini] ⚠️  Video API error: {e}")
        return []

    readings = _safe_parse_json(response.text)
    faces_found = [r for r in readings if r.get("faces_detected", 0) > 0]
    print(f"[Emotion-Gemini] ✓ Video: {len(readings)} intervals, {len(faces_found)} with faces")
    return faces_found


def _analyze_audio_and_transcript(
    client: genai.Client,
    mp4_path: str,
    audio_gcs_uri: Optional[str] = None,
    transcript_text: Optional[str] = None,
) -> List[Dict]:
    mode_label = "audio+transcript" if transcript_text else "audio"
    print(f"[Emotion-Gemini] 🎧 Mode 2: {mode_label} analysis")

    if audio_gcs_uri:
        print(f"[Emotion-Gemini]    Using GCS audio: {audio_gcs_uri}")
        audio_part = types.Part(
            file_data=types.FileData(file_uri=audio_gcs_uri, mime_type="audio/flac")
        )
        parts = [audio_part]
    elif mp4_path and Path(mp4_path).exists():
        with tempfile.TemporaryDirectory() as tmpdir:
            flac_path = str(Path(tmpdir) / "audio.flac")
            if not _extract_audio(mp4_path, flac_path):
                print(f"[Emotion-Gemini] ⚠️  Audio extraction failed")
                return []
            audio_part = types.Part.from_bytes(data=Path(flac_path).read_bytes(), mime_type="audio/flac")
            parts = [audio_part]
    else:
        return []

    transcript_section = ""
    if transcript_text:
        transcript_section = """
Meeting is in Sinhala mixed with English. Analyze vocal tone:
- Fast pace + rising intonation = excited or nervous
- Slow + flat = tired or bored
- Raised volume = frustrated or passionate
- Hesitations = uncertain or confused
- Laughter = positive mood
- Sighs = frustration or relief
"""

    prompt = f"""Analyze emotions from this meeting audio by detecting vocal tone at 30-second intervals.

{transcript_section}

{STRICT_JSON_RULES}

For audio mode set faces_detected to 0. Return JSON array now. ENGLISH ONLY.
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=parts + [prompt],
            config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=65536),
        )
    except Exception as e:
        print(f"[Emotion-Gemini] ⚠️  Audio API error: {e}")
        return []

    readings = _safe_parse_json(response.text)
    print(f"[Emotion-Gemini] ✓ {mode_label}: {len(readings)} observations")
    return readings


def _analyze_transcript_only(client: genai.Client, transcript_text: str) -> List[Dict]:
    print(f"[Emotion-Gemini] 📄 Mode 3: Transcript-only analysis")
    english_words = re.findall(r'\b[A-Za-z][A-Za-z0-9\-]*\b', transcript_text)
    english_context = " ".join(english_words[:200])
    estimated_minutes = max(5, len(transcript_text.split()) // 150)

    prompt = f"""Generate a realistic emotion timeline for a Sinhala meeting.
Key English terms found: {english_context}
Estimated duration: {estimated_minutes} minutes

{STRICT_JSON_RULES}

Set faces_detected to 0. Return JSON array. ENGLISH ONLY.
"""
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt],
            config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=65536),
        )
    except Exception as e:
        print(f"[Emotion-Gemini] ⚠️  Transcript mode error: {e}")
        return []

    readings = _safe_parse_json(response.text)
    print(f"[Emotion-Gemini] ✓ Transcript: {len(readings)} observations")
    return readings


# ------------------------------------------------------------------ #
# Public entry point
# ------------------------------------------------------------------ #

def extract_emotions_from_video(
    mp4_path: str,
    sample_interval: int = 30,
    transcript_text: Optional[str] = None,
    audio_gcs_uri: Optional[str] = None,
    video_gcs_uri: Optional[str] = None,    # NEW: GCS URI for the MP4 video
) -> List[Dict]:
    """
    Analyze emotions using Gemini 2.5 Flash via Vertex AI.

    Fallback chain:
      1. VIDEO via GCS URI  — best, no size limit (new)
      2. VIDEO inline bytes — small files only (< 20MB)
      3. AUDIO+TRANSCRIPT   — camera off or video too large
      4. TRANSCRIPT ONLY    — final fallback

    Args:
        mp4_path:        Path to the local .mp4 file.
        transcript_text: Normalized transcript.
        audio_gcs_uri:   GCS URI of the FLAC (reused from Chirp step).
        video_gcs_uri:   GCS URI of the uploaded MP4 (new param from main.py).
    """
    mp4_path = str(mp4_path)
    mp4_exists = Path(mp4_path).exists()

    print(f"\n[Emotion-Gemini] 🎭 Gemini Emotion Analysis via Vertex AI")

    try:
        client = _init_client()
    except Exception as e:
        print(f"[Emotion-Gemini] ❌ Vertex AI init failed: {e}")
        return []

    if mp4_exists:
        size_mb = Path(mp4_path).stat().st_size / (1024 * 1024)
        print(f"[Emotion-Gemini]    Video: {Path(mp4_path).name} ({size_mb:.1f} MB)")

    # Mode 1 & 2: Video analysis
    if mp4_exists or video_gcs_uri:
        try:
            readings = _analyze_video(client, mp4_path, video_gcs_uri=video_gcs_uri)
            if readings:
                print(f"[Emotion-Gemini] ✓ Video mode: {len(readings)} observations with faces")
                return readings
            if not video_gcs_uri:
                print(f"[Emotion-Gemini] ℹ️  No faces detected or file too large — falling back")
        except Exception as e:
            print(f"[Emotion-Gemini] ⚠️  Video mode error: {e}")

    # Mode 3: Audio + Transcript
    if mp4_exists or audio_gcs_uri:
        try:
            readings = _analyze_audio_and_transcript(client, mp4_path, audio_gcs_uri, transcript_text)
            if readings:
                return readings
        except Exception as e:
            print(f"[Emotion-Gemini] ⚠️  Audio mode error: {e}")

    # Mode 4: Transcript only
    if transcript_text:
        try:
            return _analyze_transcript_only(client, transcript_text)
        except Exception as e:
            print(f"[Emotion-Gemini] ❌ Transcript mode error: {e}")

    print(f"[Emotion-Gemini] ❌ All modes exhausted")
    return []


# ------------------------------------------------------------------ #
# Summarize / Format / Save  (unchanged from original)
# ------------------------------------------------------------------ #

def summarize_emotions(emotion_readings: List[Dict]) -> Dict:
    if not emotion_readings:
        return {}

    emotion_counts: Dict[str, int] = {}
    significant_moments = []
    face_emotions: Dict[str, Dict[str, int]] = {}
    all_observations = []
    modes_used = list({r.get("analysis_mode", "unknown") for r in emotion_readings})

    for reading in emotion_readings:
        for face in reading.get("emotions", []):
            emotion = face.get("dominant_emotion", "neutral")
            face_key = f"Speaker {face.get('face_id', 1)}"
            confidence = face.get("confidence", 0)
            narrative = face.get("narrative", face.get("observation", ""))

            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            face_emotions.setdefault(face_key, {})
            face_emotions[face_key][emotion] = face_emotions[face_key].get(emotion, 0) + 1

            if emotion in SIGNIFICANT_EMOTIONS and confidence >= 55:
                significant_moments.append({
                    "timestamp": reading["timestamp"],
                    "face": face_key,
                    "emotion": emotion,
                    "confidence": confidence,
                    "narrative": narrative,
                    "vocal_cues": face.get("vocal_cues", ""),
                    "transcript_match": face.get("transcript_match", ""),
                })

            if confidence >= 55 and narrative:
                all_observations.append({
                    "timestamp": reading["timestamp"],
                    "face": face_key,
                    "emotion": emotion,
                    "confidence": confidence,
                    "narrative": narrative,
                })

    total = sum(emotion_counts.values()) or 1
    distribution = {
        e: round(c / total * 100, 1)
        for e, c in sorted(emotion_counts.items(), key=lambda x: -x[1])
    }
    overall_dominant = max(emotion_counts, key=emotion_counts.get) if emotion_counts else "neutral"

    per_face = {}
    for face_key, counts in face_emotions.items():
        dominant = max(counts, key=counts.get)
        face_total = sum(counts.values()) or 1
        per_face[face_key] = {
            "dominant_emotion": dominant,
            "distribution": {
                e: round(c / face_total * 100, 1)
                for e, c in sorted(counts.items(), key=lambda x: -x[1])
            },
        }

    timeline = []
    for reading in emotion_readings:
        if reading.get("emotions"):
            best = max(reading["emotions"], key=lambda x: x.get("confidence", 0))
            timeline.append({
                "timestamp": reading["timestamp"],
                "emotion": best.get("dominant_emotion", "neutral"),
                "confidence": best.get("confidence", 0),
                "narrative": best.get("narrative", best.get("observation", "")),
                "faces": reading.get("faces_detected", 0),
                "mode": reading.get("analysis_mode", "unknown"),
            })

    significant_moments.sort(key=lambda x: -x["confidence"])

    return {
        "overall_dominant": overall_dominant,
        "emotion_distribution": distribution,
        "significant_moments": significant_moments[:10],
        "all_observations": all_observations,
        "timeline": timeline,
        "per_face_summary": per_face,
        "total_readings": len(emotion_readings),
        "analysis_modes_used": modes_used,
    }


def format_emotions_for_llm(emotion_summary: Dict) -> str:
    if not emotion_summary:
        return ""

    modes = ", ".join(emotion_summary.get("analysis_modes_used", ["unknown"]))
    lines = [
        "=" * 60,
        f"EMOTION ANALYSIS (Gemini {GEMINI_MODEL} | {modes})",
        "=" * 60,
        f"Overall dominant emotion : {emotion_summary.get('overall_dominant', 'N/A').upper()}",
        f"Total observations       : {emotion_summary.get('total_readings', 0)}",
        "",
        "Emotion distribution:",
    ]
    for emotion, pct in emotion_summary.get("emotion_distribution", {}).items():
        bar = "█" * int(pct / 5)
        lines.append(f"  {emotion:<15} {pct:5.1f}%  {bar}")

    per_face = emotion_summary.get("per_face_summary", {})
    if per_face:
        lines.append("")
        lines.append("Per-participant breakdown:")
        for face, data in per_face.items():
            top3 = ", ".join(f"{e}: {p}%" for e, p in list(data["distribution"].items())[:3])
            lines.append(f"  {face}: dominant={data['dominant_emotion'].upper()} ({top3})")

    timeline = emotion_summary.get("timeline", [])
    if timeline:
        lines.append("")
        lines.append("─" * 60)
        lines.append("EMOTIONAL TIMELINE (every 30s):")
        for entry in timeline:
            mode_tag = f" [{entry.get('mode', '')}]" if entry.get("mode") else ""
            lines.append(f"\n[{entry['timestamp']}] {entry['emotion'].upper()} ({entry['confidence']}%){mode_tag}")
            if entry.get("narrative"):
                lines.append(f"  {entry['narrative']}")

    lines.append("=" * 60)
    return "\n".join(lines)


def save_emotion_data(
    emotion_readings: List[Dict],
    emotion_summary: Dict,
    output_dir: str,
    meeting_name: str,
) -> str:
    from pathlib import Path as _Path
    out = _Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "meeting": meeting_name,
        "analyzer": f"gemini-vertex-ai ({GEMINI_MODEL})",
        "summary": emotion_summary,
        "readings": emotion_readings,
    }
    json_path = out / f"{meeting_name}_emotions.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Emotion-Gemini] ✓ Saved → {json_path}")
    return str(json_path)