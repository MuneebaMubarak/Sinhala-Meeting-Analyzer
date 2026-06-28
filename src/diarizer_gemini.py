"""
diarizer_gemini.py
------------------
Speaker diarization using Gemini 2.5 Flash via Vertex AI.

Strategy (no pyannote — files are always > 40 min):
  Pass 1A — VIDEO  : Gemini watches every frame, tracks faces and lip
                     movement to determine who speaks when. Most accurate.
  Pass 1B — AUDIO  : Fallback when no video. Gemini listens to voice
                     pitch, timbre, and rhythm to separate speakers.
  Pass 2  — VOICE CHARACTERIZATION : Second Gemini call to label each
                     speaker with gender/pitch so labels are consistent
                     across sessions (Speaker 1 Female, Speaker 2 Male).

Word assignment:
  Uses midpoint of each word + boundary tolerance to prevent words near
  speaker transitions from being cut or misassigned.
"""

import json
import os
import re
from typing import List, Dict, Optional

from google import genai
from google.genai import types

GEMINI_MODEL = os.getenv("GEMINI_VERTEX_MODEL", "gemini-2.5-flash")

# Word assignment tolerance: words within this many seconds of a segment
# boundary go to the nearest segment rather than being cut
BOUNDARY_TOLERANCE = 0.5


# ================================================================== #
# JSON recovery — handles truncated output from very long meetings
# ================================================================== #

def _recover_json(text: str) -> List[Dict]:
    """
    Multi-strategy parser that recovers as many segments as possible
    even if Gemini's output is truncated mid-array.
    """
    text = text.strip()

    # Strip markdown fences
    if "```" in text:
        text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()

    # Fix bare decimals: "10." → "10.0"
    text = re.sub(r'(\d+)\.(\s*[,}\]])', r'\1.0\2', text)

    # Strategy 1: parse the full array
    start = text.find("[")
    end   = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            result = json.loads(text[start:end + 1])
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    # Strategy 2: recover every fully-closed object even if array truncated
    if start == -1:
        return []

    text = text[start:]
    objects = []
    depth, in_str, esc, obj_start = 0, False, False, -1

    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start != -1:
                try:
                    obj = json.loads(text[obj_start:i + 1])
                    if ("speaker" in obj
                            and "start" in obj
                            and "end" in obj
                            and obj["end"] > obj["start"]):
                        objects.append(obj)
                except Exception:
                    pass
                obj_start = -1

    if objects:
        print(f"[Diarizer] ⚠️  Recovered {len(objects)} segments from truncated output")
    return objects


# ================================================================== #
# Pass 1A — Video-based diarization
# ================================================================== #

def _diarize_from_video(
    client: genai.Client,
    video_gcs_uri: str,
    duration_hint: str,
) -> List[Dict]:
    """
    Watch the full video to diarize by face identity and lip movement.

    Gemini tracks:
    - Whose mouth/lips are visibly moving at each moment
    - Face identity — same person always gets the same label
    - Body gestures that accompany speech
    - Gaze direction of listeners (they look at the speaker)
    """
    print(f"[Diarizer] 🎥 Pass 1A: Video diarization (face + lip tracking)")
    print(f"[Diarizer]    URI: {video_gcs_uri}")

    video_part = types.Part(
        file_data=types.FileData(file_uri=video_gcs_uri, mime_type="video/mp4")
    )

    prompt = f"""You are a professional speaker diarization system analyzing a video meeting.

Watch this ENTIRE video from start to finish very carefully.

=== YOUR PRIMARY TASK ===
For every moment of the video, determine EXACTLY who is speaking.

=== HOW TO IDENTIFY SPEAKERS ===
Use these signals IN ORDER OF PRIORITY:

1. LIP MOVEMENT (most reliable)
   - Watch whose mouth/lips are actually moving and forming words
   - Even subtle lip movement indicates the active speaker
   - Distinguish between the speaker and people mouthing along or reacting

2. FACE IDENTITY (critical for consistency)
   - Memorize each unique face at the start of the video
   - Assign a permanent label to each face: Speaker 1, Speaker 2, etc.
   - NEVER change which label belongs to which face — be consistent throughout
   - If a face leaves and returns, it keeps the same label

3. BODY LANGUAGE
   - The speaking person typically has more head movement, gestures
   - Listeners are typically still or nodding

4. GAZE DIRECTION
   - Other participants usually look toward the active speaker
   - Use this to confirm who is speaking when lips are hard to see

=== CRITICAL ACCURACY RULES ===
- Speaker 1 = the FIRST person whose lips move in the video
- A person's label NEVER changes once assigned
- If you are unsure between two people, pick the one whose lips moved last
- Do NOT assign a label to silence — skip pure silence gaps
- Merge consecutive segments from the same speaker (no micro-segments)
- Minimum segment duration: 2 seconds
- Maximum total segments: 100{duration_hint}

=== OUTPUT FORMAT ===
Return ONLY a valid JSON array. No explanation, no markdown, no other text.
Every timestamp is in seconds as a decimal number.

[
  {{"speaker": "Speaker 1", "start": 0.0, "end": 45.2}},
  {{"speaker": "Speaker 2", "start": 45.2, "end": 112.8}},
  {{"speaker": "Speaker 1", "start": 112.8, "end": 180.0}}
]

Begin analysis now and return the JSON array:"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[video_part, prompt],
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=16384,
            ),
        )
        segments = _recover_json(response.text.strip())
        print(f"[Diarizer] ✓ Video diarization: {len(segments)} raw segments")
        return segments
    except Exception as e:
        print(f"[Diarizer] ⚠️  Video diarization error: {e}")
        return []


# ================================================================== #
# Pass 1B — Audio-based diarization (fallback)
# ================================================================== #

def _diarize_from_audio(
    client: genai.Client,
    audio_gcs_uri: str,
    duration_hint: str,
) -> List[Dict]:
    """
    Listen to the full audio to diarize by voice characteristics.

    Used when no video is available (camera-off meetings, audio-only files).
    Gemini focuses on pitch, timbre, rhythm, and speaking style to
    separate speakers.
    """
    print(f"[Diarizer] 🎧 Pass 1B: Audio diarization (voice characteristics)")
    print(f"[Diarizer]    URI: {audio_gcs_uri}")

    audio_part = types.Part(
        file_data=types.FileData(file_uri=audio_gcs_uri, mime_type="audio/flac")
    )

    prompt = f"""You are a professional speaker diarization system analyzing meeting audio.

Listen to this ENTIRE audio recording from start to finish very carefully.

=== YOUR PRIMARY TASK ===
For every moment of the audio, determine EXACTLY who is speaking.

=== HOW TO IDENTIFY SPEAKERS ===
Listen carefully for these voice characteristics:

1. VOICE PITCH (most distinctive)
   - High pitch vs low pitch — this is the clearest difference between speakers
   - A consistently high-pitched voice and a consistently low-pitched voice
     are ALWAYS two different people
   - Female voices are typically higher pitched than male voices

2. VOCAL TIMBRE (the "color" of the voice)
   - Each person has a unique voice texture — breathy, nasal, clear, deep, etc.
   - Once you identify a timbre as belonging to Speaker X, always use that label

3. SPEAKING RHYTHM AND PACE
   - Some speakers are fast, others measured or slow
   - Rhythm patterns are unique to each person

4. ACCENT AND PRONUNCIATION
   - Individual pronunciation patterns are consistent within one speaker

5. BREATHING AND PAUSE PATTERNS
   - Each speaker has characteristic pause lengths between sentences

=== CRITICAL RULES ===
- Speaker 1 = the FIRST voice you hear
- A speaker label NEVER changes once assigned to a voice
- Even if speakers sound somewhat similar, use pitch as the tiebreaker
- Do NOT create a new speaker label for the same voice just because
  they started speaking in a different tone or volume
- Silence gaps between speakers should close the previous segment
  and open the next when the next voice starts
- Minimum segment duration: 2 seconds (ignore shorter noise bursts)
- Merge consecutive segments from the same speaker with no gap between them
- Maximum total segments: 100{duration_hint}

=== OUTPUT FORMAT ===
Return ONLY a valid JSON array. No explanation, no markdown, no other text.
Every timestamp is in seconds as a decimal number.

[
  {{"speaker": "Speaker 1", "start": 0.0, "end": 45.2}},
  {{"speaker": "Speaker 2", "start": 45.2, "end": 112.8}},
  {{"speaker": "Speaker 1", "start": 112.8, "end": 180.0}}
]

Begin analysis now and return the JSON array:"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[audio_part, prompt],
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=16384,
            ),
        )
        segments = _recover_json(response.text.strip())
        print(f"[Diarizer] ✓ Audio diarization: {len(segments)} raw segments")
        return segments
    except Exception as e:
        print(f"[Diarizer] ⚠️  Audio diarization error: {e}")
        return []


# ================================================================== #
# Pass 2 — Voice characterization (gender-aware labels)
# ================================================================== #

def _characterize_speakers(
    client: genai.Client,
    audio_gcs_uri: str,
    segments: List[Dict],
) -> Dict[str, Dict]:
    """
    Second Gemini call to describe each speaker's voice characteristics.
    Used to add gender/pitch annotations to labels so they are human-readable
    and consistent (e.g. "Speaker 1 (Female)" instead of "Speaker 1").
    """
    unique_speakers = sorted({s["speaker"] for s in segments})
    if len(unique_speakers) <= 1:
        return {}

    # Pick the first occurrence of each speaker for reference timestamps
    first_occurrence = {}
    for seg in segments:
        sp = seg["speaker"]
        if sp not in first_occurrence:
            first_occurrence[sp] = seg

    audio_part = types.Part(
        file_data=types.FileData(file_uri=audio_gcs_uri, mime_type="audio/flac")
    )

    speaker_refs = "\n".join(
        f"  - {sp}: first speaks at {first_occurrence[sp]['start']:.1f}s "
        f"(segment ends at {first_occurrence[sp]['end']:.1f}s)"
        for sp in unique_speakers
    )

    prompt = f"""Listen to this audio. I have identified {len(unique_speakers)} distinct speakers.

Reference timestamps for each speaker:
{speaker_refs}

For EACH speaker label, listen to their voice and describe:
- gender: "male", "female", or "unclear"
- pitch: "high", "medium", or "low"
- style: a short phrase (e.g. "fast and energetic", "calm and measured", "soft-spoken")

Return ONLY a JSON object with these exact keys. No explanation:
{{
  "Speaker 1": {{"gender": "female", "pitch": "high", "style": "enthusiastic and fast"}},
  "Speaker 2": {{"gender": "male", "pitch": "low", "style": "calm and measured"}}
}}"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[audio_part, prompt],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=1024),
        )
        text = response.text.strip()
        text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e != -1:
            result = json.loads(text[s:e + 1])
            print(f"[Diarizer] ✓ Voice characterization: {len(result)} speakers described")
            return result
    except Exception as ex:
        print(f"[Diarizer] ⚠️  Voice characterization failed: {ex}")
    return {}


def _build_labels(char_map: Dict) -> Dict[str, str]:
    """
    Build gender-annotated labels. Female speakers get lower numbers
    as a consistent convention. Unlabelled speakers keep their number.
    """
    label_map = {}
    sorted_by_gender = sorted(
        char_map.items(),
        key=lambda kv: (
            0 if kv[1].get("gender", "").lower() == "female" else
            1 if kv[1].get("gender", "").lower() == "male"   else 2
        )
    )
    for idx, (original, info) in enumerate(sorted_by_gender, start=1):
        gender = info.get("gender", "").lower()
        if gender in ("female", "male"):
            label_map[original] = f"Speaker {idx} ({gender.capitalize()})"
        else:
            label_map[original] = f"Speaker {idx}"
    return label_map


# ================================================================== #
# Segment post-processing
# ================================================================== #

def _filter_segments(
    segments: List[Dict],
    audio_duration_seconds: Optional[float],
) -> List[Dict]:
    """Remove invalid segments (out of bounds, zero duration, wrong type)."""
    valid = []
    for s in segments:
        try:
            start   = float(s.get("start", 0))
            end     = float(s.get("end",   0))
            speaker = str(s.get("speaker", ""))
            if not speaker or end <= start or start < 0:
                continue
            if audio_duration_seconds and audio_duration_seconds > 0:
                if start > audio_duration_seconds * 1.05:
                    continue
                end = min(end, audio_duration_seconds * 1.05)
            valid.append({"speaker": speaker, "start": round(start, 3), "end": round(end, 3)})
        except (TypeError, ValueError):
            continue
    return valid


def _merge_consecutive(segments: List[Dict], max_gap: float = 1.0) -> List[Dict]:
    """
    Merge consecutive segments from the same speaker if the gap between
    them is less than max_gap seconds.

    This is critical for accuracy: Gemini sometimes splits one continuous
    utterance into several fragments. Merging them ensures words are
    assigned to the right speaker without gaps or cuts.
    """
    if not segments:
        return []

    # Sort by start time first
    segments = sorted(segments, key=lambda s: s["start"])
    merged = [segments[0].copy()]

    for seg in segments[1:]:
        prev = merged[-1]
        gap  = seg["start"] - prev["end"]

        if seg["speaker"] == prev["speaker"] and gap <= max_gap:
            prev["end"] = seg["end"]
        else:
            merged.append(seg.copy())

    return merged


# ================================================================== #
# Public entry point
# ================================================================== #

def diarize_audio_with_vertex(
    gcs_uri: str,
    project_id: str,
    region: str = "asia-southeast1",
    audio_duration_seconds: Optional[float] = None,
    video_gcs_uri: Optional[str] = None,
    flac_path: Optional[str] = None,          # kept for API compat, not used
    num_speakers: Optional[int] = None,       # kept for API compat, not used
    characterize_speakers: bool = True,
) -> List[Dict]:
    """
    Gemini-based speaker diarization.

    Pass 1A — Video (if video_gcs_uri provided): watches faces and lips
    Pass 1B — Audio (fallback): listens to voice characteristics
    Pass 2  — Voice characterization: adds gender-aware labels

    Args:
        gcs_uri:                  GCS URI of the FLAC audio file.
        project_id:               GCP project ID.
        region:                   GCP region (for Vertex AI client).
        audio_duration_seconds:   Recording duration — used for timestamp
                                  grounding and out-of-bounds filtering.
        video_gcs_uri:            GCS URI of the MP4 video. When provided,
                                  video diarization is used (more accurate).
        characterize_speakers:    If True, run Pass 2 for gender labels.
    """
    print(f"\n[Diarizer] 🎙️  Gemini Speaker Diarization | {GEMINI_MODEL}")

    if video_gcs_uri:
        print(f"[Diarizer]    Mode: VIDEO (face + lip tracking) — most accurate")
    else:
        print(f"[Diarizer]    Mode: AUDIO (voice characteristics) — camera-off fallback")

    if audio_duration_seconds:
        h = int(audio_duration_seconds // 3600)
        m = int((audio_duration_seconds % 3600) // 60)
        print(f"[Diarizer]    Duration: {h}h {m}m ({audio_duration_seconds:.0f}s)")

    try:
        client = genai.Client(vertexai=True, project=project_id, location=region)
    except Exception as e:
        print(f"[Diarizer] ❌ Vertex AI init failed: {e}")
        return []

    # Build duration grounding hint for the prompt
    duration_hint = ""
    if audio_duration_seconds and audio_duration_seconds > 0:
        h = int(audio_duration_seconds // 3600)
        m = int((audio_duration_seconds % 3600) // 60)
        s = int(audio_duration_seconds % 60)
        duration_hint = (
            f"\n\n=== DURATION CONSTRAINT ==="
            f"\nThis recording is exactly {h}h {m}m {s}s long "
            f"({audio_duration_seconds:.1f} seconds total)."
            f"\nALL timestamps MUST be between 0.0 and {audio_duration_seconds:.1f}."
            f"\nAny timestamp beyond this is an error."
        )

    # ── Pass 1: Diarize ─────────────────────────────────────────────
    segments = []

    if video_gcs_uri:
        segments = _diarize_from_video(client, video_gcs_uri, duration_hint)

    if not segments:
        if video_gcs_uri:
            print(f"[Diarizer] 🔄 Video mode returned nothing — trying audio fallback")
        segments = _diarize_from_audio(client, gcs_uri, duration_hint)

    if not segments:
        print(f"[Diarizer] ❌ No segments from either mode — returning empty")
        return []

    # ── Post-process ────────────────────────────────────────────────
    segments = _filter_segments(segments, audio_duration_seconds)
    segments = _merge_consecutive(segments, max_gap=1.0)

    print(f"[Diarizer] ✓ {len(segments)} segments after filtering and merging")

    if not segments:
        return []

    # ── Pass 2: Voice characterization ─────────────────────────────
    if characterize_speakers and len({s["speaker"] for s in segments}) > 1:
        print(f"[Diarizer] 🔍 Pass 2: Characterizing speaker voices...")
        char_map = _characterize_speakers(client, gcs_uri, segments)

        if char_map:
            label_map = _build_labels(char_map)
            for seg in segments:
                orig = seg["speaker"]
                if orig in label_map:
                    seg["speaker"] = label_map[orig]

            for orig, new_label in label_map.items():
                info = char_map.get(orig, {})
                print(
                    f"[Diarizer]    {orig} → {new_label} | "
                    f"gender={info.get('gender','?')} | "
                    f"pitch={info.get('pitch','?')} | "
                    f"style={info.get('style','?')}"
                )

    # Final summary
    speakers_found = sorted({s["speaker"] for s in segments})
    print(f"[Diarizer] ✅ Final: {len(segments)} segments | {len(speakers_found)} speakers: {', '.join(speakers_found)}")
    return segments


# ================================================================== #
# Word assignment
# ================================================================== #

def assign_speakers_from_segments(words: list, segments: list) -> list:
    """
    Assign a speaker label to each word using its midpoint timestamp.

    Uses BOUNDARY_TOLERANCE to prevent words near speaker transitions
    from being cut or silently dropped. Words within BOUNDARY_TOLERANCE
    seconds of a segment boundary go to the closest segment by midpoint.
    """
    if not segments:
        for w in words:
            w["speaker_tag"] = "Speaker 1"
        return words

    # Sort segments by start time for binary-search-style lookup
    segs = sorted(segments, key=lambda s: s["start"])

    for w in words:
        mid = (w["start_time"] + w["end_time"]) / 2
        assigned = None

        # Find the segment whose range contains the word midpoint
        for seg in segs:
            if seg["start"] <= mid <= seg["end"]:
                assigned = seg["speaker"]
                break

        # Word falls in a gap — assign to nearest segment endpoint
        if assigned is None:
            nearest = min(
                segs,
                key=lambda s: min(abs(s["start"] - mid), abs(s["end"] - mid))
            )
            dist = min(abs(nearest["start"] - mid), abs(nearest["end"] - mid))
            # Always assign — never leave a word with no speaker
            assigned = nearest["speaker"]

            if dist > BOUNDARY_TOLERANCE:
                # Word is far from any segment — log for debugging
                pass  # silently assign to nearest

        w["speaker_tag"] = assigned

    return words


def merge_short_segments(segments: list, min_duration: float = 2.0) -> list:
    """Merge very short segments into their neighbours."""
    if not segments:
        return []
    merged = []
    current = segments[0].copy()
    for seg in segments[1:]:
        if (seg["speaker"] == current["speaker"] or
                (current["end"] - current["start"]) < min_duration):
            current["end"] = seg["end"]
        else:
            merged.append(current)
            current = seg.copy()
    merged.append(current)
    return merged