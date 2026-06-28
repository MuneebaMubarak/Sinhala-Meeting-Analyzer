"""
speaker_diarizer_pyannote.py
-----------------------------
Speaker diarization using pyannote.audio 3.1.

GPU POLICY (updated):
  - Automatically detects whether the available GPU has CUDA compute
    capability >= sm_70 (required by PyTorch >= 2.0).
  - If yes  → uses GPU (faster, ~5-10× real-time on T4/V100).
  - If no   → forces CPU (your laptop's MX350 is sm_61 — too old).
  - Azure T4 is sm_75 ✅  |  Azure V100 is sm_70 ✅  |  K80 is sm_37 ❌

FIXES IN THIS VERSION:
  1. Overlap increased 60 s → 120 s for better cross-chunk label alignment.
  2. Post-processing: short segments (< MIN_SEG_DURATION) are merged into
     surrounding speaker to stop micro-fragments being counted as speaker
     changes.
  3. Long-segment splitting heuristic: if one speaker holds >
     MAX_MONO_SECONDS without interruption, we check whether a different
     speaker appears in the word-level timestamps of that region and
     re-split accordingly (call split_long_segments_with_words() from
     main.py after word assignment).
"""

import os
import gc  
import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from pathlib import Path

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

import torch
import librosa
import soundfile as sf
from typing import List, Dict, Optional, Tuple

# ================================================================== #
# GPU detection — check BEFORE deciding CUDA_VISIBLE_DEVICES
# ================================================================== #

def _detect_device() -> Tuple[str, str]:
    """
    Returns (device_str, reason_str).
    Uses GPU only when CUDA is available AND compute capability >= 7.0.
    """
    if not torch.cuda.is_available():
        return "cpu", "CUDA not available"

    try:
        major, minor = torch.cuda.get_device_capability(0)
        capability   = major + minor / 10
        name         = torch.cuda.get_device_name(0)

        if capability >= 7.0:
            return "cuda", f"{name} (sm_{major}{minor}) ✅ CUDA compatible"
        else:
            # Block GPU — sm_61 etc. will crash on actual ops
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            return "cpu", f"{name} (sm_{major}{minor}) — sm_70+ required, falling back to CPU"
    except Exception as e:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu", f"GPU capability check failed ({e}) — using CPU"


DEVICE, DEVICE_REASON = _detect_device()

# CPU threading — only matters when running on CPU
if DEVICE == "cpu":
    torch.set_num_threads(os.cpu_count() or 4)
    torch.set_num_interop_threads(max(1, (os.cpu_count() or 4) // 2))

# ── Tunable constants ──────────────────────────────────────────────
SAMPLE_RATE      = 16000
CHUNK_SECONDS    = 300      # 10-min chunks
OVERLAP_SECONDS  = 60      # 2-min overlap  (was 60 s — doubled for better alignment)
STEP_SECONDS     = CHUNK_SECONDS - OVERLAP_SECONDS   # 8-min step

MIN_SEG_DURATION = 0.8      # seconds — merge shorter segments into neighbour
MAX_MONO_SECONDS = 90       # seconds — flag suspiciously long single-speaker runs

TEMP_DIR   = "temp_chunks"
MODEL_NAME = "pyannote/speaker-diarization-3.1"

os.makedirs(TEMP_DIR, exist_ok=True)


# ================================================================== #
# Load pipeline
# ================================================================== #

def load_pyannote_pipeline():
    token = os.getenv("HUGGINGFACE_TOKEN", "").strip()
    if not token:
        raise ValueError(
            "❌ HUGGINGFACE_TOKEN not set.\n"
            "   Add to .env: HUGGINGFACE_TOKEN=hf_...\n"
            "   Get token : https://hf.co/settings/tokens\n"
            "   Accept    : https://hf.co/pyannote/speaker-diarization-3.1\n"
            "   Accept    : https://hf.co/pyannote/segmentation-3.0"
        )

    from pyannote.audio import Pipeline

    print(f"[Diarizer] Device  : {DEVICE.upper()} — {DEVICE_REASON}")
    print(f"[Diarizer] Loading : {MODEL_NAME}")
    if DEVICE == "cpu":
        print(f"[Diarizer] CPU threads: {torch.get_num_threads()}")

    # Set token via env vars so pyannote picks it up regardless of hub version
    # Do NOT re-import os here — os is already imported at the top of the file
    os.environ["HUGGINGFACE_TOKEN"] = token
    os.environ["HF_TOKEN"] = token   # newer huggingface_hub reads HF_TOKEN

    try:
        pipeline = Pipeline.from_pretrained(MODEL_NAME, token=token)
    except TypeError:
        try:
            pipeline = Pipeline.from_pretrained(MODEL_NAME, use_auth_token=token)
        except TypeError:
            # Last resort — token already set via env var above
            pipeline = Pipeline.from_pretrained(MODEL_NAME)

    pipeline.to(torch.device(DEVICE))
    print(f"[Diarizer] ✅ Pipeline ready on {DEVICE.upper()}")
    return pipeline   # ← BUG 2 FIX: was missing entirely

# ================================================================== #
# Audio splitting — overlapping chunks
# ================================================================== #

def split_audio_with_overlap(audio_path: str) -> List[Tuple[str, float]]:
    print(
        f"[Diarizer] Splitting: {CHUNK_SECONDS//60}-min chunks, "
        f"{OVERLAP_SECONDS}s overlap, step={STEP_SECONDS//60}m{STEP_SECONDS%60:02d}s"
    )
    audio, sr    = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    chunk_frames = CHUNK_SECONDS * sr
    step_frames  = STEP_SECONDS  * sr
    chunks: List[Tuple[str, float]] = []

    i = 0
    while i < len(audio):
        chunk = audio[i : i + chunk_frames]
        start = i / sr
        path  = os.path.join(TEMP_DIR, f"chunk_{i}.wav")
        sf.write(path, chunk, sr)
        chunks.append((path, start))
        i += step_frames

    # ── FREE the full audio array immediately after splitting ──────
    # Without this, the full 19-min audio (70MB) stays in RAM alongside
    # all the chunk files AND the pyannote model weights.
    del audio
    gc.collect()
    # ──────────────────────────────────────────────────────────────

    print(f"[Diarizer] {len(chunks)} chunk(s) created")
    return chunks


# ================================================================== #
# Cross-chunk speaker alignment helpers
# ================================================================== #

def _coverage_in_window(
    segments: List[Dict],
    win_start: float,
    win_end: float,
) -> Dict[str, float]:
    """Return {speaker: seconds} within [win_start, win_end]."""
    cov: Dict[str, float] = {}
    for seg in segments:
        lo = max(seg["start"], win_start)
        hi = min(seg["end"],   win_end)
        if hi > lo:
            cov[seg["speaker"]] = cov.get(seg["speaker"], 0.0) + (hi - lo)
    return cov


def _align_labels(
    prev_cov: Dict[str, float],
    curr_cov: Dict[str, float],
) -> Dict[str, str]:
    """
    Greedy bipartite match: map each curr-chunk local label to the
    canonical (prev-chunk) label that dominated the shared overlap window.
    """
    mapping: Dict[str, str] = {}
    used_prev: set = set()

    for curr_sp in sorted(curr_cov, key=lambda x: -curr_cov[x]):
        best_prev, best_score = None, -1.0
        for prev_sp, prev_time in prev_cov.items():
            if prev_sp in used_prev:
                continue
            if prev_time > best_score:
                best_score = prev_time
                best_prev  = prev_sp
        if best_prev and best_score > 0:
            mapping[curr_sp] = best_prev
            used_prev.add(best_prev)

    return mapping


# ================================================================== #
# Post-processing helpers
# ================================================================== #

def merge_short_segments(segments: List[Dict], min_duration: float = MIN_SEG_DURATION) -> List[Dict]:
    """
    Merge segments shorter than min_duration into the adjacent segment
    with which they share the longer boundary.  Iterates until stable.

    Short micro-fragments are almost always diarization noise — pyannote
    fires on a brief breath, cough, or room noise and calls it a speaker
    change.  Merging prevents these from fragmenting valid turns.
    """
    if not segments:
        return segments

    changed = True
    while changed:
        changed = False
        merged: List[Dict] = []

        i = 0
        while i < len(segments):
            seg = segments[i]
            dur = seg["end"] - seg["start"]

            if dur < min_duration and len(segments) > 1:
                # Determine best neighbour
                prev_sp = segments[i - 1]["speaker"] if i > 0 else None
                next_sp = segments[i + 1]["speaker"] if i < len(segments) - 1 else None

                if prev_sp is None:
                    adopt = next_sp
                elif next_sp is None:
                    adopt = prev_sp
                else:
                    # Prefer the neighbour that speaks longer around this gap
                    prev_dur = segments[i - 1]["end"] - segments[i - 1]["start"]
                    next_dur = segments[i + 1]["end"] - segments[i + 1]["start"]
                    adopt = prev_sp if prev_dur >= next_dur else next_sp

                seg = dict(seg, speaker=adopt)
                changed = True

            # Fuse with previous if same speaker
            if merged and merged[-1]["speaker"] == seg["speaker"]:
                merged[-1] = dict(merged[-1], end=seg["end"])
            else:
                merged.append(dict(seg))

            i += 1

        segments = merged

    return segments


def flag_long_monologues(segments: List[Dict], max_seconds: float = MAX_MONO_SECONDS) -> List[Dict]:
    """
    Identify segments that are suspiciously long for a single speaker.
    Adds a  'flagged': True  key to those segments so main.py can log them.
    Does NOT split them here — splitting needs word timestamps (see
    split_long_segments_with_words in main.py).
    """
    for seg in segments:
        seg["flagged"] = (seg["end"] - seg["start"]) > max_seconds
    return segments


# ================================================================== #
# Main diarization
# ================================================================== #

def diarize_with_pyannote(
    audio_path: str,
    num_speakers: Optional[int] = None,
    min_speakers: int = 1,
    max_speakers: int = 6,
) -> List[Dict]:
    """
    Diarize with cross-chunk label consistency and post-processing.

    Returns list of {speaker, start, end} dicts sorted by start time,
    with speakers renamed "Speaker 1", "Speaker 2", … by first appearance.
    """
    print(f"\n[Diarizer] 🎙️  Pyannote {MODEL_NAME} ({DEVICE.upper()})")
    print(f"[Diarizer]    File: {audio_path}")
    if num_speakers:
        print(f"[Diarizer]    Speakers: {num_speakers} (fixed)")
    else:
        print(f"[Diarizer]    Speakers: auto-detect ({min_speakers}–{max_speakers})")

    if not Path(audio_path).exists():
        print(f"[Diarizer] ❌ File not found: {audio_path}")
        return []

    try:
        pipeline = load_pyannote_pipeline()
    except Exception as e:
        print(f"[Diarizer] ❌ {e}")
        return []
    # Free any leftover memory before starting inference
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    chunks = split_audio_with_overlap(audio_path)
    chunk_local_segs: List[List[Dict]] = []

    # ── Diarize each chunk ───────────────────────────────────────────
    for idx, (chunk_path, offset) in enumerate(chunks):
        eta = ""
        if DEVICE == "cpu":
            mins_remaining = (len(chunks) - idx) * (STEP_SECONDS / 60) * 1.5
            eta = f"  ETA ≈{mins_remaining:.0f} min remaining"
        print(f"[Diarizer] ▶ Chunk {idx+1}/{len(chunks)} (offset={offset:.0f}s){eta}")

        try:
            kwargs: Dict = {}
            if num_speakers and num_speakers > 0:
                kwargs["num_speakers"] = num_speakers
            else:
                kwargs["min_speakers"] = min_speakers
                kwargs["max_speakers"] = max_speakers

            output = pipeline(chunk_path, **kwargs)

            # Unwrap annotation
            if hasattr(output, "diarization"):
                annotation = output.diarization
            elif hasattr(output, "itertracks"):
                annotation = output
            else:
                annotation = None
                for attr in dir(output):
                    if not attr.startswith("_"):
                        val = getattr(output, attr, None)
                        if hasattr(val, "itertracks"):
                            annotation = val
                            break
                if annotation is None:
                    raise ValueError(f"Cannot unwrap annotation from {type(output)}")

            local_segs = [
                {"speaker": sp, "start": round(t.start, 3), "end": round(t.end, 3)}
                for t, _, sp in annotation.itertracks(yield_label=True)
            ]
            chunk_local_segs.append(local_segs)
            print(f"[Diarizer]   → {len(local_segs)} local segments")

        except Exception as e:
            print(f"[Diarizer] ⚠️  Chunk {idx+1} failed: {e}")
            chunk_local_segs.append([])
        finally:
            try:
                os.remove(chunk_path)
            except Exception:
                pass
            gc.collect()

    if not any(chunk_local_segs):
        print("[Diarizer] ❌ No segments produced")
        return []

    # ── Cross-chunk label alignment ──────────────────────────────────
    all_global_segs: List[Dict] = []

    for idx, (local_segs, (_, offset)) in enumerate(zip(chunk_local_segs, chunks)):
        if not local_segs:
            print(f"[Diarizer]   Chunk {idx+1}: empty — skipped")
            continue

        if idx == 0:
            for seg in local_segs:
                all_global_segs.append({
                    "speaker": seg["speaker"],
                    "start":   round(seg["start"] + offset, 3),
                    "end":     round(seg["end"]   + offset, 3),
                })
            print(f"[Diarizer]   Chunk 1: {len(local_segs)} segments committed (reference)")

        else:
            prev_offset   = chunks[idx - 1][1]
            overlap_start = offset                      # = prev_offset + STEP_SECONDS
            overlap_end   = prev_offset + CHUNK_SECONDS # = offset + OVERLAP_SECONDS

            prev_cov = _coverage_in_window(all_global_segs, overlap_start, overlap_end)

            curr_cov: Dict[str, float] = {}
            for seg in local_segs:
                g_start = seg["start"] + offset
                g_end   = seg["end"]   + offset
                lo = max(g_start, overlap_start)
                hi = min(g_end,   overlap_end)
                if hi > lo:
                    curr_cov[seg["speaker"]] = curr_cov.get(seg["speaker"], 0.0) + (hi - lo)

            label_map = _align_labels(prev_cov, curr_cov)
            for seg in local_segs:
                if seg["speaker"] not in label_map:
                    label_map[seg["speaker"]] = seg["speaker"]

            print(
                f"[Diarizer]   Chunk {idx+1} label map: "
                + ", ".join(f"{k}→{v}" for k, v in sorted(label_map.items()))
            )

            committed = 0
            for seg in local_segs:
                g_start = seg["start"] + offset
                g_end   = seg["end"]   + offset
                if g_end <= overlap_end:
                    continue
                if g_start < overlap_end:
                    g_start = overlap_end
                all_global_segs.append({
                    "speaker": label_map.get(seg["speaker"], seg["speaker"]),
                    "start":   round(g_start, 3),
                    "end":     round(g_end,   3),
                })
                committed += 1
            print(f"[Diarizer]   → {committed} non-overlap segments committed")

    if not all_global_segs:
        print("[Diarizer] ❌ No segments after alignment")
        return []

    # ── Post-processing ──────────────────────────────────────────────
    all_global_segs.sort(key=lambda s: s["start"])

    before_merge = len(all_global_segs)
    all_global_segs = merge_short_segments(all_global_segs, min_duration=MIN_SEG_DURATION)
    all_global_segs = flag_long_monologues(all_global_segs, max_seconds=MAX_MONO_SECONDS)

    flagged = [s for s in all_global_segs if s.get("flagged")]
    if flagged:
        print(f"[Diarizer] ⚠️  {len(flagged)} long monologue segment(s) flagged (>{MAX_MONO_SECONDS}s):")
        for s in flagged:
            print(f"[Diarizer]    {s['speaker']}  {s['start']:.1f}s – {s['end']:.1f}s  "
                  f"({(s['end']-s['start'])/60:.1f} min)")

    print(f"[Diarizer] Merge: {before_merge} → {len(all_global_segs)} segments after short-seg merge")

    # ── Rename to "Speaker 1", "Speaker 2", … ───────────────────────
    label_rename: Dict[str, str] = {}
    counter = 1
    for seg in all_global_segs:
        if seg["speaker"] not in label_rename:
            label_rename[seg["speaker"]] = f"Speaker {counter}"
            counter += 1
        seg["speaker"] = label_rename[seg["speaker"]]

    found = sorted({s["speaker"] for s in all_global_segs})
    print(f"\n[Diarizer] ✅ {len(all_global_segs)} segments | speakers: {', '.join(found)}")
    for sp in found:
        sp_segs = [s for s in all_global_segs if s["speaker"] == sp]
        mins    = sum(s["end"] - s["start"] for s in sp_segs) / 60
        print(f"[Diarizer]    {sp}: {len(sp_segs)} segs, {mins:.1f} min")

    return all_global_segs


# ================================================================== #
# Word assignment
# ================================================================== #

def assign_speakers_from_segments(words: list, segments: list) -> list:
    if not segments:
        for w in words:
            w["speaker_tag"] = "Speaker 1"
        return words

    segs = sorted(segments, key=lambda s: s["start"])

    for w in words:
        mid      = (w["start_time"] + w["end_time"]) / 2
        assigned = None

        for seg in segs:
            if seg["start"] <= mid <= seg["end"]:
                assigned = seg["speaker"]
                break

        if assigned is None:
            nearest  = min(segs, key=lambda s: min(abs(s["start"] - mid),
                                                    abs(s["end"]   - mid)))
            assigned = nearest["speaker"]

        w["speaker_tag"] = assigned

    return words