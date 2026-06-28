"""
main.py — Teams Meeting Analyzer (Sinhala)

New in this version:
  - split_long_segments_with_words(): re-splits flagged long monologues
    using Chirp-2 word-level speaker tags — recovers missed short turns
    (the 08:59–end Speaker 1 missed-turns problem).
  - filter_repeated_words(): removes Chirp-2 ASR hallucination loops.
  - compute_diarization_quality(): generates a pseudo-DER accuracy
    report without needing a manual reference transcript.
"""

import os
import re
import sys
import click
from pathlib import Path
from dotenv import load_dotenv
from collections import defaultdict
from typing import List, Dict, Optional, Tuple

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

from speaker_diarizer_pyannote import (
    diarize_with_pyannote,
    assign_speakers_from_segments,
)

from audio_extractor import extract_audio, get_audio_duration
from gcs_uploader import upload_to_gcs, delete_from_gcs
from transcriber import transcribe_meeting, extract_results
from transcript_formatter import build_segments, format_transcript, merge_soft_splits
from analyzer_openai import normalize_transcript_with_openai, analyze_transcript_openai, save_analysis
from emotion_analyzer_gemini import (
    extract_emotions_from_video,
    summarize_emotions,
    format_emotions_for_llm,
    save_emotion_data,
)


def get_env(key: str, required: bool = True) -> str:
    value = os.getenv(key, "").strip()
    if required and not value:
        click.echo(f"\n❌ Missing environment variable: {key}")
        sys.exit(1)
    return value


def _ts_to_seconds(ts: str) -> float:
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    return 0.0


# ================================================================== #
# FIX A — ASR repetition filter
# ================================================================== #

def filter_repeated_words(words: list, max_consecutive: int = 3) -> list:
    """
    Remove Chirp-2 ASR hallucination: thousands of identical consecutive
    tokens (e.g. "AI AI AI AI …").
    Keeps up to max_consecutive copies; logs removals.
    """
    if not words:
        return words

    filtered: list = []
    i = 0
    while i < len(words):
        token   = words[i].get("word", "").strip().lower()
        run_end = i
        while (run_end + 1 < len(words) and
               words[run_end + 1].get("word", "").strip().lower() == token):
            run_end += 1

        run_len = run_end - i + 1
        if run_len > max_consecutive:
            for j in range(i, i + max_consecutive):
                filtered.append(words[j])
            print(
                f"[Filter] ⚠️  Collapsed {run_len}× '{words[i].get('word', token)}' "
                f"→ kept {max_consecutive}, removed {run_len - max_consecutive}"
            )
        else:
            for j in range(i, run_end + 1):
                filtered.append(words[j])
        i = run_end + 1

    before, after = len(words), len(filtered)
    if before != after:
        print(f"[Filter] Words before: {before:,}  after: {after:,}  "
              f"(removed {before - after:,} hallucinated tokens)")
    else:
        print("[Filter] ✅ No repeated-word hallucinations detected")
    return filtered


# ================================================================== #
# FIX B — Re-split long monologues using word-level speaker tags
# ================================================================== #

def split_long_segments_with_words(
    segments: list,
    words: list,
    min_words_for_split: int = 5,
    min_split_duration: float = 2.0,
) -> list:
    """
    For each segment flagged as suspiciously long (flagged=True), look at
    the word-level speaker_tag assignments inside that window.  If a
    different speaker has >= min_words_for_split consecutive words there,
    split the segment and insert the interjection.

    This recovers missed short turns like the 08:59–end region where
    Speaker 1 had brief turns that pyannote folded into Speaker 2's block.

    Args:
        segments:             Output of diarize_with_pyannote (already word-assigned).
        words:                Word list with speaker_tag already assigned.
        min_words_for_split:  Minimum run of a different speaker's words
                              before we create a new segment.
        min_split_duration:   Minimum seconds the split sub-segment must
                              cover (avoids hairline splits).

    Returns:
        Expanded segment list, sorted by start time.
    """
    if not words or not segments:
        return segments

    word_sorted = sorted(words, key=lambda w: w["start_time"])
    new_segments: list = []
    split_count = 0

    for seg in segments:
        if not seg.get("flagged", False):
            # Not flagged — keep as-is (remove the flagged key)
            s = dict(seg)
            s.pop("flagged", None)
            new_segments.append(s)
            continue

        seg_sp    = seg["speaker"]
        seg_start = seg["start"]
        seg_end   = seg["end"]

        # Words inside this segment
        inside = [
            w for w in word_sorted
            if w["start_time"] >= seg_start and w["end_time"] <= seg_end
        ]

        if not inside:
            s = dict(seg)
            s.pop("flagged", None)
            new_segments.append(s)
            continue

        # Walk through words looking for runs of a different speaker
        sub_segs: list = []
        current_sp    = inside[0].get("speaker_tag", seg_sp)
        current_start = inside[0]["start_time"]
        current_end   = inside[0]["end_time"]
        run_count     = 1

        for w in inside[1:]:
            w_sp = w.get("speaker_tag", seg_sp)
            if w_sp == current_sp:
                current_end = w["end_time"]
                run_count  += 1
            else:
                # Speaker changed
                if run_count >= min_words_for_split:
                    duration = current_end - current_start
                    if duration >= min_split_duration:
                        sub_segs.append({
                            "speaker": current_sp,
                            "start":   round(current_start, 3),
                            "end":     round(current_end,   3),
                        })
                    # else — too short, ignore
                else:
                    # Not enough words — absorb into new speaker's run
                    pass

                current_sp    = w_sp
                current_start = w["start_time"]
                current_end   = w["end_time"]
                run_count     = 1

        # Flush last run
        if run_count >= min_words_for_split:
            duration = current_end - current_start
            if duration >= min_split_duration:
                sub_segs.append({
                    "speaker": current_sp,
                    "start":   round(current_start, 3),
                    "end":     round(current_end,   3),
                })

        if len(sub_segs) <= 1:
            # No useful split found — keep original
            s = dict(seg)
            s.pop("flagged", None)
            new_segments.append(s)
        else:
            split_count += len(sub_segs) - 1
            for ss in sub_segs:
                new_segments.append(ss)
            print(
                f"[Split] ✂  Segment {seg_sp} [{seg_start:.1f}–{seg_end:.1f}s] "
                f"→ {len(sub_segs)} sub-segments"
            )

    new_segments.sort(key=lambda s: s["start"])
    if split_count:
        print(f"[Split] Total long-segment splits applied: {split_count}")
    else:
        print("[Split] No long-segment splits needed")

    return new_segments


# ================================================================== #
# FIX C — Diarization quality / pseudo-DER report
# ================================================================== #

def compute_diarization_quality(
    segments: list,
    words: list,
    output_path: str = None,
) -> dict:
    """
    Compute a pseudo-DER accuracy report WITHOUT a manual reference.

    Metrics produced:
      consistency_score   — % of word runs where ALL words in a diarization
                            segment agree on speaker (higher = better).
      speaker_confusion   — % of transitions where adjacent segments are
                            the same speaker (likely false alarm splits).
      short_seg_ratio     — % of segments < 1 s (noise indicator).
      long_mono_ratio     — % of segments > 90 s (missed-turn indicator).
      pseudo_der          — rough estimate: (confusion + short) / 2.
                            NOT a true DER (no reference) but directionally
                            correlates.  True DER needs rttm ground-truth.

    A true DER requires a reference RTTM file from manual annotation.
    pyannote can compute it via:
        from pyannote.metrics.diarization import DiarizationErrorRate
        metric = DiarizationErrorRate()
        der = metric(reference_annotation, hypothesis_annotation)
    Export your hypothesis via pipeline._to_rttm() if you want to compare
    against a manually annotated reference later.

    Returns dict of metric scores (all 0–100 % scale where applicable).
    """
    if not segments or not words:
        return {}

    total_segs  = len(segments)
    total_words = len(words)
    total_dur   = sum(s["end"] - s["start"] for s in segments)

    # ── Metric 1: Word-level consistency ────────────────────────────
    # For each segment, check if all words inside agree with segment speaker.
    consistent_words = 0
    total_words_in_segs = 0
    word_sorted = sorted(words, key=lambda w: w["start_time"])

    for seg in segments:
        inside = [
            w for w in word_sorted
            if w["start_time"] >= seg["start"] and w["end_time"] <= seg["end"]
        ]
        for w in inside:
            total_words_in_segs += 1
            if w.get("speaker_tag") == seg["speaker"]:
                consistent_words += 1

    consistency = (consistent_words / total_words_in_segs * 100) if total_words_in_segs else 0

    # ── Metric 2: False-alarm transitions (same-speaker adj. segs) ──
    false_alarm_transitions = 0
    for i in range(1, len(segments)):
        if segments[i]["speaker"] == segments[i - 1]["speaker"]:
            false_alarm_transitions += 1
    fa_rate = (false_alarm_transitions / (total_segs - 1) * 100) if total_segs > 1 else 0

    # ── Metric 3: Short segment ratio ───────────────────────────────
    short_segs  = sum(1 for s in segments if (s["end"] - s["start"]) < 1.0)
    short_ratio = (short_segs / total_segs * 100) if total_segs else 0

    # ── Metric 4: Long monologue ratio ──────────────────────────────
    long_segs  = sum(1 for s in segments if (s["end"] - s["start"]) > 90)
    long_ratio = (long_segs / total_segs * 100) if total_segs else 0

    # ── Metric 5: Pseudo-DER ────────────────────────────────────────
    # Approximation only — real DER needs ground truth RTTM
    pseudo_der = (100 - consistency + fa_rate) / 2
    pseudo_der = min(100, max(0, pseudo_der))

    # ── Speaker balance ──────────────────────────────────────────────
    speaker_times: Dict[str, float] = defaultdict(float)
    for s in segments:
        speaker_times[s["speaker"]] += s["end"] - s["start"]

    report = {
        "total_segments":        total_segs,
        "total_words":           total_words,
        "total_duration_min":    round(total_dur / 60, 1),
        "consistency_pct":       round(consistency, 1),
        "false_alarm_trans_pct": round(fa_rate, 1),
        "short_seg_pct":         round(short_ratio, 1),
        "long_mono_pct":         round(long_ratio, 1),
        "pseudo_der_pct":        round(pseudo_der, 1),
        "estimated_accuracy_pct": round(100 - pseudo_der, 1),
        "speaker_talk_time_min": {sp: round(t / 60, 1) for sp, t in speaker_times.items()},
    }

    # ── Console output ───────────────────────────────────────────────
    click.echo("\n" + "=" * 50)
    click.echo("📊 DIARIZATION QUALITY REPORT")
    click.echo("=" * 50)
    click.echo(f"  Total segments     : {total_segs}")
    click.echo(f"  Total duration     : {report['total_duration_min']} min")
    click.echo(f"  Word consistency   : {consistency:.1f}%  (words matching segment speaker)")
    click.echo(f"  False-alarm splits : {fa_rate:.1f}%  (same-speaker adjacent segs)")
    click.echo(f"  Short seg ratio    : {short_ratio:.1f}%  (segs < 1 s)")
    click.echo(f"  Long mono ratio    : {long_ratio:.1f}%  (segs > 90 s)")
    click.echo(f"  Pseudo-DER         : {pseudo_der:.1f}%")
    click.echo(f"  Estimated accuracy : {report['estimated_accuracy_pct']:.1f}%  ← headline number")
    click.echo("\n  Speaker talk time:")
    for sp, mins in sorted(report["speaker_talk_time_min"].items()):
        click.echo(f"    {sp}: {mins} min")
    click.echo("=" * 50)
    click.echo(
        "\n  ℹ️  Pseudo-DER is an ESTIMATE without a reference transcript.\n"
        "     For true DER, annotate a 5-min sample manually and compare\n"
        "     against the RTTM export from pyannote.\n"
    )

    # ── Save to file ─────────────────────────────────────────────────
    if output_path:
        import json
        Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        click.echo(f"[Quality] Report saved → {output_path}")

    return report


# ================================================================== #
# Emotion enrichment
# ================================================================== #

def enrich_transcript_with_emotions(transcript_text: str, emotion_readings: list) -> str:
    if not emotion_readings:
        return transcript_text

    emotion_timeline = []
    for reading in emotion_readings:
        ts_secs  = reading.get("timestamp_secs", 0)
        emotions = reading.get("emotions", [])
        if emotions:
            best = max(emotions, key=lambda e: e.get("confidence", 0))
            emotion_timeline.append({
                "secs":       ts_secs,
                "emotion":    best.get("dominant_emotion", "neutral"),
                "confidence": best.get("confidence", 0),
                "narrative":  best.get("narrative", ""),
            })

    if not emotion_timeline:
        return transcript_text

    blocks   = transcript_text.split("\n\n")
    enriched = []
    for block in blocks:
        if not block.strip():
            continue
        ts_match = re.match(r"\[(\d{2}:\d{2}:\d{2})\]", block)
        if ts_match:
            seg_secs = _ts_to_seconds(ts_match.group(1))
            closest  = min(emotion_timeline, key=lambda e: abs(e["secs"] - seg_secs))
            if abs(closest["secs"] - seg_secs) <= 45 and closest["confidence"] >= 50:
                tag = f"  Emotion detected: {closest['emotion'].lower()}"
                enriched.append(block + "\n" + tag)
            else:
                enriched.append(block)
        else:
            enriched.append(block)
    return "\n\n".join(enriched)


# ================================================================== #
# CLI
# ================================================================== #

@click.command()
@click.option("--input",           "-i", "mp4_name",       default=None)
@click.option("--output",          "-o", "output_dir",     default="outputs", show_default=True)
@click.option("--speakers",        "-s", "max_speakers",   default=None, type=int)
@click.option("--language",        "-l", "primary_lang",   default=None)
@click.option("--skip-cleanup",                            is_flag=True, default=False)
@click.option("--transcript-only",                         is_flag=True, default=False)
@click.option("--gcs-uri",                                 default=None)
@click.option("--emotions",                                is_flag=True, default=False)
@click.option("--quality-report",                          is_flag=True, default=False,
              help="Compute and save diarization quality / pseudo-DER report.")
def main(
    mp4_name, output_dir, max_speakers, primary_lang,
    skip_cleanup, transcript_only, gcs_uri, emotions, quality_report,
):
    """🎙️  Teams Meeting Analyzer — Sinhala Language"""

    click.echo("\n" + "=" * 60)
    click.echo("  🎙️  Teams Meeting Analyzer — Sinhala Language")
    click.echo("=" * 60)

    input_folder = Path(__file__).parent.parent / "input"
    input_folder.mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path("temp").mkdir(parents=True, exist_ok=True)

    mp4_files = sorted(input_folder.glob("*.mp4"))
    if not mp4_files:
        click.echo(f"\n❌ No .mp4 files found in: {input_folder.resolve()}\n")
        sys.exit(1)

    if mp4_name:
        search_name = mp4_name if mp4_name.endswith(".mp4") else mp4_name + ".mp4"
        matches = [f for f in mp4_files if f.name.lower() == search_name.lower()]
        if not matches:
            click.echo(f"\n❌ File not found: '{search_name}'")
            sys.exit(1)
        mp4_path = str(matches[0])
        click.echo(f"\n📂 Selected: {matches[0].name}")
    elif len(mp4_files) == 1:
        mp4_path = str(mp4_files[0])
        click.echo(f"\n📂 Auto-detected: {mp4_files[0].name}")
    else:
        click.echo(f"\n📂 Multiple files found:")
        for i, f in enumerate(mp4_files, 1):
            click.echo(f"     {i}. {f.name}  ({f.stat().st_size/1024/1024:.1f} MB)")
        click.echo(f"\n   Run with: python src/main.py --input 'filename'\n")
        sys.exit(0)

    project_id         = get_env("GOOGLE_CLOUD_PROJECT")
    bucket_name        = get_env("GCS_BUCKET_NAME")
    region             = get_env("GCP_REGION", required=False) or "asia-southeast1"
    primary_language   = primary_lang or get_env("PRIMARY_LANGUAGE", required=False) or "si-LK"
    secondary_language = get_env("SECONDARY_LANGUAGE", required=False) or "en-US"
    meeting_name       = Path(mp4_path).stem

    click.echo(f"\n📋 Configuration:")
    click.echo(f"   Meeting   : {mp4_path}")
    click.echo(f"   Project   : {project_id}")
    click.echo(f"   Bucket    : {bucket_name}")
    click.echo(f"   Region    : {region}")
    click.echo(f"   Languages : {primary_language} + {secondary_language}")
    click.echo(f"   Output    : {output_dir}/")

    # ── STEP 1: Extract Audio ────────────────────────────────────────
    click.echo("\n" + "-" * 60)
    click.echo("STEP 1/5 — Extracting audio from MP4")
    click.echo("-" * 60)

    duration = get_audio_duration(mp4_path)
    if duration > 0:
        h, m = int(duration // 3600), int((duration % 3600) // 60)
        click.echo(f"   Meeting duration: {h}h {m}m ({duration:.0f}s)")

    flac_path = extract_audio(mp4_path, output_dir="temp")

    # ── STEP 2: Upload to GCS ────────────────────────────────────────
    click.echo("\n" + "-" * 60)
    click.echo("STEP 2/5 — Uploading to Google Cloud Storage")
    click.echo("-" * 60)

    if not gcs_uri:
        gcs_uri = upload_to_gcs(flac_path, bucket_name)

    mp4_size_mb   = Path(mp4_path).stat().st_size / (1024 * 1024)
    video_gcs_uri = None
    click.echo(f"[GCS] Video file: {mp4_size_mb:.1f} MB — uploading…")
    try:
        video_gcs_uri = upload_to_gcs(mp4_path, bucket_name)
        click.echo(f"[GCS] ✓ Video uploaded: {video_gcs_uri}")
    except Exception as e:
        click.echo(f"[GCS] ⚠️  Video upload failed: {e}")

    # ── STEP 3: Transcribe ───────────────────────────────────────────
    click.echo("\n" + "-" * 60)
    click.echo("STEP 3/5 — Transcribing with Google Chirp 2 (si-LK)")
    click.echo("-" * 60)

    response = transcribe_meeting(
        gcs_uri=gcs_uri,
        project_id=project_id,
        region=region,
        primary_language=primary_language,
        secondary_language=secondary_language,
    )
    words = extract_results(response, gcs_uri)

    # Filter ASR hallucinations
    click.echo("\n[Filter] Scanning for repeated-word ASR hallucinations…")
    words = filter_repeated_words(words, max_consecutive=3)

    # ── STEP 3.5: Diarization ────────────────────────────────────────
    click.echo("\n" + "-" * 60)
    click.echo("STEP 3.5/5 — Speaker Diarization (Pyannote)")
    click.echo("-" * 60)

    diarization_segments = diarize_with_pyannote(
        flac_path,
        num_speakers=None,
        max_speakers=max_speakers or 6,
    )

    if not diarization_segments:
        click.echo("⚠️  No diarization segments — fallback to Speaker 1")
    else:
        click.echo(f"[Diarizer] ✅ {len(diarization_segments)} segments")

    # Assign word-level speakers FIRST (needed for long-segment splitting)
    words = assign_speakers_from_segments(words, diarization_segments)

    # Re-split suspiciously long monologue segments using word evidence
    click.echo("\n[Split] Checking for long monologue segments to re-split…")
    diarization_segments = split_long_segments_with_words(
        diarization_segments,
        words,
        min_words_for_split=5,
        min_split_duration=2.0,
    )

    # Re-assign after potential splits
    words = assign_speakers_from_segments(words, diarization_segments)

    # ── Quality report (optional) ────────────────────────────────────
    if quality_report:
        quality_path = str(Path(output_dir) / f"{meeting_name}_diarization_quality.json")
        compute_diarization_quality(diarization_segments, words, output_path=quality_path)

    # ── Build transcript ─────────────────────────────────────────────
    segments       = build_segments(words, gap_threshold=3.0)
    segments       = merge_soft_splits(segments)
    raw_transcript = format_transcript(
        segments,
        include_timestamps=True,
        include_language_tag=False,
    )

    # ── STEP 4: Normalize ────────────────────────────────────────────
    click.echo("\n" + "-" * 60)
    click.echo("STEP 4/5 — Normalizing transcript with OpenAI")
    click.echo("-" * 60)

    normalized_transcript = normalize_transcript_with_openai(raw_transcript)
    click.echo("\n📄 Transcript Preview (first 500 chars):")
    click.echo(normalized_transcript[:500])

    # ── STEP 4.5: Emotions ───────────────────────────────────────────
    emotion_summary_text = ""
    emotion_readings_raw = []

    if emotions:
        click.echo("\n" + "-" * 60)
        click.echo("STEP 4.5/5 — Emotion Detection (Gemini via Vertex AI)")
        click.echo("-" * 60)

        emotion_readings_raw = extract_emotions_from_video(
            mp4_path=mp4_path,
            transcript_text=normalized_transcript,
            audio_gcs_uri=gcs_uri,
            video_gcs_uri=video_gcs_uri,
        )

        if emotion_readings_raw:
            emotion_summary      = summarize_emotions(emotion_readings_raw)
            emotion_summary_text = format_emotions_for_llm(emotion_summary)
            save_emotion_data(emotion_readings_raw, emotion_summary, output_dir, meeting_name)
            click.echo("\n📊 Emotion Summary:")
            click.echo(emotion_summary_text)
        else:
            click.echo("[Emotion] ℹ️  No emotion data extracted")

    # ── Save transcript ──────────────────────────────────────────────
    if emotion_readings_raw:
        final_transcript = enrich_transcript_with_emotions(normalized_transcript, emotion_readings_raw)
        click.echo("[Transcript] 💭 Emotion annotations added")
    else:
        final_transcript = normalized_transcript

    final_path = Path(output_dir) / f"{meeting_name}_transcript.txt"
    final_path.write_text(final_transcript, encoding="utf-8")
    click.echo(f"[Transcript] ✓ Saved → {final_path}")

    # ── STEP 5: Analysis ─────────────────────────────────────────────
    if not transcript_only:
        click.echo("\n" + "-" * 60)
        click.echo("STEP 5/5 — Analyzing with OpenAI")
        click.echo("-" * 60)

        analysis = analyze_transcript_openai(
            transcript_text=normalized_transcript,
            meeting_name=meeting_name,
            emotion_context=emotion_summary_text,
        )
        save_analysis(analysis, output_dir, meeting_name)
        click.echo("\n" + "=" * 60)
        click.echo("📊 MEETING ANALYSIS REPORT")
        click.echo("=" * 60)
        click.echo(analysis["raw_analysis"][:600])

    # ── Cleanup ──────────────────────────────────────────────────────
    if not skip_cleanup:
        click.echo("\n[Cleanup] Removing temporary files…")
        try:
            os.remove(flac_path)
        except Exception:
            pass
        delete_from_gcs(gcs_uri)
        if video_gcs_uri:
            delete_from_gcs(video_gcs_uri)
            click.echo("[Cleanup] ✓ Deleted video from GCS")

    click.echo("\n" + "=" * 60)
    click.echo("✅ DONE! Output files:")
    click.echo(f"   📄 Transcript : {final_path}")
    if not transcript_only:
        click.echo(f"   🤖 AI Analysis: {output_dir}/{meeting_name}_analysis.md")
        click.echo(f"   📋 JSON data  : {output_dir}/{meeting_name}_analysis.json")
    if emotions and emotion_summary_text:
        click.echo(f"   🎭 Emotions   : {output_dir}/{meeting_name}_emotions.json")
    if quality_report:
        click.echo(f"   📈 DER Report : {output_dir}/{meeting_name}_diarization_quality.json")
    click.echo("=" * 60 + "\n")


if __name__ == "__main__":
    main()