"""
transcript_formatter.py
-----------------------
Converts raw word-level STT output (with speaker tags and timestamps)
into a clean, human-readable transcript.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TranscriptSegment:
    """Represents one contiguous speech segment from a single speaker."""
    speaker_tag: int
    speaker_label: str
    text: str
    start_time: float
    end_time: float
    language_code: str = "si-LK"
    confidence: float = 1.0

    @property
    def start_timestamp(self) -> str:
        return _seconds_to_timestamp(self.start_time)

    @property
    def end_timestamp(self) -> str:
        return _seconds_to_timestamp(self.end_time)


def _seconds_to_timestamp(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _make_segment(words: list[dict]) -> TranscriptSegment:
    raw_tag = words[0].get("speaker_tag") or 1
    text = " ".join(w["word"] for w in words).strip()
    avg_confidence = sum(w["confidence"] for w in words) / len(words)
    languages = [w.get("language_code", "si-LK") for w in words]
    dominant_lang = max(set(languages), key=languages.count)

    # FIX: diarizer sets speaker_tag to "Speaker 1" (a string).
    # Avoid producing "Speaker Speaker 1" by checking the type.
    # AFTER (handles "Unknown", "Speaker 1", and numeric tags)
    if isinstance(raw_tag, str):
        if raw_tag.lower().startswith("speaker"):
            speaker_label = raw_tag          # already "Speaker 1" etc.
        elif raw_tag.lower() == "unknown":
            speaker_label = "Speaker ?"      # graceful fallback
        else:
            speaker_label = f"Speaker {raw_tag}"
    else:
        speaker_label = f"Speaker {raw_tag}"
        
    return TranscriptSegment(
        speaker_tag=raw_tag,
        speaker_label=speaker_label,
        text=text,
        start_time=words[0]["start_time"],
        end_time=words[-1]["end_time"],
        language_code=dominant_lang,
        confidence=round(avg_confidence, 3),
    )


def build_segments(
    words: list[dict],
    gap_threshold: float = 3.0,
) -> list[TranscriptSegment]:
    """
    Group word-level results into speaker segments.

    A new segment starts when:
      - The speaker changes, OR
      - There is a silence gap > gap_threshold seconds between consecutive words

    FIX: previously only split on time gaps — speaker changes were ignored,
    so diarization labels got mixed inside the same segment.
    """
    if not words:
        return []

    segments: list[TranscriptSegment] = []
    current_words = [words[0]]

    for word in words[1:]:
        prev = current_words[-1]
        gap = word["start_time"] - prev["end_time"]

        speaker_changed = (
            word.get("speaker_tag") is not None
            and prev.get("speaker_tag") is not None
            and word["speaker_tag"] != prev["speaker_tag"]
        )

        if gap > gap_threshold or speaker_changed:
            segments.append(_make_segment(current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        segments.append(_make_segment(current_words))

    return segments


def format_transcript(
    segments: list[TranscriptSegment],
    include_timestamps: bool = True,
    include_language_tag: bool = False,
) -> str:
    """
    Format segments into a human-readable timestamped transcript string.

    Example output:
        [00:00:05] Speaker 1: ආයුබෝවන්, හැමෝම ආවද?
        [00:00:12] Speaker 2: ඔව්, හැමෝම ඉන්නවා.
    """
    lines = []
    all_same_speaker = len(set(seg.speaker_label for seg in segments)) == 1

    for seg in segments:
        lang_tag = f" ({seg.language_code[:2]})" if include_language_tag else ""

        if include_timestamps and not all_same_speaker:
            ts = f"[{seg.start_timestamp}] "
            line = f"{ts}{seg.speaker_label}{lang_tag}: {seg.text}"
        else:
            line = seg.text

        lines.append(line)

    return "\n\n".join(lines)


def format_plain_text(segments: list[TranscriptSegment]) -> str:
    return " ".join(seg.text for seg in segments)


def format_speaker_summary(segments: list[TranscriptSegment]) -> str:
    speaker_times: dict[str, float] = {}
    speaker_word_counts: dict[str, int] = {}

    for seg in segments:
        label = seg.speaker_label
        duration = seg.end_time - seg.start_time
        speaker_times[label] = speaker_times.get(label, 0) + duration
        speaker_word_counts[label] = speaker_word_counts.get(label, 0) + len(seg.text.split())

    total_time = sum(speaker_times.values())
    lines = ["Speaker Participation Summary", "=" * 40]
    for speaker in sorted(speaker_times.keys()):
        secs = speaker_times[speaker]
        pct = (secs / total_time * 100) if total_time > 0 else 0
        words = speaker_word_counts[speaker]
        lines.append(
            f"{speaker:<12} {_seconds_to_timestamp(secs)}  "
            f"({pct:.0f}% of talk time)  {words} words"
        )
    return "\n".join(lines)


def merge_soft_splits(segments, max_gap: float = 1.5):
    """
    Merge segments split by short ASR pauses that belong to the same speaker.
    Only merges consecutive segments from the SAME speaker.
    """
    if not segments:
        return []

    merged = [segments[0]]

    for seg in segments[1:]:
        prev = merged[-1]

        same_speaker = seg.speaker_tag == prev.speaker_tag
        small_gap = (seg.start_time - prev.end_time) <= max_gap

        if same_speaker and small_gap:
            prev.text += " " + seg.text
            prev.end_time = seg.end_time
            prev.confidence = round((prev.confidence + seg.confidence) / 2, 3)
        else:
            merged.append(seg)

    return merged


def save_transcript(
    segments: list[TranscriptSegment],
    output_dir: str,
    meeting_name: str,
) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {}

    transcript_text = format_transcript(segments, include_timestamps=True)
    transcript_path = out / f"{meeting_name}_transcript.txt"
    transcript_path.write_text(transcript_text, encoding="utf-8")
    paths["transcript"] = str(transcript_path)
    print(f"[Formatter] ✓ Transcript saved → {transcript_path}")

    return paths