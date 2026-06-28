"""
audio_extractor.py
------------------
Extracts audio from a Microsoft Teams .mp4 recording and converts it
to the format required by Google Cloud Speech-to-Text:
  - Format : FLAC (lossless, best STT accuracy)
  - Sample rate : 16000 Hz (optimal for speech recognition)
  - Channels : 1 (mono — STT works better with mono)

Requires: ffmpeg installed on the system and accessible in PATH.
"""

import os
import subprocess
import ffmpeg
from pathlib import Path


def extract_audio(mp4_path: str, output_dir: str = "temp") -> str:
    """
    Extract audio track from an MP4 file and save as FLAC.

    Args:
        mp4_path:   Path to the .mp4 Teams recording.
        output_dir: Directory to save the extracted audio file.

    Returns:
        Path to the extracted .flac audio file.

    Raises:
        FileNotFoundError: If the mp4 file doesn't exist.
        RuntimeError:      If ffmpeg fails.
    """
    mp4_path = Path(mp4_path).resolve()

    if not mp4_path.exists():
        raise FileNotFoundError(f"MP4 file not found: {mp4_path}")

    if mp4_path.suffix.lower() != ".mp4":
        raise ValueError(f"Expected a .mp4 file, got: {mp4_path.suffix}")

    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Output file: same name as input but .flac
    flac_filename = mp4_path.stem + ".flac"
    flac_path = output_path / flac_filename

    print(f"[AudioExtractor] Input  : {mp4_path}")
    print(f"[AudioExtractor] Output : {flac_path}")
    print("[AudioExtractor] Extracting audio (this may take a moment)...")

    try:
        (
            ffmpeg
            .input(str(mp4_path))
            .output(
                str(flac_path),
                acodec="flac",        # Lossless audio codec
                ar=16000,             # 16kHz sample rate — optimal for STT
                ac=1,                 # Mono channel
                map="0:a:0",          # Take the first audio stream
            )
            .overwrite_output()
            .run(quiet=True)
        )
    except ffmpeg.Error as e:
        raise RuntimeError(
            f"ffmpeg failed to extract audio.\n"
            f"Make sure ffmpeg is installed: https://ffmpeg.org/download.html\n"
            f"Error: {e.stderr.decode() if e.stderr else str(e)}"
        )

    # Verify the output was created
    if not flac_path.exists() or flac_path.stat().st_size == 0:
        raise RuntimeError("Audio extraction produced an empty file.")

    size_mb = flac_path.stat().st_size / (1024 * 1024)
    print(f"[AudioExtractor] ✓ Done — {size_mb:.1f} MB → {flac_path.name}")

    return str(flac_path)


def get_audio_duration(mp4_path: str) -> float:
    """
    Get the duration of an MP4 file in seconds using ffprobe.

    Args:
        mp4_path: Path to the .mp4 file.

    Returns:
        Duration in seconds (float).
    """
    try:
        probe = ffmpeg.probe(mp4_path)
        duration = float(probe["format"]["duration"])
        return duration
    except ffmpeg.Error:
        return 0.0
