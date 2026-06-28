"""
split_video.py
--------------
Split a long .mp4 into smaller chunks before transcription.
Recommended: 15-minute chunks for best results.

Usage:
    python src/split_video.py --input "input/long_meeting.mp4" --duration 15
"""

import click
import ffmpeg
from pathlib import Path


@click.command()
@click.option("--input", "-i", "mp4_path", required=True,
              help="Path to the long .mp4 file")
@click.option("--duration", "-d", default=15,
              help="Chunk duration in minutes (default: 15)")
def split_video(mp4_path: str, duration: int):
    """Split a long MP4 into smaller chunks for processing."""

    mp4 = Path(mp4_path)
    if not mp4.exists():
        click.echo(f"❌ File not found: {mp4_path}")
        return

    output_dir = mp4.parent
    stem = mp4.stem
    duration_secs = duration * 60

    # Get total duration
    probe = ffmpeg.probe(str(mp4))
    total_secs = float(probe["format"]["duration"])
    total_mins = total_secs / 60
    num_chunks = int(total_secs / duration_secs) + 1

    click.echo(f"\n📹 Input  : {mp4.name}")
    click.echo(f"   Length : {total_mins:.1f} minutes")
    click.echo(f"   Chunks : {num_chunks} × {duration} min parts")
    click.echo(f"   Output : {output_dir}/\n")

    for i in range(num_chunks):
        start = i * duration_secs
        if start >= total_secs:
            break

        out_name = output_dir / f"{stem}_part{i+1:02d}.mp4"

        click.echo(f"[Split] Part {i+1}/{num_chunks} → {out_name.name}")
        (
            ffmpeg
            .input(str(mp4), ss=start, t=duration_secs)
            .output(str(out_name), c="copy")  # copy streams — instant, no re-encode
            .overwrite_output()
            .run(quiet=True)
        )

    click.echo(f"\n✅ Done! Drop the part files into input/ and run:")
    click.echo(f"   python src/main.py --input '{stem}_part01'")
    click.echo(f"   python src/main.py --input '{stem}_part02'")
    click.echo(f"   ...")


if __name__ == "__main__":
    split_video()