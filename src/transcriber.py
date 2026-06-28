"""
transcriber.py
--------------
Transcribes Sinhala (and mixed Sinhala–English) audio using Google Cloud
Speech-to-Text V2 API with the Chirp 2 model.

Why Chirp 2 + BatchRecognize?
  • Chirp 2 is Google's latest multilingual ASR model 
  • BatchRecognize offers the widest language support including si-LK
  • BatchRecognize supports long audio files (Teams recordings)
  • Word-level timestamps for precise transcript alignment
  • Automatic language detection between si-LK and en-US

Model identifier: "chirp_2"
Language codes  : ["si-LK", "en-US"]  (primary + fallback for mixed speech)
"""

import os
import time
from typing import Optional
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
from google.api_core.client_options import ClientOptions


def transcribe_meeting(
    gcs_uri: str,
    project_id: str,
    region: str = "asia-southeast1",
    primary_language: str = "si-LK",
    secondary_language: str = "en-US",
) -> cloud_speech.BatchRecognizeResponse:
    """
    Transcribe a Sinhala meeting audio file using Chirp 3 BatchRecognize.

    Args:
        gcs_uri:            GCS URI of the uploaded audio (gs://bucket/file.flac).
        project_id:         Google Cloud Project ID.
        region:             GCP region (Chirp 2 available in asia-southeast1, etc.).
        primary_language:   Primary language code — "si-LK" for Sinhala.
        secondary_language: Fallback language for mixed speech — "en-US".

    Returns:
        BatchRecognizeResponse containing transcript with timestamps and speakers.
    """
    print(f"\n[Transcriber] 🎙️  Starting Chirp 2 transcription")
    print(f"[Transcriber]    GCS URI  : {gcs_uri}")
    print(f"[Transcriber]    Languages: {primary_language} + {secondary_language}")
    print(f"[Transcriber]    Speakers : NOT SUPPORTED (Chirp model)")
    print(f"[Transcriber]    Region   : {region}")

    # Initialize Speech-to-Text V2 client pointing to the correct region
    client = SpeechClient(
        client_options=ClientOptions(
            api_endpoint=f"{region}-speech.googleapis.com"
        )
    )

    # ------------------------------------------------------------------ #
    # Recognition Configuration
    # ------------------------------------------------------------------ #
    recognition_config = cloud_speech.RecognitionConfig(
        # Auto-detect encoding from the FLAC file header
        auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),

        # Chirp 2 — Google's latest multilingual ASR model
        model="chirp_2",

        # Language codes: Sinhala as primary, English as secondary
        # Chirp 2 auto-switches between them during transcription
        language_codes=[primary_language, secondary_language],

        features=cloud_speech.RecognitionFeatures(
        
            # Include word-level timestamps for aligned transcript
            enable_word_time_offsets=True,
            # Include confidence scores per word
            enable_word_confidence=True,
            # Enable automatic punctuation for readability
            enable_automatic_punctuation=True,
        ),
    )

    # ------------------------------------------------------------------ #
    # BatchRecognize Request
    # BatchRecognize is required for:
    #   1. Long audio files (Teams meetings can be 1-3+ hours)
    #   2. Full language support including si-LK
    #   3. Speaker diarization
    # ------------------------------------------------------------------ #
    recognizer_path = f"projects/{project_id}/locations/{region}/recognizers/_"

    # Output config: store results back in GCS
    output_bucket = gcs_uri.split("/")[2]  # Extract bucket name from gs://bucket/...
    output_uri = f"gs://{output_bucket}/transcription-results/"

    request = cloud_speech.BatchRecognizeRequest(
        recognizer=recognizer_path,
        config=recognition_config,
        files=[
            cloud_speech.BatchRecognizeFileMetadata(uri=gcs_uri)
        ],
        recognition_output_config=cloud_speech.RecognitionOutputConfig(
            inline_response_config=cloud_speech.InlineOutputConfig(),
        ),
    )

    print("[Transcriber] ⏳ Submitting BatchRecognize job (may take several minutes)...")

    # Submit the batch job and wait for completion
    operation = client.batch_recognize(request=request)

    print("[Transcriber] ⏳ Job submitted. Waiting for completion...")
    print("[Transcriber]    (Chirp 2 BatchRecognize typically takes 1-3x audio duration)")

    # Poll for completion
    response = operation.result(timeout=15000)  # 4-hour timeout

    print("[Transcriber] ✓ Transcription complete!")
    return response


def extract_results(
    response: cloud_speech.BatchRecognizeResponse,
    gcs_uri: str,
) -> list[dict]:
    """
    Extract word-level results with speaker labels and timestamps
    from a BatchRecognizeResponse.

    Args:
        response: The completed BatchRecognizeResponse.
        gcs_uri:  The GCS URI of the original audio file.

    Returns:
        List of dicts, each with keys:
            word, speaker_tag, start_time, end_time, confidence, language_code
    """
    words = []

    # Get results for our specific file
    file_result = response.results.get(gcs_uri)
    if not file_result:
        print("[Transcriber] ⚠️  No results found for the submitted file.")
        return words

    for result in file_result.transcript.results:
        if not result.alternatives:
            continue

        alt = result.alternatives[0]  # Best alternative

        for word_info in alt.words:
            words.append({
                "word": word_info.word,
                "speaker_tag": getattr(word_info, "speaker_tag", None),
                "start_time": word_info.start_offset.total_seconds(),
                "end_time": word_info.end_offset.total_seconds(),
                "confidence": round(word_info.confidence, 3),
                "language_code": result.language_code,
            })

    print(f"[Transcriber] ✓ Extracted {len(words)} words from transcript")
    return words
