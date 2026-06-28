"""
analyzer_openai.py
------------------
Analyzes Sinhala meeting transcripts using OpenAI GPT-4o-mini.

Why GPT-4o-mini over Groq for this task:
  ✅ 128,000 token context window — no chunking needed, even for 2-hour meetings
  ✅ Efficient Unicode handling — Sinhala costs ~1.5 tokens/char (vs ~7.5 on LLaMA)
  ✅ Excellent Sinhala language understanding — trained on multilingual data
  ✅ No TPM rate limit errors — handles full transcripts in one call
  ✅ Reliable and consistent output quality

Pipeline per run:
  1. Normalize  — fix English loanwords written in Sinhala script (one call)
  2. Analyze    — generate English analysis from normalized transcript (one call)
  3. Translate  — convert English analysis to Sinhala (one call)
  Total: 3 API calls, ~30-60 seconds for any meeting length
"""

import os
import json
from pathlib import Path
from openai import OpenAI, RateLimitError

# ------------------------------------------------------------------ #
# Model — gpt-4o-mini is the best balance of quality, speed, and cost
# Understands Sinhala natively, handles mixed Sinhala-English perfectly
# Cost: ~$0.002 per meeting analysis (extremely cheap)
# ------------------------------------------------------------------ #
MODEL_NAME = "gpt-4o-mini"


# ------------------------------------------------------------------ #
# Prompts
# ------------------------------------------------------------------ #

NORMALIZATION_PROMPT = """
You are a bilingual Sinhala-English linguist and expert text normalizer.

BACKGROUND:
In Sri Lankan Sinhala speech, English words are frequently borrowed and spoken
phonetically using Sinhala pronunciation. The Chirp 2 speech-to-text system only
supports Sinhala, so when speakers use English loanwords, those words get
transcribed in Sinhala script instead of English letters.

For example:
  ෆ්‍රන්ට් එන්ඩ්    →  Frontend
  බැක් එන්ඩ්         →  Backend
  ඒ පී ආයි           →  API
  ටෙස්ටින්           →  Testing
  ඩිප්ලෝයිමන්ට්     →  Deployment
  ඩොකියුමන්ටේෂන්    →  Documentation
  ප්‍රොජෙක්ට්        →  Project
  ටීම්               →  Team
  මීටින්             →  Meeting
  ෆික්ස්             →  Fix
  ඉෂූ / ඉෂුස්        →  Issue / Issues
  බ්ලොකර්ස්          →  Blockers
  ස්ටේටස්            →  Status
  ප්‍රොග්‍රස්         →  Progress
  අප්ඩේට්            →  Update
  ශෙයාර්             →  Share
  ෆීචර්              →  Feature
  ඩේටා               →  Data
  සර්වර්             →  Server
  ඩේට්බේස්           →  Database
  කෝඩ්               →  Code
  රිව්‍යු            →  Review
  ස්ප්‍රින්ට්        →  Sprint
  ස්ටෑන්ඩ්-අප්       →  Stand-up
  රිලීස්             →  Release
  ක්ලයන්ට්          →  Client
  ඇල්ගොරිතම්        →  Algorithm
  මොඩල්              →  Model
  ඩීල් ලර්නින්       →  Deep Learning
  මැෂින් ලර්නින්     →  Machine Learning
  ජෙනරේටිව්         →  Generative
  ෆ්‍රේම්වර්ක්        →  Framework
  ලයිබ්‍රරි          →  Library

YOUR TASK:
Using your deep knowledge of BOTH Sinhala and English:

1. Read each line carefully
2. Identify any word or phrase that is clearly an English term written
   phonetically in Sinhala script — this includes:
   - IT / software / tech terms
   - Business / project management terms
   - Modern concepts with no traditional Sinhala equivalent
   - English words that sound like Sinhala when read aloud
3. Replace ONLY those words with their correct English spelling
4. Keep ALL genuine Sinhala words EXACTLY as they are — do not touch them
5. Do NOT translate Sinhala sentences into English
6. Do NOT rephrase, summarize, or restructure anything
7. Preserve every timestamp [HH:MM:SS] and "Speaker X:" label exactly
8. The output MUST have the exact same number of lines as the input
9. Do NOT repeat words unnecessarily
10. Remove duplicate tokens

IMPORTANT:
If a word is commonly written in English in technical contexts,
ALWAYS convert it to English even if it blends into Sinhala sentences.

OUTPUT: Only the corrected transcript. No explanations, no commentary.

TRANSCRIPT TO NORMALIZE:
------------------------
{transcript}
------------------------
"""

ENGLISH_ANALYSIS_PROMPT = """
You are an expert meeting analyst fluent in both Sinhala and English.

You have been given a transcript of a Microsoft Teams meeting conducted in
Sinhala (සිංහල) or mixed Sinhala-English. The transcript includes timestamps.

Your task is to thoroughly analyze the content and produce a comprehensive
structured report in ENGLISH ONLY.

Important notes:
- The transcript may contain both Sinhala text and English words mixed together
- Understand the full meaning even when sentences mix both languages
- Reference specific timestamps when noting important moments
- If a section genuinely has no content, write "None identified."

TRANSCRIPT:
----------
{transcript}
----------

{emotion_section}
Generate the following report in ENGLISH:

================================================================================
ENGLISH ANALYSIS
================================================================================

## 1. MEETING SUMMARY
A thorough 4-6 sentence summary covering:
- What the meeting was about (purpose/agenda)
- Who participated (use Speaker labels)
- Key topics covered
- What was accomplished or concluded

## 2. KEY DISCUSSION POINTS
A detailed numbered list of ALL main topics discussed during the meeting.
For each point include a brief explanation of what was said.

## 3. ACTION ITEMS
List every actionable task identified. If none, write "None identified."
Format:
- [ ] **Action**: <clear description of the task>  |  **Owner**: <Speaker X or Unknown>  |  **Deadline**: <specific date or TBD>

## 4. DECISIONS MADE
A numbered list of every decision or agreement reached during the meeting.
Include WHO was involved in each decision.
If none, write "None identified."

## 5. BLOCKERS / UNRESOLVED ISSUES
List every problem, obstacle, or open question that was raised but NOT resolved.
Include any concerns or risks mentioned.
If none, write "None identified."

## 6. MEETING SENTIMENT & DYNAMICS
Observations on:
- Overall meeting tone (productive / collaborative / tense / one-way presentation / etc.)
- Who spoke the most / dominant speakers
- Level of engagement and participation
- Any notable dynamics between participants
"""

SINHALA_TRANSLATION_PROMPT = """
ඔබ දක්ෂ සිංහල පරිවර්තකයෙකි. (You are a skilled Sinhala translator.)

පහත ඉංග්‍රීසි රැස්වීම් විශ්ලේෂණ වාර්තාව සිංහල භාෂාවට පරිවර්තනය කරන්න.
(Translate the following English meeting analysis report into Sinhala.)

නීති: (Rules:)
- EXACT same structure and content — translate only, do not add or remove anything
- Keep all Speaker labels (Speaker 1, Speaker 2) as-is — do not translate them
- Keep timestamps [HH:MM:SS] exactly as-is
- Keep English technical terms (API, Frontend, Backend, etc.) in English
- Keep action item checkboxes [ ] exactly as-is
- Produce natural, fluent Sinhala — not word-for-word robotic translation

Use EXACTLY these Sinhala section headings:
## 1. රැස්වීමේ සාරාංශය
## 2. ප්‍රධාන සංවාද කරුණු
## 3. කළයුතු කාර්යයන්
## 4. ගත් තීරණ
## 5. නොවිසඳුණු ගැටළු / බාධා
## 6. රැස්වීමේ හැඟීම සහ සහභාගීත්වය

For action items use this format exactly:
- [ ] **කාර්යය**: <task description in Sinhala>  |  **වගකීම**: <owner>  |  **කාලසීමාව**: <deadline>

ENGLISH ANALYSIS TO TRANSLATE:
-------------------------------
{english_analysis}
-------------------------------
"""


# ------------------------------------------------------------------ #
# Internal helpers
# ------------------------------------------------------------------ #

def _get_client() -> OpenAI:
    """Create OpenAI client using API key from .env"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "\n❌ OPENAI_API_KEY not found in .env\n"
            "   Add to .env: OPENAI_API_KEY=your-key-here\n"
            "   Get a key at: https://platform.openai.com/api-keys"
        )
    return OpenAI(api_key=api_key)


def _call(client: OpenAI, system: str, prompt: str,
          max_tokens: int = 2000, temperature: float = 0.2) -> str:
    """Single OpenAI API call with error handling."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()


# ------------------------------------------------------------------ #
# Public functions
# ------------------------------------------------------------------ #

def normalize_transcript_with_openai(transcript_text: str) -> str:
    """
    Normalize English terms written phonetically in Sinhala script.

    GPT-4o-mini handles the full transcript in ONE call — no chunking needed.
    128k context window fits even a 2-hour meeting transcript comfortably.

    Args:
        transcript_text: Raw transcript from Chirp 2 STT.

    Returns:
        Normalized transcript with English loanwords in correct English spelling.
    """
    client = _get_client()
    print(f"\n[Normalizer] 🔤 Normalizing English terms ({MODEL_NAME})...")
    print(f"[Normalizer]    Transcript: {len(transcript_text):,} chars — single call (no chunking)")

    try:
        result = _call(
            client,
            system=(
                "You are a precise bilingual Sinhala-English text normalizer. "
                "You identify English loanwords written in Sinhala script and restore "
                "them to correct English spelling. You never translate or modify genuine "
                "Sinhala text."
            ),
            prompt=NORMALIZATION_PROMPT.format(transcript=transcript_text),
            max_tokens=min(len(transcript_text) + 500, 16000),  # output ≈ same size as input
            temperature=0.0,   # zero creativity — must be precise and deterministic
        )
        print(f"[Normalizer] ✓ Normalization complete ({len(result):,} chars)")
        return result

    except RateLimitError:
        print("[Normalizer] ⚠️ Rate limit — using original transcript")
        return transcript_text
    except Exception as e:
        print(f"[Normalizer] ⚠️ Error: {e} — using original transcript")
        return transcript_text


def analyze_transcript_openai(transcript_text: str, meeting_name: str, emotion_context: str = "") -> dict:
    """
    Analyze a Sinhala meeting transcript using GPT-4o-mini.

    Two-stage approach:
      Stage 1: transcript → English analysis   (1 call, full transcript)
      Stage 2: English analysis → Sinhala      (1 call, small English text)
    Why two stages instead of one bilingual call:
      - Produces much higher quality output in each language
      - English analysis is generated first with full attention to transcript
      - Sinhala translation is then done on the clean English, giving fluent output
      - Total tokens are lower than requesting both languages in one prompt

    Args:
        transcript_text: Normalized transcript (from normalize_transcript_with_openai).
        meeting_name:    Name identifier for output files.

    Returns:
        Dict with meeting_name, model_used, raw_analysis (full bilingual report).
    """
    client = _get_client()
    print(f"\n[Analyzer] 🤖 Analyzing with OpenAI ({MODEL_NAME})")
    print(f"[Analyzer]    Transcript: {len(transcript_text):,} chars")
    print(f"[Analyzer]    No chunking needed — 128k context window")

    try:
        # ---------------------------------------------------------- #
        # STAGE 1 — Generate English analysis from full transcript
        # GPT-4o-mini handles the complete transcript in one call
        # ---------------------------------------------------------- #
        print(f"\n[Analyzer]    Stage 1/2 — Generating English analysis...")

        # Build prompt — include emotion data if available
        emotion_section = ""
        if emotion_context:
            emotion_section = f"\n\n{emotion_context}\n"

        prompt = ENGLISH_ANALYSIS_PROMPT.format(
            transcript=transcript_text,
            emotion_section=emotion_section,
        )

        english_analysis = _call(
            client,
            system=(
                "You are an expert meeting analyst fluent in Sinhala and English. "
                "You analyze meeting transcripts thoroughly and produce detailed, "
                "accurate, well-structured reports. When facial emotion data is "
                "provided, incorporate it into your sentiment and dynamics analysis."
            ),
            prompt=prompt,
            max_tokens=2500,
            temperature=0.2,
        )

        print(f"[Analyzer]    ✓ English analysis: {len(english_analysis):,} chars")

        # ---------------------------------------------------------- #
        # STAGE 2 — Translate English analysis to Sinhala
        # Input is only the English analysis (small) — fast and cheap
        # ---------------------------------------------------------- #
        print(f"[Analyzer]    Stage 2/2 — Translating to Sinhala...")

        sinhala_analysis = _call(
            client,
            system=(
                "ඔබ දක්ෂ සිංහල පරිවර්තකයෙකි. ඔබ ව්‍යාපාරික ලේඛන සිංහල භාෂාවට "
                "ස්වාභාවිකව සහ නිවැරදිව පරිවර්තනය කරයි. "
                "(You are a skilled Sinhala translator specializing in business documents.)"
            ),
            prompt=SINHALA_TRANSLATION_PROMPT.format(english_analysis=english_analysis),
            max_tokens=3000,
            temperature=0.1,   # low temperature for faithful translation
        )

        print(f"[Analyzer]    ✓ Sinhala translation: {len(sinhala_analysis):,} chars")

        # ---------------------------------------------------------- #
        # Combine into final bilingual report
        # ---------------------------------------------------------- #
        final_report = (
            "================================================================================\n"
            "SECTION 1 — ENGLISH ANALYSIS\n"
            "================================================================================\n\n"
            f"{english_analysis}\n\n"
            "================================================================================\n"
            "SECTION 2 — සිංහල විශ්ලේෂණය\n"
            "================================================================================\n\n"
            f"{sinhala_analysis}\n"
        )

        print(f"[Analyzer] ✓ Analysis complete — {len(final_report):,} chars total")

        return {
            "meeting_name": meeting_name,
            "model_used": MODEL_NAME,
            "raw_analysis": final_report,
        }

    except RateLimitError:
        print("[Analyzer] ⚠️ OpenAI rate limit. Check usage at platform.openai.com")
        return {
            "meeting_name": meeting_name,
            "model_used": MODEL_NAME,
            "raw_analysis": "Analysis unavailable — rate limit. Check platform.openai.com/usage",
        }
    except Exception as e:
        print(f"[Analyzer] ❌ Error: {e}")
        return {
            "meeting_name": meeting_name,
            "model_used": MODEL_NAME,
            "raw_analysis": f"Analysis failed: {e}",
        }


def save_analysis(analysis: dict, output_dir: str, meeting_name: str) -> str:
    """Save analysis report to markdown and JSON files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    md_path = out / f"{meeting_name}_analysis.md"
    md_path.write_text(analysis["raw_analysis"], encoding="utf-8")

    json_path = out / f"{meeting_name}_analysis.json"
    json_path.write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[Analyzer] ✓ Analysis saved → {md_path}")
    print(f"[Analyzer] ✓ JSON saved     → {json_path}")
    return str(md_path)