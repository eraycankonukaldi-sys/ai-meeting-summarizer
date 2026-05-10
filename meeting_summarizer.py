"""
AI Meeting Summarizer Pipeline (Dual-Engine Architecture)
Transcribes audio using local Whisper models and generates executive summaries via Llama 3.1.
Built for enterprise-grade local execution with strict privacy compliance.
"""

import os
import logging
from typing import Optional
import whisper
import ollama

# Configure enterprise-grade logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


class MeetingSummarizer:
    """
    A robust pipeline handling audio transcription and LLM-based summarization.
    """

    def __init__(
        self, transcription_model: str = "base", summary_model: str = "llama3.1"
    ):
        """
        Initializes the pipeline engines.
        Models are lazy-loaded to optimize memory usage during initialization.
        """
        self.transcription_model_name = transcription_model
        self.summary_model_name = summary_model
        self.whisper_model = None

    def _load_transcription_model(self) -> None:
        """Loads the Whisper model into memory if not already loaded."""
        if self.whisper_model is None:
            logging.info(
                f"Booting up transcription engine: Whisper '{self.transcription_model_name}'..."
            )
            self.whisper_model = whisper.load_model(self.transcription_model_name)

    def transcribe_audio(self, audio_path: str) -> Optional[str]:
        """
        Processes the audio file and returns the raw transcript.
        """
        if not os.path.exists(audio_path):
            logging.error(f"Audio file missing at path: {audio_path}")
            return None

        self._load_transcription_model()
        logging.info(
            "Transcribing audio. Hardware acceleration will be used if available..."
        )

        try:
            result = self.whisper_model.transcribe(audio_path)
            transcript = result.get("text", "").strip()
            logging.info("Transcription completed successfully.")
            return transcript
        except Exception as e:
            logging.error(f"Critical failure during transcription: {e}")
            return None

    def generate_executive_summary(self, transcript: str) -> Optional[str]:
        """
        Passes the transcript to the local LLM to extract actionable intelligence.
        """
        if not transcript:
            logging.warning("Empty transcript provided. Halting summarization.")
            return None

        logging.info(
            f"Engaging LLM engine ({self.summary_model_name}) for executive summarization..."
        )

        system_prompt = (
            "You are a highly efficient executive assistant. Your job is to read the raw meeting "
            "transcript and provide a structured summary.\n\n"
            "Format your response EXACTLY as follows:\n\n"
            "### 📝 Executive Summary\n"
            "(Provide a 2-3 sentence summary of the meeting's purpose and tone)\n\n"
            "### 👥 Key Participants\n"
            "(List the names and titles of the people mentioned)\n\n"
            "### 📌 Action Items & Key Points\n"
            "(Bullet points of important decisions, dates, or tasks)"
        )

        try:
            response = ollama.chat(
                model=self.summary_model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": transcript},
                ],
            )
            summary = response.get("message", {}).get("content", "").strip()
            logging.info("Executive summary compiled successfully.")
            return summary
        except Exception as e:
            logging.error(f"Critical failure during LLM summarization: {e}")
            return None

    def execute_pipeline(self, audio_path: str) -> None:
        """
        Executes the full dual-engine pipeline from audio ingestion to final report.
        """
        logging.info(f"--- STARTING PIPELINE: {audio_path} ---")

        # Step 1: Transcription
        transcript = self.transcribe_audio(audio_path)
        if not transcript:
            logging.error("Pipeline aborted at Phase 1 (Transcription).")
            return

        print("\n" + "=" * 70)
        print("🎙️ RAW TRANSCRIPT")
        print("=" * 70)
        print(transcript)
        print("=" * 70 + "\n")

        # Step 2: Summarization
        summary = self.generate_executive_summary(transcript)
        if not summary:
            logging.error("Pipeline aborted at Phase 2 (Summarization).")
            return

        print("\n" + "=" * 70)
        print("📋 EXECUTIVE MEETING SUMMARY")
        print("=" * 70)
        print(summary)
        print("=" * 70 + "\n")

        logging.info("--- PIPELINE COMPLETED SUCCESSFULLY ---")


# ==========================================
# 🚀 SYSTEM ENTRY POINT
# ==========================================
if __name__ == "__main__":
    # Instantiate the architecture and run the payload
    pipeline = MeetingSummarizer()
    pipeline.execute_pipeline("sample_audio.mp3")
