# 🎙️ AI Meeting Summarizer (Dual-Engine Architecture)

An enterprise-grade, 100% local audio transcription and summarization pipeline. It converts raw meeting audio into professional executive summaries without sending sensitive corporate data to third-party APIs.

## 🚀 Key Features
* **Dual-Engine Processing:** Uses OpenAI's `Whisper` for highly accurate speech-to-text transcription, pipelined directly into `Llama 3.1` for logical summarization.
* **Executive Formatting:** Automatically structures the chaotic transcript into an easy-to-read format: Executive Summary, Key Participants, and Action Items.
* **100% Privacy Compliant:** Both models run locally. Perfect for processing confidential board meetings, legal consultations, or patient-doctor audio logs.

## 🛠️ Tech Stack
* **Language:** Python 3
* **Transcription Engine:** OpenAI Whisper (Local) + FFmpeg
* **Summarization Engine:** Ollama (Llama 3.1)

## 🎯 Commercial Value
Saves hours of manual playback for executives and assistants. Transforms 1-hour Zoom/Teams audio files into actionable, 3-bullet-point JSON or Markdown summaries in seconds.