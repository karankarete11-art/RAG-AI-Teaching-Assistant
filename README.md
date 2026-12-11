# RAG AI Teaching Assistant for Video Courses

A local Retrieval-Augmented Generation (RAG) pipeline that turns video lectures into a searchable, timestamp-aware Q&A assistant without relying on external cloud LLM APIs.

## Overview

Students often struggle to remember which lecture covers a specific topic and where it appears in a long video series. This project converts course videos into structured, timestamped transcript chunks, generates dense vector embeddings locally, retrieves the most relevant segments using cosine similarity, and prompts a local LLM to guide learners to the exact video and timestamp.

## Architecture & Workflow

1. **Video to Audio (`video_to_mp3.py`)**: Extracts tutorial metadata from video filenames and converts videos in `videos/` to `.mp3` files in `audios/` using FFmpeg.
2. **Speech Transcription & Translation (`mp3_to_json.py`)**: Uses OpenAI Whisper (`large-v2`) to process Hindi course audio (`language="hi"`, `task="translate"`) into timestamped segments (`number`, `title`, `start`, `end`, `text`) saved to `jsons/`.
3. **Vector Embedding Indexing (`preprocess_json.py`)**: Sends transcript chunks to a local Ollama endpoint (`bge-m3`) to generate embeddings, stores them in a `pandas` DataFrame, and persists the index to `embeddings.joblib`.
4. **Query Retrieval & Response Generation (`process_incoming.py`)**: Embeds user queries via `bge-m3`, ranks chunks using `cosine_similarity` (top 5 results), constructs a context-grounded prompt, generates an answer with `llama3.2` via Ollama, and exports `prompt.txt` and `response.txt`.

## Tech Stack

- **Language:** Python
- **Speech-to-Text:** OpenAI Whisper (`large-v2`)
- **Local LLM & Embeddings:** Ollama (`llama3.2`, `bge-m3`)
- **Data & ML Libraries:** `pandas`, `numpy`, `scikit-learn`, `joblib`, `requests`
- **Media Processing:** FFmpeg (`subprocess`)

## Setup & Usage

1. **Prerequisites**: Install Python dependencies (`openai-whisper`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `requests`), install **FFmpeg**, and run **Ollama** locally with `bge-m3` and `llama3.2` pulled.
2. **Prepare Folders**: Create `videos/`, `audios/`, and `jsons/` directories and place course videos inside `videos/`.
3. **Run the Pipeline**:
   ```bash
   python video_to_mp3.py
   python mp3_to_json.py
   python preprocess_json.py
   python process_incoming.py
