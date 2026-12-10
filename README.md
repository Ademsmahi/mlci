# Agentic AI System for Intelligent Video Summarization

Workbench comparing a **Monolithic Video-Language Model (`Qwen/Qwen2.5-VL-7B-Instruct`)** against a **3-Agent Collaborative Pipeline** on educational tutorials (`Short` 5–10m, `Medium` 15–25m, and `Long` 35–60m tiers).

## Pipeline Status
- **Phase 1 Baseline (Complete):** Monolithic `Qwen2.5-VL-7B-Instruct` + Offline Mock Mode ([models/qwen_baseline.py](models/qwen_baseline.py)).
- **Agent 1 — Temporal Grounding & Segmentation, Coarse Pass (Complete):** Fuses lightweight OpenCV visual boundary cues (HSV histogram + luminance diff at 1 fps) with `faster-whisper` ASR transcripts and intent-aware focus filtering into typed `CandidateWindow` JSON handoffs ([agents/schemas.py](agents/schemas.py), [agents/segmentation_agent.py](agents/segmentation_agent.py)).
- **Agent 2 — Event & Action Recognition, Fine Pass (Complete):** Samples change-deduplicated dense keyframes (`336x336`) inside shortlisted windows with boundary padding and local transcript context, emitting `{event_title, start_sec, end_sec, actions, key_objects_or_code, step_type}` via `Qwen2.5-VL-7B` on CUDA or visual+ASR fine extraction on CPU ([agents/event_recognition_agent.py](agents/event_recognition_agent.py)).
- **Agent 3 — Synthesis & Verification, Alignment & Formatting Pass (Complete):** Deduplicates overlapping padded events, enforces strict chronological ordering, prunes non-matching segments, verifies Agent 1 timestamp grounding, re-samples ambiguous boundaries, and formats user-adapted Markdown/JSON summaries ([agents/synthesis_agent.py](agents/synthesis_agent.py)).

## Features
- **Video Library & Add Video Manager** ([utils/video_manager.py](utils/video_manager.py), [data/videos_registry.json](data/videos_registry.json)):
  - Persistent JSON registry pre-seeded with FreeCodeCamp tutorial entries across `Short`, `Medium`, and `Long` tiers.
  - Upload `.mp4` files (saved to `data/videos/`), register existing local `.mp4` paths with optional Ground-Truth JSON, or fetch metadata/chapters from YouTube URLs via `yt-dlp`.
- **Interactive Video Player & Timestamp Seeking** ([app.py](app.py)):
  - Built-in `st.video` player with clickable `▶ MM:SS` event/window cards that jump directly to each predicted, Agent 1, or ground-truth timestamp.
- **Monolithic `Qwen2.5-VL-7B-Instruct` Baseline** ([models/qwen_baseline.py](models/qwen_baseline.py)):
  - Includes `fps` list unwrapping for `transformers` validation and `cap_pixels_per_frame=True` with configurable `max_pixels` (`224x224` default) for 16 GB T4 GPUs.
  - Automatically switches to **Mock / Offline JSON Mode** when no CUDA GPU is detected, reading/writing `results/baseline_<video_id>.json`.

## Project Structure
```text
.
├── app.py                        # Streamlit workbench UI (Baseline + 3-Agent Pipeline)
├── agents/
│   ├── schemas.py                # Typed JSON contracts for multi-agent handoffs
│   ├── segmentation_agent.py     # Agent 1: OpenCV boundaries + faster-whisper fusion
│   ├── event_recognition_agent.py# Agent 2: Adaptive dense keyframes + VLM/CPU fine pass
│   └── synthesis_agent.py        # Agent 3: Deduplication, boundary check & formatting
├── models/
│   └── qwen_baseline.py          # Qwen2.5-VL-7B monolithic baseline + offline mock mode
├── utils/
│   └── video_manager.py          # Registry, local .mp4 upload, and yt-dlp metadata helper
├── data/
│   ├── videos_registry.json      # Persistent video library metadata
│   └── videos/                   # Local .mp4 files (gitignored)
├── results/                      # Cached transcripts & evaluation JSONs (gitignored)
├── tests/
│   ├── test_phase1.py            # Phase 1 baseline & registry unit tests
│   ├── test_agent1_segmentation.py # Agent 1 visual/ASR fusion & schema unit tests
│   ├── test_agent2_recognition.py  # Agent 2 keyframe dedup & schema unit tests
│   └── test_agent3_synthesis.py    # Agent 3 verification, alignment & e2e tests
└── requirements.txt
```

## Setup & Usage
1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Launch the Streamlit workbench:
   ```powershell
   python -m streamlit run app.py
   ```
3. Run unit tests:
   ```powershell
   python -m unittest discover -s tests -v
   ```

## Quick Reproducible Example (Agent 1)
Download the test tutorial (automatically merges video + AAC audio with PyAV — no `ffmpeg` required), then run Agent 1 directly:
```powershell
python -m utils.video_manager "https://www.youtube.com/watch?v=Gjnup-PuquQ" -o "data/videos/docker_100s_audio.mp4"
python -c "import json; from agents.segmentation_agent import segment_video_coarse; res = segment_video_coarse(video_path='data/videos/docker_100s_audio.mp4', user_query='Find only the hands-on terminal commands, Dockerfile setup, and live coding demonstrations. Ignore conceptual slides and intros.', focus='practical_demos', video_id='docker'); print(json.dumps(res, indent=2))"
```

