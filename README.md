# Agentic AI System for Intelligent Video Summarization

Phase 1 testing workbench comparing a **Monolithic Video-Language Model (`Qwen/Qwen2.5-VL-7B-Instruct`)** against a planned **5-Agent Collaborative Pipeline** on long-form educational videos (FreeCodeCamp tutorials across `Short` 5–10m, `Medium` 15–25m, and `Long` 35–60m tiers).

## Features (Phase 1)
- **Video Library & Add Video Manager** ([utils/video_manager.py](utils/video_manager.py), [data/videos_registry.json](data/videos_registry.json)):
  - Persistent JSON registry pre-seeded with 12 FreeCodeCamp tutorial entries across `Short`, `Medium`, and `Long` tiers.
  - Upload `.mp4` files (saved to `data/videos/`), register existing local `.mp4` paths with optional Ground-Truth JSON, or fetch metadata/chapters from YouTube URLs via `yt-dlp`.
- **Interactive Video Player & Timestamp Seeking** ([app.py](app.py)):
  - Built-in `st.video` player with clickable `▶ MM:SS` event cards that jump directly to each predicted or ground-truth timestamp.
- **Monolithic `Qwen2.5-VL-7B-Instruct` Baseline** ([models/qwen_baseline.py](models/qwen_baseline.py)):
  - Includes `fps` list unwrapping for `transformers` validation and `cap_pixels_per_frame=True` with configurable `max_pixels` (`224x224` default) for 16 GB T4 GPUs.
  - Automatically switches to **Mock / Offline JSON Mode** when no CUDA GPU is detected, reading/writing `results/baseline_<video_id>.json` using the standardized output contract.

## Project Structure
```text
.
├── app.py                        # Streamlit Phase 1 workbench UI
├── models/
│   └── qwen_baseline.py          # Qwen2.5-VL-7B monolithic baseline + offline mock mode
├── utils/
│   └── video_manager.py          # Registry, local .mp4 upload, and yt-dlp metadata helper
├── data/
│   ├── videos_registry.json      # Persistent video library metadata
│   └── videos/                   # Local .mp4 files (gitignored)
├── results/                      # Cached/generated evaluation JSONs (gitignored)
├── tests/
│   └── test_phase1.py            # Unit tests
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

