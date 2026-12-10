"""Agentic Video Summarization Workbench — Monochrome Multi-Page Streamlit UI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if Path.cwd() != BASE_DIR:
    os.chdir(BASE_DIR)
(BASE_DIR / "data" / "videos").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "results").mkdir(parents=True, exist_ok=True)

from agents.event_recognition_agent import recognize_fine_events
from agents.schemas import VALID_FOCUSES
from agents.segmentation_agent import segment_video_coarse
from models.qwen_baseline import (
    DEFAULT_RESULTS_DIR,
    evaluate_monolithic_video,
    get_runtime_device_info,
)
from utils.video_manager import (
    VALID_TIERS,
    delete_video,
    download_youtube_video,
    fetch_youtube_metadata,
    format_timestamp,
    infer_tier_from_duration,
    load_registry,
    normalize_events,
    register_local_video,
    save_registry,
    save_uploaded_video,
    update_video,
)

st.set_page_config(
    page_title="Agentic Summarization",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_OPTIONS = (
    "Full Agentic Pipeline (Agent 1 -> Agent 2)",
    "Agent 2: Fine Pass (Qwen2.5-VL-7B)",
    "Agent 1: Coarse Segmentation",
    "Monolithic Baseline (Qwen2.5-VL-7B)",
)

PIXEL_CHOICES = {
    "224 x 224 (T4 Safe)": 224 * 224,
    "256 x 256": 256 * 256,
    "336 x 336": 336 * 336,
}

FINE_PIXEL_CHOICES = {
    "336 x 336 (Default)": 336 * 336,
    "448 x 448 (High Detail)": 448 * 448,
    "256 x 256 (Fast)": 256 * 256,
}


def _default_settings(cuda_available: bool) -> dict[str, Any]:
    return {
        "max_frames": 64,
        "pixel_label": "224 x 224 (T4 Safe)",
        "max_pixels": PIXEL_CHOICES["224 x 224 (T4 Safe)"],
        "force_mock": not cuda_available,
        "load_in_4bit": os.environ.get("QWEN_LOAD_IN_4BIT", "0") == "1",
        "agent1_focus": VALID_FOCUSES[0],
        "agent1_fps": 1.0,
        "agent1_min_conf": 0.30,
        "agent2_fps": 2.0,
        "agent2_max_frames": 16,
        "agent2_pad": 4.0,
        "agent2_pixel_label": "336 x 336 (Default)",
        "agent2_max_pixels": FINE_PIXEL_CHOICES["336 x 336 (Default)"],
    }


def _init_session_state(cuda_available: bool) -> None:
    defaults: dict[str, Any] = {
        "current_page": "Analyze",
        "theme_mode": "Dark",
        "seek_time": 0,
        "selected_video_id": None,
        "selected_model_pipeline": MODEL_OPTIONS[0],
        "results_by_video": {},
        "agent1_by_video": {},
        "agent2_by_video": {},
        "yt_preview": None,
        "settings": _default_settings(cuda_available),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _inject_monochrome_css() -> None:
    is_dark = st.session_state.get("theme_mode", "Dark") == "Dark"
    if is_dark:
        palette = {
            "bg_main": "#0a0a0a",
            "bg_sidebar": "#111111",
            "bg_card": "#141414",
            "bg_elevated": "#1c1c1c",
            "border_subtle": "#2a2a2a",
            "border_strong": "#444444",
            "text_primary": "#f5f5f5",
            "text_secondary": "#a3a3a3",
            "text_muted": "#737373",
            "btn_primary_bg": "#f5f5f5",
            "btn_primary_hover": "#e0e0e0",
            "btn_primary_text": "#0a0a0a",
            "btn_secondary_bg": "#181818",
            "btn_secondary_hover": "#242424",
            "btn_secondary_text": "#f5f5f5",
        }
    else:
        palette = {
            "bg_main": "#fafafa",
            "bg_sidebar": "#f2f2f2",
            "bg_card": "#ffffff",
            "bg_elevated": "#f4f4f5",
            "border_subtle": "#e4e4e7",
            "border_strong": "#a1a1aa",
            "text_primary": "#09090b",
            "text_secondary": "#52525b",
            "text_muted": "#71717a",
            "btn_primary_bg": "#09090b",
            "btn_primary_hover": "#27272a",
            "btn_primary_text": "#fafafa",
            "btn_secondary_bg": "#ffffff",
            "btn_secondary_hover": "#f4f4f5",
            "btn_secondary_text": "#09090b",
        }

    st.markdown(
        f"""
        <style>
        :root {{
            --bg-main: {palette["bg_main"]};
            --bg-sidebar: {palette["bg_sidebar"]};
            --bg-card: {palette["bg_card"]};
            --bg-elevated: {palette["bg_elevated"]};
            --border-subtle: {palette["border_subtle"]};
            --border-strong: {palette["border_strong"]};
            --text-primary: {palette["text_primary"]};
            --text-secondary: {palette["text_secondary"]};
            --text-muted: {palette["text_muted"]};
            --btn-primary-bg: {palette["btn_primary_bg"]};
            --btn-primary-hover: {palette["btn_primary_hover"]};
            --btn-primary-text: {palette["btn_primary_text"]};
            --btn-secondary-bg: {palette["btn_secondary_bg"]};
            --btn-secondary-hover: {palette["btn_secondary_hover"]};
            --btn-secondary-text: {palette["btn_secondary_text"]};
        }}

        .stApp {{
            background-color: var(--bg-main);
            color: var(--text-primary);
        }}

        /* Keep Streamlit top toolbar transparent and give content enough top clearance */
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .block-container {{
            padding-top: 3.5rem !important;
            padding-bottom: 2rem;
        }}

        /* Compact, sleek sidebar */
        section[data-testid="stSidebar"] {{
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
            min-width: 210px !important;
            max-width: 225px !important;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding: 1.25rem 0.9rem 1rem 0.9rem;
        }}

        /* Typography & labels (do not override button internals) */
        div[data-testid="stMarkdownContainer"] h1,
        div[data-testid="stMarkdownContainer"] h2,
        div[data-testid="stMarkdownContainer"] h3,
        div[data-testid="stMarkdownContainer"] h4,
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li,
        div[data-testid="stWidgetLabel"] label,
        div[data-testid="stWidgetLabel"] p {{
            color: var(--text-primary);
        }}
        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] p {{
            color: var(--text-secondary) !important;
        }}

        /* Brand & sidebar status */
        .mlci-brand {{
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--text-primary);
            margin-bottom: 0.15rem;
        }}
        .mlci-subbrand {{
            font-size: 0.72rem;
            color: var(--text-muted);
            letter-spacing: 0.04em;
            margin-bottom: 1rem;
        }}
        .mlci-nav-label {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-muted);
            margin: 0.75rem 0 0.45rem 0;
        }}
        .mlci-status-pill {{
            font-size: 0.72rem;
            padding: 0.45rem 0.6rem;
            border-radius: 6px;
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle);
            color: var(--text-secondary);
            line-height: 1.35;
        }}
        .mlci-status-pill strong {{
            color: var(--text-primary);
        }}

        /* Page header */
        .mlci-page-title {{
            font-size: 1.45rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            margin: 0 0 0.2rem 0;
        }}
        .mlci-page-desc {{
            font-size: 0.85rem;
            color: var(--text-secondary);
            margin: 0 0 1.25rem 0;
        }}

        /* Buttons — explicit text color on child elements so markdown <p> never clashes */
        .stButton > button,
        .stDownloadButton > button {{
            border-radius: 6px;
            border: 1px solid var(--border-subtle);
            background-color: var(--btn-secondary-bg);
            color: var(--btn-secondary-text);
            font-size: 0.84rem;
            font-weight: 500;
            padding: 0.45rem 0.85rem;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .stButton > button *,
        .stDownloadButton > button * {{
            color: var(--btn-secondary-text) !important;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            background-color: var(--btn-secondary-hover);
            border-color: var(--border-strong);
        }}
        .stButton > button[kind="primary"] {{
            background-color: var(--btn-primary-bg) !important;
            border-color: var(--btn-primary-bg) !important;
            color: var(--btn-primary-text) !important;
            font-weight: 600;
        }}
        .stButton > button[kind="primary"] * {{
            color: var(--btn-primary-text) !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: var(--btn-primary-hover) !important;
            border-color: var(--btn-primary-hover) !important;
        }}

        /* Inputs, textareas, selectboxes, popovers, file uploaders */
        input, textarea,
        div[data-baseweb="input"] > div,
        div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"] > div {{
            background-color: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            border-color: var(--border-subtle) !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input {{
            color: var(--text-primary) !important;
        }}
        div[data-baseweb="popover"],
        ul[data-baseweb="menu"] {{
            background-color: var(--bg-card) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-subtle) !important;
        }}
        ul[data-baseweb="menu"] li,
        ul[data-baseweb="menu"] li * {{
            color: var(--text-primary) !important;
        }}
        ul[data-baseweb="menu"] li:hover {{
            background-color: var(--bg-elevated) !important;
        }}
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: var(--bg-elevated) !important;
            border: 1px dashed var(--border-strong) !important;
            color: var(--text-secondary) !important;
        }}

        /* Containers & metrics */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle) !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stMetric"] {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 6px;
            padding: 0.65rem 0.8rem;
        }}
        div[data-testid="stMetricLabel"] {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.15rem;
            color: var(--text-primary);
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.25rem;
            border-bottom: 1px solid var(--border-subtle);
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: transparent;
            color: var(--text-secondary);
            font-size: 0.82rem;
            font-weight: 500;
            padding: 0.45rem 0.85rem;
            border-radius: 6px 6px 0 0;
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--text-primary) !important;
            border-bottom: 2px solid var(--text-primary) !important;
            background-color: var(--bg-card) !important;
        }}

        hr {{
            border-color: var(--border-subtle);
        }}

        /* Anchor the left video column while scrolling events on the right */
        div[data-testid="stHorizontalBlock"]:has(.mlci-anchored-video) > div[data-testid="stColumn"]:first-child {{
            position: sticky;
            top: 3.5rem;
            align-self: flex-start;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _load_cached_json(
    cache_dict: dict[str, Any],
    video_id: str,
    filename: str,
) -> dict[str, Any] | None:
    if video_id in cache_dict:
        return cache_dict[video_id]
    cached_path = Path(DEFAULT_RESULTS_DIR) / filename
    if cached_path.exists():
        try:
            with cached_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            cache_dict[video_id] = data
            return data
        except Exception:
            return None
    return None


def _parse_gt_inputs(gt_file: Any, gt_text: str) -> list[dict[str, Any]]:
    raw: Any = None
    if gt_file is not None:
        raw = json.loads(gt_file.getvalue().decode("utf-8"))
    elif gt_text.strip():
        raw = json.loads(gt_text.strip())
    return normalize_events(raw) if raw is not None else []


def _render_sidebar(device_info: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown('<div class="mlci-brand">Agentic Summarization</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="mlci-subbrand">Video Analysis Workbench</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mlci-nav-label">Navigation</div>', unsafe_allow_html=True)
        pages = [
            ("Analyze", "Prompt & Run"),
            ("Results", "Saved Results"),
            ("Videos", "Manage Videos"),
            ("Settings", "Settings"),
        ]
        for page_id, label in pages:
            is_active = st.session_state.current_page == page_id
            if st.button(
                label,
                key=f"nav_{page_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.session_state.current_page = page_id
                    st.rerun()

        st.divider()
        st.markdown('<div class="mlci-nav-label">Runtime</div>', unsafe_allow_html=True)
        cfg = st.session_state.settings
        if device_info["cuda_available"] and not cfg["force_mock"]:
            status_html = (
                f"<strong>CUDA Active</strong><br>"
                f"{device_info['device_name']}<br>"
                f"{device_info['vram_gb']} GB VRAM"
            )
        elif device_info["cuda_available"] and cfg["force_mock"]:
            status_html = (
                f"<strong>Mock / CPU Mode</strong><br>"
                f"GPU paused ({device_info['device_name']})"
            )
        else:
            status_html = "<strong>Offline / CPU Mode</strong><br>No CUDA GPU detected"

        st.markdown(
            f'<div class="mlci-status-pill">{status_html}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mlci-nav-label">Appearance</div>', unsafe_allow_html=True)
        is_dark = st.session_state.get("theme_mode", "Dark") == "Dark"
        toggle_label = "Light Mode" if is_dark else "Dark Mode"
        if st.button(toggle_label, key="btn_toggle_theme", use_container_width=True):
            st.session_state.theme_mode = "Light" if is_dark else "Dark"
            st.rerun()


def _render_event_cards(
    events: list[dict[str, Any]],
    video_id: str,
    prefix: str,
) -> None:
    if not events:
        st.info("No events available.")
        return
    for idx, ev in enumerate(events):
        start_sec = float(ev.get("start_sec", 0.0))
        end_sec = float(ev.get("end_sec", start_sec))
        summary = str(ev.get("summary", ""))
        with st.container(border=True):
            c_txt, c_btn = st.columns([4, 1])
            with c_txt:
                st.markdown(
                    f"**`{format_timestamp(start_sec)} - {format_timestamp(end_sec)}`** "
                    f"({start_sec:.0f}s - {end_sec:.0f}s)"
                )
                st.write(summary)
            with c_btn:
                if st.button(
                    f"Jump {format_timestamp(start_sec)}",
                    key=f"seek_{prefix}_{video_id}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.seek_time = int(start_sec)
                    st.rerun()


def _render_agent1_windows(
    windows: list[dict[str, Any]],
    video_id: str,
) -> None:
    if not windows:
        st.info("No candidate windows detected yet.")
        return
    for idx, win in enumerate(windows):
        start_sec = float(win.get("start_sec", 0.0))
        end_sec = float(win.get("end_sec", start_sec))
        kept = bool(win.get("keep_for_fine_pass", False))
        status_tag = "Shortlisted" if kept else "Filtered"
        with st.container(border=True):
            c_txt, c_btn = st.columns([4, 1])
            with c_txt:
                st.markdown(
                    f"**`{win.get('window_id', idx)}`** | "
                    f"`{format_timestamp(start_sec)} - {format_timestamp(end_sec)}` | "
                    f"`{win.get('brief_tag', 'general_segment')}` | `{status_tag}`"
                )
                st.caption(
                    f"Confidence: `{win.get('confidence', 0.0):.2f}` | "
                    f"Visual: `{win.get('visual_cue_score', 0.0):.2f}` | "
                    f"Speech: `{win.get('speech_cue_score', 0.0):.2f}`"
                )
                excerpt = str(win.get("transcript_excerpt", "")).strip()
                if excerpt:
                    st.write(excerpt)
            with c_btn:
                if st.button(
                    f"Jump {format_timestamp(start_sec)}",
                    key=f"seek_a1_{video_id}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.seek_time = int(start_sec)
                    st.rerun()


def _render_agent2_events(
    events: list[dict[str, Any]],
    video_id: str,
) -> None:
    if not events:
        st.info("No fine-grained events extracted yet.")
        return
    for idx, ev in enumerate(events):
        start_sec = float(ev.get("start_sec", 0.0))
        end_sec = float(ev.get("end_sec", start_sec))
        actions = ev.get("actions") or []
        objects = ev.get("key_objects_or_code") or []
        with st.container(border=True):
            c_txt, c_btn = st.columns([4, 1])
            with c_txt:
                st.markdown(
                    f"**`{ev.get('event_id', idx)}`** ({ev.get('source_window_id', '?')}) | "
                    f"`{format_timestamp(start_sec)} - {format_timestamp(end_sec)}` | "
                    f"`{ev.get('step_type', 'demonstration')}`"
                )
                st.markdown(f"**{ev.get('event_title', '')}**")
                if objects:
                    st.caption("Tools / Code: " + " | ".join(f"`{o}`" for o in objects))
                for act in actions:
                    st.markdown(f"- {act}")
                st.caption(
                    f"Confidence: `{ev.get('confidence', 0.0):.2f}` | "
                    f"Frames used: `{ev.get('frames_used', 0)}`"
                )
            with c_btn:
                if st.button(
                    f"Jump {format_timestamp(start_sec)}",
                    key=f"seek_a2_{video_id}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.seek_time = int(start_sec)
                    st.rerun()


def _render_analyze_page(videos: list[dict[str, Any]]) -> None:
    st.markdown('<div class="mlci-page-title">Prompt & Run</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mlci-page-desc">Select a video, write your analysis prompt, and choose which model or pipeline to execute.</div>',
        unsafe_allow_html=True,
    )

    if not videos:
        st.info("No videos registered. Open Manage Videos from the sidebar to add one.")
        return

    sel_col1, sel_col2 = st.columns([1, 2.5])
    with sel_col1:
        tier_filter = st.selectbox("Tier Filter", ["All", *VALID_TIERS], key="analyze_tier_filter")
    filtered = (
        videos
        if tier_filter == "All"
        else [v for v in videos if v.get("duration_tier") == tier_filter]
    )
    if not filtered:
        st.warning("No videos match this tier filter.")
        return

    id_list = [v["video_id"] for v in filtered]
    default_idx = (
        id_list.index(st.session_state.selected_video_id)
        if st.session_state.selected_video_id in id_list
        else 0
    )
    with sel_col2:
        chosen_id = st.selectbox(
            "Target Video",
            id_list,
            index=default_idx,
            format_func=lambda vid: next(
                f"[{v.get('duration_tier', '?')}] {v.get('title', vid)}"
                for v in filtered
                if v["video_id"] == vid
            ),
            key="analyze_video_select",
        )
    if chosen_id != st.session_state.selected_video_id:
        st.session_state.selected_video_id = chosen_id
        st.session_state.seek_time = 0

    selected = next(v for v in filtered if v["video_id"] == chosen_id)
    video_id = selected["video_id"]
    raw_path = selected.get("video_path", "")
    cfg = st.session_state.settings
    os.environ["QWEN_LOAD_IN_4BIT"] = "1" if cfg["load_in_4bit"] else "0"

    cached_result = _load_cached_json(
        st.session_state.results_by_video, video_id, f"baseline_{video_id}.json"
    )
    cached_agent1 = _load_cached_json(
        st.session_state.agent1_by_video, video_id, f"agent1_segments_{video_id}.json"
    )
    cached_agent2 = _load_cached_json(
        st.session_state.agent2_by_video, video_id, f"agent2_events_{video_id}.json"
    )

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    with col_left:
        st.markdown('<div class="mlci-anchored-video"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader(selected["title"])
            meta_cols = st.columns(3)
            meta_cols[0].metric("Video ID", video_id)
            meta_cols[1].metric("Tier", selected.get("duration_tier", "N/A"))
            dur = selected.get("duration_sec")
            meta_cols[2].metric("Duration", format_timestamp(dur) if dur else "Unknown")

            video_file = Path(raw_path) if raw_path else None
            if video_file and video_file.exists() and video_file.is_file():
                st.video(str(video_file), start_time=int(st.session_state.seek_time))
                st.caption(
                    f"Seek position: `{format_timestamp(st.session_state.seek_time)}` "
                    f"({int(st.session_state.seek_time)}s)"
                )
            else:
                st.info(
                    f"Local .mp4 not found at `{raw_path or 'N/A'}`. "
                    "Attach a local file in Manage Videos or use Mock / Offline mode in Settings."
                )

        with st.container(border=True):
            user_query = st.text_area(
                "Prompt / User Query",
                value=(
                    "Segment this tutorial into chronological events and "
                    "summarize the concrete steps, actions, and code shown."
                ),
                height=90,
                key=f"query_{video_id}",
            )

            model_choice = st.selectbox(
                "Model / Pipeline",
                MODEL_OPTIONS,
                index=MODEL_OPTIONS.index(st.session_state.selected_model_pipeline),
                key="ui_model_pipeline_select",
            )
            st.session_state.selected_model_pipeline = model_choice

            if st.button("Run Analysis", type="primary", use_container_width=True):
                try:
                    if model_choice == "Monolithic Baseline (Qwen2.5-VL-7B)":
                        with st.spinner("Running Monolithic Qwen2.5-VL-7B..."):
                            result = evaluate_monolithic_video(
                                video_path=raw_path,
                                user_query=user_query,
                                max_frames=int(cfg["max_frames"]),
                                max_pixels=int(cfg["max_pixels"]),
                                video_id=video_id,
                                force_mock=bool(cfg["force_mock"]),
                                duration_sec=selected.get("duration_sec"),
                                ground_truth_events=selected.get("ground_truth_events"),
                            )
                            st.session_state.results_by_video[video_id] = result
                            cached_result = result
                        st.success("Monolithic baseline complete.")

                    elif model_choice == "Agent 1: Coarse Segmentation":
                        with st.spinner("Running Agent 1 (coarse segmentation)..."):
                            a1_result = segment_video_coarse(
                                video_path=raw_path,
                                user_query=user_query,
                                focus=str(cfg["agent1_focus"]),
                                video_id=video_id,
                                duration_sec=selected.get("duration_sec"),
                                sample_fps=float(cfg["agent1_fps"]),
                                min_confidence=float(cfg["agent1_min_conf"]),
                                ground_truth_events=selected.get("ground_truth_events"),
                            )
                            st.session_state.agent1_by_video[video_id] = a1_result
                            cached_agent1 = a1_result
                        st.success("Agent 1 coarse segmentation complete.")

                    elif model_choice == "Agent 2: Fine Pass (Qwen2.5-VL-7B)":
                        with st.spinner("Running Agent 2 (fine pass with Qwen2.5-VL-7B)..."):
                            a1_input = cached_agent1
                            if a1_input is None:
                                a1_input = segment_video_coarse(
                                    video_path=raw_path,
                                    user_query=user_query,
                                    focus=str(cfg["agent1_focus"]),
                                    video_id=video_id,
                                    duration_sec=selected.get("duration_sec"),
                                    sample_fps=float(cfg["agent1_fps"]),
                                    min_confidence=float(cfg["agent1_min_conf"]),
                                    ground_truth_events=selected.get("ground_truth_events"),
                                )
                                st.session_state.agent1_by_video[video_id] = a1_input
                                cached_agent1 = a1_input

                            a2_result = recognize_fine_events(
                                agent1_result=a1_input,
                                video_path=raw_path,
                                video_id=video_id,
                                fine_fps=float(cfg["agent2_fps"]),
                                max_frames_per_window=int(cfg["agent2_max_frames"]),
                                max_pixels=int(cfg["agent2_max_pixels"]),
                                pad_sec=float(cfg["agent2_pad"]),
                                force_cpu_mode=bool(cfg["force_mock"]),
                                ground_truth_events=selected.get("ground_truth_events"),
                            )
                            st.session_state.agent2_by_video[video_id] = a2_result
                            cached_agent2 = a2_result
                        st.success("Agent 2 fine recognition complete.")

                    else:
                        with st.spinner("Running Full Agentic Pipeline (Agent 1 -> Agent 2)..."):
                            a1_result = segment_video_coarse(
                                video_path=raw_path,
                                user_query=user_query,
                                focus=str(cfg["agent1_focus"]),
                                video_id=video_id,
                                duration_sec=selected.get("duration_sec"),
                                sample_fps=float(cfg["agent1_fps"]),
                                min_confidence=float(cfg["agent1_min_conf"]),
                                ground_truth_events=selected.get("ground_truth_events"),
                            )
                            st.session_state.agent1_by_video[video_id] = a1_result
                            cached_agent1 = a1_result

                            a2_result = recognize_fine_events(
                                agent1_result=a1_result,
                                video_path=raw_path,
                                video_id=video_id,
                                fine_fps=float(cfg["agent2_fps"]),
                                max_frames_per_window=int(cfg["agent2_max_frames"]),
                                max_pixels=int(cfg["agent2_max_pixels"]),
                                pad_sec=float(cfg["agent2_pad"]),
                                force_cpu_mode=bool(cfg["force_mock"]),
                                ground_truth_events=selected.get("ground_truth_events"),
                            )
                            st.session_state.agent2_by_video[video_id] = a2_result
                            cached_agent2 = a2_result
                        st.success("Full Agentic Pipeline complete.")
                except Exception as exc:
                    st.error(f"Execution failed: {exc}")

    with col_right:
        st.subheader("Results & Evaluation")
        tab_a2, tab_a1, tab_pred, tab_gt, tab_json = st.tabs(
            [
                "Agent 2: Fine Events",
                "Agent 1: Coarse Windows",
                "Monolithic Output",
                "Ground Truth",
                "Raw JSON",
            ]
        )

        with tab_a2:
            if cached_agent2:
                a2_m1, a2_m2, a2_m3, a2_m4 = st.columns(4)
                a2_m1.metric("Fine Events", len(cached_agent2.get("events", [])))
                a2_m2.metric(
                    "Frames",
                    f"{cached_agent2.get('frames_inspected', 0)} / {cached_agent2.get('raw_frames_scanned', 0)}",
                )
                a2_m3.metric("Time", f"{cached_agent2.get('inference_time_sec', 0)} s")
                a2_m4.metric("Peak VRAM", f"{cached_agent2.get('peak_vram_gb', 0)} GB")
                st.caption(
                    f"Mode: `{cached_agent2.get('inference_mode', 'N/A')}` | "
                    f"Windows: `{cached_agent2.get('windows_inspected', 0)}` "
                    f"({cached_agent2.get('total_window_duration_sec', 0)} s)"
                )
                for warn_msg in cached_agent2.get("warnings", []):
                    st.warning(warn_msg)
                with st.container(height=540, border=False):
                    _render_agent2_events(cached_agent2.get("events", []), video_id)
                st.download_button(
                    label="Download Agent 2 JSON",
                    data=json.dumps(cached_agent2, indent=2, ensure_ascii=False),
                    file_name=f"agent2_events_{video_id}.json",
                    mime="application/json",
                )
            else:
                st.info("Run Agent 2 or Full Agentic Pipeline to view fine events.")

        with tab_a1:
            if cached_agent1:
                a1_m1, a1_m2, a1_m3 = st.columns(3)
                a1_m1.metric(
                    "Shortlisted",
                    f"{len(cached_agent1.get('shortlisted_windows', []))} / {cached_agent1.get('total_windows_detected', 0)}",
                )
                a1_m2.metric("Coarse Time", f"{cached_agent1.get('inference_time_sec', 0)} s")
                a1_m3.metric("Transcript", cached_agent1.get("transcript_source", "none"))
                st.caption(
                    f"Method: `{cached_agent1.get('method', 'N/A')}` | "
                    f"Focus: `{cached_agent1.get('focus', 'N/A')}`"
                )
                for warn_msg in cached_agent1.get("warnings", []):
                    st.warning(warn_msg)
                with st.container(height=540, border=False):
                    _render_agent1_windows(cached_agent1.get("all_windows", []), video_id)
                st.download_button(
                    label="Download Agent 1 JSON",
                    data=json.dumps(cached_agent1, indent=2, ensure_ascii=False),
                    file_name=f"agent1_segments_{video_id}.json",
                    mime="application/json",
                )
            else:
                st.info("Run Agent 1 to inspect candidate windows.")

        with tab_pred:
            if cached_result:
                m1, m2, m3 = st.columns(3)
                m1.metric("Time", f"{cached_result.get('inference_time_sec', 0)} s")
                m2.metric("Peak VRAM", f"{cached_result.get('peak_vram_gb', 0)} GB")
                m3.metric("Events", len(cached_result.get("events", [])))
                with st.container(height=540, border=False):
                    _render_event_cards(cached_result.get("events", []), video_id, "pred")
            else:
                st.info("Run Monolithic Baseline to generate predictions.")

        with tab_gt:
            with st.container(height=540, border=False):
                _render_event_cards(selected.get("ground_truth_events", []), video_id, "gt")

        with tab_json:
            json_payload = cached_agent2 or cached_result or cached_agent1
            if json_payload:
                json_str = json.dumps(json_payload, indent=2, ensure_ascii=False)
                with st.container(height=540, border=False):
                    st.code(json_str, language="json")
                st.download_button(
                    label="Download JSON",
                    data=json_str,
                    file_name=f"output_{video_id}.json",
                    mime="application/json",
                )
            else:
                st.info("No output JSON generated for this video yet.")


def _classify_result_file(path: Path, data: Any) -> dict[str, Any]:
    from datetime import datetime

    name = path.name
    if name.startswith("agent2_events_"):
        stage = "Agent 2 (Fine)"
        vid = name.removeprefix("agent2_events_").removesuffix(".json")
        count = len(data.get("events", [])) if isinstance(data, dict) else 0
    elif name.startswith("agent1_segments_"):
        stage = "Agent 1 (Coarse)"
        vid = name.removeprefix("agent1_segments_").removesuffix(".json")
        count = len(data.get("shortlisted_windows", [])) if isinstance(data, dict) else 0
    elif name.startswith("baseline_"):
        stage = "Monolithic"
        vid = name.removeprefix("baseline_").removesuffix(".json")
        count = len(data.get("events", [])) if isinstance(data, dict) else 0
    elif name.startswith("transcript_"):
        stage = "Transcript"
        vid = name.removeprefix("transcript_").removesuffix(".json")
        count = len(data.get("chunks", [])) if isinstance(data, dict) else 0
    else:
        stage = "Other"
        vid = str(data.get("video_id", path.stem)) if isinstance(data, dict) else path.stem
        count = 0

    if isinstance(data, dict) and data.get("video_id"):
        vid = str(data["video_id"])

    mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return {
        "file": name,
        "path": path,
        "stage": stage,
        "video_id": vid,
        "items": count,
        "time_sec": data.get("inference_time_sec", "-") if isinstance(data, dict) else "-",
        "vram_gb": data.get("peak_vram_gb", "-") if isinstance(data, dict) else "-",
        "mode": (
            data.get("inference_mode")
            or data.get("model_or_system")
            or data.get("method")
            or data.get("source")
            or "-"
        )
        if isinstance(data, dict)
        else "-",
        "modified": mtime,
        "data": data,
    }


def _open_saved_video_in_analyze(vid: str, videos: list[dict[str, Any]]) -> None:
    """Hydrate cached results for `vid`, auto-register if missing, and switch to Prompt & Run."""
    a1_data = _load_cached_json(st.session_state.agent1_by_video, vid, f"agent1_segments_{vid}.json")
    a2_data = _load_cached_json(st.session_state.agent2_by_video, vid, f"agent2_events_{vid}.json")
    base_data = _load_cached_json(st.session_state.results_by_video, vid, f"baseline_{vid}.json")

    if not any(v.get("video_id") == vid for v in videos):
        from datetime import datetime, timezone

        dur = None
        if isinstance(a1_data, dict) and a1_data.get("duration_sec"):
            dur = float(a1_data["duration_sec"])
        candidate_mp4 = Path("data/videos") / f"{vid}.mp4"
        vp = str(candidate_mp4.as_posix()) if candidate_mp4.exists() else ""
        videos.append(
            {
                "video_id": vid,
                "title": vid.replace("_", " ").title(),
                "duration_tier": infer_tier_from_duration(dur),
                "duration_sec": dur,
                "video_path": vp,
                "source_type": "imported_result",
                "youtube_url": "",
                "ground_truth_events": [],
                "added_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        save_registry(videos)

    saved_query = next(
        (
            d.get("user_query")
            for d in (a2_data, a1_data, base_data)
            if isinstance(d, dict) and d.get("user_query")
        ),
        None,
    )
    if saved_query:
        st.session_state[f"query_{vid}"] = str(saved_query)

    st.session_state.analyze_tier_filter = "All"
    st.session_state.analyze_video_select = vid
    st.session_state.selected_video_id = vid
    st.session_state.seek_time = 0
    st.session_state.current_page = "Analyze"


def _render_results_page(videos: list[dict[str, Any]]) -> None:
    st.markdown('<div class="mlci-page-title">Saved Results</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mlci-page-desc">Browse, inspect, import, or reopen saved outputs from previous runs in results/.</div>',
        unsafe_allow_html=True,
    )

    results_dir = Path(DEFAULT_RESULTS_DIR)
    with st.expander("Import Saved Result JSON(s)", expanded=False):
        uploaded_jsons = st.file_uploader(
            "Upload agent1_segments_*.json, agent2_events_*.json, or baseline_*.json",
            type=["json"],
            accept_multiple_files=True,
            key="import_result_jsons",
        )
        if uploaded_jsons and st.button("Import to results/", type="primary", key="btn_import_results"):
            results_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_jsons:
                dest = results_dir / Path(uf.name).name
                dest.write_bytes(uf.getvalue())
            st.success(f"Imported {len(uploaded_jsons)} file(s) into `results/`.")
            st.rerun()

    json_files = sorted(
        results_dir.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not json_files:
        st.info("No saved result files found in `results/` yet.")
        return

    entries: list[dict[str, Any]] = []
    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        entries.append(_classify_result_file(jf, payload))

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        stage_opts = ["All", "Agent 2 (Fine)", "Agent 1 (Coarse)", "Monolithic", "Transcript", "Other"]
        stage_filter = st.selectbox("Filter by Stage", stage_opts, key="res_stage_filter")
    with f_col2:
        vid_opts = ["All", *sorted({e["video_id"] for e in entries})]
        vid_filter = st.selectbox("Filter by Video ID", vid_opts, key="res_vid_filter")

    filtered = [
        e
        for e in entries
        if (stage_filter == "All" or e["stage"] == stage_filter)
        and (vid_filter == "All" or e["video_id"] == vid_filter)
    ]

    if not filtered:
        st.warning("No saved results match the selected filters.")
        return

    st.dataframe(
        [
            {
                "File": e["file"],
                "Stage": e["stage"],
                "Video ID": e["video_id"],
                "Items": e["items"],
                "Time (s)": e["time_sec"],
                "VRAM (GB)": e["vram_gb"],
                "Mode / Model": e["mode"],
                "Modified": e["modified"],
            }
            for e in filtered
        ],
        use_container_width=True,
        hide_index=True,
    )

    chosen_file = st.selectbox(
        "Inspect Saved Result",
        [e["file"] for e in filtered],
        key="res_inspect_select",
    )
    record = next(e for e in filtered if e["file"] == chosen_file)
    data = record["data"]
    vid = record["video_id"]
    act_col1, act_col2, act_col3 = st.columns(3)
    with act_col1:
        if st.button("Open Video in Prompt & Run", type="primary", use_container_width=True):
            _open_saved_video_in_analyze(vid, videos)
            st.rerun()
    with act_col2:
        json_str = json.dumps(data, indent=2, ensure_ascii=False)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name=record["file"],
            mime="application/json",
            use_container_width=True,
        )
    with act_col3:
        if st.button("Delete Result File", use_container_width=True, key=f"del_res_{record['file']}"):
            record["path"].unlink(missing_ok=True)
            st.success(f"Deleted `{record['file']}`.")
            st.rerun()

    with st.container(height=540, border=True):
        if record["stage"] == "Agent 2 (Fine)" and isinstance(data, dict):
            _render_agent2_events(data.get("events", []), vid)
        elif record["stage"] == "Agent 1 (Coarse)" and isinstance(data, dict):
            _render_agent1_windows(data.get("all_windows", []), vid)
        elif record["stage"] == "Monolithic" and isinstance(data, dict):
            _render_event_cards(data.get("events", []), vid, "saved_mono")
        else:
            st.code(json.dumps(data, indent=2, ensure_ascii=False), language="json")


def _render_videos_page(videos: list[dict[str, Any]]) -> None:
    st.markdown('<div class="mlci-page-title">Manage Videos</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mlci-page-desc">Add, edit, or delete videos in the persistent library registry.</div>',
        unsafe_allow_html=True,
    )

    tab_lib, tab_add, tab_edit, tab_delete = st.tabs(
        ["Library", "Add Video", "Edit Video", "Delete Video"]
    )

    with tab_lib:
        if not videos:
            st.info("Video library is empty.")
        else:
            rows = []
            for v in videos:
                vp = v.get("video_path", "")
                exists = bool(vp and Path(vp).exists())
                dur = v.get("duration_sec")
                rows.append(
                    {
                        "ID": v.get("video_id", ""),
                        "Title": v.get("title", ""),
                        "Tier": v.get("duration_tier", ""),
                        "Duration": format_timestamp(dur) if dur else "-",
                        "Source": v.get("source_type", ""),
                        "Local File": "Available" if exists else "Missing",
                        "GT Events": len(v.get("ground_truth_events", [])),
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)

    with tab_add:
        sub_local, sub_yt = st.tabs(["Local File / Upload", "YouTube URL"])
        with sub_local:
            mode = st.radio(
                "Source",
                ["Upload .mp4 file", "Existing local .mp4 path"],
                horizontal=True,
                key="add_local_mode",
            )
            col_a, col_b, col_c = st.columns([2, 1, 1])
            with col_a:
                title = st.text_input(
                    "Title",
                    placeholder="e.g., Python Decorators Deep Dive",
                    key="local_title",
                )
            with col_b:
                tier = st.selectbox("Duration Tier", VALID_TIERS, key="local_tier")
            with col_c:
                duration_min = st.number_input(
                    "Duration (min)",
                    min_value=0.0,
                    max_value=240.0,
                    value=0.0,
                    step=1.0,
                    key="local_duration_min",
                )

            uploaded_mp4 = None
            local_path_str = ""
            if mode == "Upload .mp4 file":
                uploaded_mp4 = st.file_uploader(
                    "Upload .mp4 (saved to data/videos/)",
                    type=["mp4"],
                    key="local_mp4_upload",
                )
            else:
                local_path_str = st.text_input(
                    "Local .mp4 path",
                    placeholder="data/videos/my_tutorial.mp4",
                    key="local_mp4_path",
                )

            gt_col1, gt_col2 = st.columns(2)
            with gt_col1:
                gt_file = st.file_uploader(
                    "Ground-Truth JSON file (optional)",
                    type=["json"],
                    key="local_gt_file",
                )
            with gt_col2:
                gt_text = st.text_area(
                    "Or paste Ground-Truth JSON",
                    height=90,
                    placeholder='[{"start_sec": 0, "end_sec": 120, "summary": "..."}]',
                    key="local_gt_text",
                )

            if st.button("Add Video", type="primary", key="btn_save_local"):
                if not title.strip():
                    st.error("Please enter a video title.")
                elif mode == "Upload .mp4 file" and uploaded_mp4 is None:
                    st.error("Please upload an .mp4 file.")
                elif mode == "Existing local .mp4 path" and not local_path_str.strip():
                    st.error("Please provide a local .mp4 file path.")
                else:
                    try:
                        gt_events = _parse_gt_inputs(gt_file, gt_text)
                        saved_path = (
                            save_uploaded_video(uploaded_mp4)
                            if uploaded_mp4 is not None
                            else Path(local_path_str.strip())
                        )
                        entry = register_local_video(
                            title=title,
                            duration_tier=tier,
                            video_path=saved_path,
                            duration_sec=(duration_min * 60.0) if duration_min > 0 else None,
                            ground_truth_events=gt_events,
                            source_type="local_upload" if uploaded_mp4 else "local_path",
                        )
                        st.session_state.selected_video_id = entry["video_id"]
                        st.session_state.seek_time = 0
                        st.success(f"Added `{entry['video_id']}`.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to register video: {exc}")

        with sub_yt:
            yt_url = st.text_input(
                "YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
                key="yt_url_input",
            )
            if st.button("Fetch Metadata", key="btn_fetch_yt"):
                with st.spinner("Fetching metadata via yt-dlp..."):
                    st.session_state.yt_preview = fetch_youtube_metadata(yt_url)

            preview = st.session_state.yt_preview
            if isinstance(preview, dict):
                if not preview.get("ok"):
                    st.warning(preview.get("error", "Unknown yt-dlp error."))
                else:
                    st.success(
                        f"Fetched: {preview['title']} | Tier: {preview['duration_tier']} | "
                        f"Chapters: {len(preview.get('ground_truth_events', []))}"
                    )
                    yt_title = st.text_input("Title", value=preview["title"], key="yt_confirm_title")
                    yt_c1, yt_c2 = st.columns(2)
                    with yt_c1:
                        tier_idx = VALID_TIERS.index(preview["duration_tier"])
                        yt_tier = st.selectbox(
                            "Duration Tier", VALID_TIERS, index=tier_idx, key="yt_confirm_tier"
                        )
                    with yt_c2:
                        yt_download_mp4 = st.checkbox(
                            "Download .mp4 to data/videos/ (480p)",
                            value=True,
                            key="yt_download_chk",
                        )
                    yt_local_path = ""
                    if not yt_download_mp4:
                        yt_local_path = st.text_input(
                            "Optional local .mp4 path",
                            placeholder="data/videos/yt_video.mp4",
                            key="yt_local_path",
                        )

                    if st.button("Save YouTube Video", type="primary", key="btn_save_yt"):
                        try:
                            dest_path = yt_local_path.strip()
                            if yt_download_mp4:
                                safe_name = "".join(
                                    c if c.isalnum() or c in "-_" else "_"
                                    for c in yt_title.lower()
                                ).strip("_")[:32] or "yt_video"
                                target_mp4 = Path("data/videos") / f"{safe_name}.mp4"
                                with st.spinner("Downloading YouTube video..."):
                                    download_youtube_video(
                                        preview.get("webpage_url", yt_url),
                                        target_mp4,
                                        max_height=480,
                                    )
                                dest_path = str(target_mp4)

                            entry = register_local_video(
                                title=yt_title,
                                duration_tier=yt_tier,
                                video_path=dest_path,
                                duration_sec=preview.get("duration_sec"),
                                ground_truth_events=preview.get("ground_truth_events", []),
                                source_type="youtube",
                                youtube_url=preview.get("webpage_url", yt_url),
                            )
                            st.session_state.selected_video_id = entry["video_id"]
                            st.session_state.seek_time = 0
                            st.session_state.yt_preview = None
                            st.success(f"Added `{entry['video_id']}`.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not save YouTube entry: {exc}")

    with tab_edit:
        if not videos:
            st.info("No videos available to edit.")
        else:
            edit_ids = [v["video_id"] for v in videos]
            edit_id = st.selectbox(
                "Select Video to Edit",
                edit_ids,
                format_func=lambda vid: next(
                    f"[{v.get('duration_tier', '?')}] {v.get('title', vid)} ({vid})"
                    for v in videos
                    if v["video_id"] == vid
                ),
                key="edit_video_select",
            )
            target = next(v for v in videos if v["video_id"] == edit_id)

            e_col1, e_col2, e_col3 = st.columns([2, 1, 1])
            with e_col1:
                new_title = st.text_input("Title", value=target.get("title", ""), key=f"edit_title_{edit_id}")
            with e_col2:
                curr_tier = target.get("duration_tier", "Short")
                tier_i = VALID_TIERS.index(curr_tier) if curr_tier in VALID_TIERS else 0
                new_tier = st.selectbox("Duration Tier", VALID_TIERS, index=tier_i, key=f"edit_tier_{edit_id}")
            with e_col3:
                curr_dur = float(target.get("duration_sec") or 0.0)
                new_dur = st.number_input(
                    "Duration (sec)",
                    min_value=0.0,
                    max_value=36000.0,
                    value=curr_dur,
                    step=10.0,
                    key=f"edit_dur_{edit_id}",
                )

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                new_path = st.text_input(
                    "Local .mp4 Path",
                    value=target.get("video_path", ""),
                    key=f"edit_path_{edit_id}",
                )
            with p_col2:
                new_yt = st.text_input(
                    "YouTube URL",
                    value=target.get("youtube_url", ""),
                    key=f"edit_yt_{edit_id}",
                )

            gt_json_default = json.dumps(target.get("ground_truth_events", []), indent=2)
            new_gt_text = st.text_area(
                "Ground-Truth Events JSON",
                value=gt_json_default,
                height=160,
                key=f"edit_gt_{edit_id}",
            )

            if st.button("Save Changes", type="primary", key=f"btn_save_edit_{edit_id}"):
                try:
                    parsed_gt = json.loads(new_gt_text.strip() or "[]")
                    update_video(
                        video_id=edit_id,
                        title=new_title,
                        duration_tier=new_tier,
                        duration_sec=new_dur,
                        video_path=new_path,
                        youtube_url=new_yt,
                        ground_truth_events=parsed_gt,
                    )
                    st.success(f"Updated `{edit_id}`.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to update video: {exc}")

    with tab_delete:
        if not videos:
            st.info("No videos available to delete.")
        else:
            del_ids = [v["video_id"] for v in videos]
            del_id = st.selectbox(
                "Select Video to Delete",
                del_ids,
                format_func=lambda vid: next(
                    f"[{v.get('duration_tier', '?')}] {v.get('title', vid)} ({vid})"
                    for v in videos
                    if v["video_id"] == vid
                ),
                key="delete_video_select",
            )
            del_file = st.checkbox(
                "Also delete local .mp4 file in data/videos/",
                value=False,
                key="delete_local_file_chk",
            )
            if st.button("Delete Video", type="primary", key="btn_delete_video"):
                if delete_video(del_id, delete_local_file=del_file):
                    st.session_state.results_by_video.pop(del_id, None)
                    st.session_state.agent1_by_video.pop(del_id, None)
                    st.session_state.agent2_by_video.pop(del_id, None)
                    if st.session_state.selected_video_id == del_id:
                        st.session_state.selected_video_id = None
                    st.session_state.seek_time = 0
                    st.success(f"Deleted `{del_id}`.")
                    st.rerun()


def _render_settings_page(device_info: dict[str, Any]) -> None:
    st.markdown('<div class="mlci-page-title">Settings</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mlci-page-desc">Configure runtime hardware, Qwen2.5-VL-7B parameters, and agent thresholds.</div>',
        unsafe_allow_html=True,
    )

    cfg = st.session_state.settings

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Runtime & Hardware")
            if device_info["cuda_available"]:
                st.caption(
                    f"Detected GPU: `{device_info['device_name']}` ({device_info['vram_gb']} GB VRAM)"
                )
            else:
                st.caption("No CUDA GPU detected on this host.")

            cfg["force_mock"] = st.checkbox(
                "Force Mock / Offline JSON Mode",
                value=bool(cfg["force_mock"]),
                key="ui_set_force_mock",
            )
            cfg["load_in_4bit"] = st.checkbox(
                "Load Qwen2.5-VL-7B in 4-bit (bitsandbytes)",
                value=bool(cfg["load_in_4bit"]),
                key="ui_set_4bit",
            )
            os.environ["QWEN_LOAD_IN_4BIT"] = "1" if cfg["load_in_4bit"] else "0"

        with st.container(border=True):
            st.subheader("Monolithic Qwen2.5-VL-7B")
            cfg["max_frames"] = st.slider(
                "Max Frames",
                min_value=16,
                max_value=128,
                value=int(cfg["max_frames"]),
                step=8,
                key="ui_set_max_frames",
            )
            pixel_keys = list(PIXEL_CHOICES.keys())
            p_idx = pixel_keys.index(cfg["pixel_label"]) if cfg["pixel_label"] in pixel_keys else 0
            p_label = st.selectbox(
                "Max Pixels per Frame",
                pixel_keys,
                index=p_idx,
                key="ui_set_pixel_label",
            )
            cfg["pixel_label"] = p_label
            cfg["max_pixels"] = PIXEL_CHOICES[p_label]

    with c2:
        with st.container(border=True):
            st.subheader("Agent 1: Coarse Segmentation")
            focus_idx = (
                VALID_FOCUSES.index(cfg["agent1_focus"])
                if cfg["agent1_focus"] in VALID_FOCUSES
                else 0
            )
            cfg["agent1_focus"] = st.selectbox(
                "Target Focus",
                VALID_FOCUSES,
                index=focus_idx,
                key="ui_set_a1_focus",
            )
            cfg["agent1_fps"] = st.slider(
                "Coarse Sample FPS",
                min_value=0.5,
                max_value=2.0,
                value=float(cfg["agent1_fps"]),
                step=0.5,
                key="ui_set_a1_fps",
            )
            cfg["agent1_min_conf"] = st.slider(
                "Min Window Confidence",
                min_value=0.10,
                max_value=0.80,
                value=float(cfg["agent1_min_conf"]),
                step=0.05,
                key="ui_set_a1_conf",
            )

        with st.container(border=True):
            st.subheader("Agent 2: Fine Recognition")
            cfg["agent2_fps"] = st.slider(
                "Fine Sample FPS",
                min_value=1.0,
                max_value=4.0,
                value=float(cfg["agent2_fps"]),
                step=0.5,
                key="ui_set_a2_fps",
            )
            cfg["agent2_max_frames"] = st.slider(
                "Max Keyframes / Window",
                min_value=8,
                max_value=32,
                value=int(cfg["agent2_max_frames"]),
                step=4,
                key="ui_set_a2_frames",
            )
            cfg["agent2_pad"] = st.slider(
                "Boundary Padding (sec)",
                min_value=0.0,
                max_value=8.0,
                value=float(cfg["agent2_pad"]),
                step=1.0,
                key="ui_set_a2_pad",
            )
            fine_keys = list(FINE_PIXEL_CHOICES.keys())
            fp_idx = (
                fine_keys.index(cfg["agent2_pixel_label"])
                if cfg["agent2_pixel_label"] in fine_keys
                else 0
            )
            fp_label = st.selectbox(
                "Fine Pixels per Frame",
                fine_keys,
                index=fp_idx,
                key="ui_set_a2_pixels",
            )
            cfg["agent2_pixel_label"] = fp_label
            cfg["agent2_max_pixels"] = FINE_PIXEL_CHOICES[fp_label]

    if st.button("Reset to Defaults", key="btn_reset_settings"):
        st.session_state.settings = _default_settings(device_info["cuda_available"])
        st.success("Settings restored to defaults.")
        st.rerun()


def main() -> None:
    device_info = get_runtime_device_info()
    _init_session_state(device_info["cuda_available"])
    _inject_monochrome_css()
    _render_sidebar(device_info)

    videos = load_registry()
    page = st.session_state.current_page

    if page == "Analyze":
        _render_analyze_page(videos)
    elif page == "Results":
        _render_results_page(videos)
    elif page == "Videos":
        _render_videos_page(videos)
    else:
        _render_settings_page(device_info)


if __name__ == "__main__":
    main()
