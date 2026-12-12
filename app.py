"""Phase 1 Workbench: Monolithic Qwen2.5-VL-7B Video Summarization & Library Manager."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from agents.event_recognition_agent import recognize_fine_events
from agents.schemas import VALID_DETAIL_LEVELS, VALID_FOCUSES, VALID_OUTPUT_FORMATS
from agents.segmentation_agent import segment_video_coarse
from agents.synthesis_agent import run_3agent_pipeline, synthesize_and_verify
from models.model_manager import get_model_manager, preload_vlm
from models.qwen_baseline import (
    DEFAULT_RESULTS_DIR,
    evaluate_monolithic_video,
    get_runtime_device_info,
)
from utils.video_manager import (
    VALID_TIERS,
    delete_video,
    fetch_youtube_metadata,
    format_timestamp,
    normalize_events,
    register_local_video,
    save_uploaded_video,
    load_registry,
)

st.set_page_config(
    page_title="Agentic Video Summarization Workbench",
    page_icon="🎬",
    layout="wide",
)


def _init_session_state() -> None:
    if "seek_time" not in st.session_state:
        st.session_state.seek_time = 0
    if "selected_video_id" not in st.session_state:
        st.session_state.selected_video_id = None
    if "results_by_video" not in st.session_state:
        st.session_state.results_by_video = {}
    if "agent1_by_video" not in st.session_state:
        st.session_state.agent1_by_video = {}
    if "agent2_by_video" not in st.session_state:
        st.session_state.agent2_by_video = {}
    if "agent3_by_video" not in st.session_state:
        st.session_state.agent3_by_video = {}
    if "yt_preview" not in st.session_state:
        st.session_state.yt_preview = None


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


def _render_add_video_drawer() -> None:
    with st.expander("➕ Add Video to Library", expanded=False):
        tab_local, tab_yt = st.tabs(
            ["📁 Local File Upload / Path", "📺 YouTube URL Ingest"]
        )

        with tab_local:
            mode = st.radio(
                "Source",
                ["Upload .mp4 file", "Point to existing local .mp4 path"],
                horizontal=True,
                key="add_local_mode",
            )
            col_a, col_b, col_c = st.columns([2, 1, 1])
            with col_a:
                title = st.text_input(
                    "Video Title",
                    placeholder="e.g., Python Decorators Deep Dive",
                    key="local_title",
                )
            with col_b:
                tier = st.selectbox("Duration Tier", VALID_TIERS, key="local_tier")
            with col_c:
                duration_min = st.number_input(
                    "Duration (min, optional)",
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
                    "Upload .mp4 video (saved to data/videos/)",
                    type=["mp4"],
                    key="local_mp4_upload",
                )
            else:
                local_path_str = st.text_input(
                    "Existing local .mp4 path",
                    placeholder="data/videos/my_tutorial.mp4",
                    key="local_mp4_path",
                )

            gt_col1, gt_col2 = st.columns(2)
            with gt_col1:
                gt_file = st.file_uploader(
                    "Optional Ground-Truth JSON file",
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

            if st.button("Save Video to Registry", type="primary", key="btn_save_local"):
                if not title.strip():
                    st.error("Please enter a video title.")
                elif mode == "Upload .mp4 file" and uploaded_mp4 is None:
                    st.error("Please upload an .mp4 file.")
                elif mode == "Point to existing local .mp4 path" and not local_path_str.strip():
                    st.error("Please provide a local .mp4 file path.")
                else:
                    try:
                        gt_events = _parse_gt_inputs(gt_file, gt_text)
                        if uploaded_mp4 is not None:
                            saved_path = save_uploaded_video(uploaded_mp4)
                        else:
                            saved_path = Path(local_path_str.strip())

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
                        st.success(f"Registered `{entry['video_id']}` ({entry['title']}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to register video: {exc}")

        with tab_yt:
            yt_url = st.text_input(
                "YouTube URL (FreeCodeCamp or tutorial)",
                placeholder="https://www.youtube.com/watch?v=...",
                key="yt_url_input",
            )
            if st.button("Fetch Metadata & Chapters", key="btn_fetch_yt"):
                with st.spinner("Fetching metadata via yt-dlp..."):
                    st.session_state.yt_preview = fetch_youtube_metadata(yt_url)

            preview = st.session_state.yt_preview
            if isinstance(preview, dict):
                if not preview.get("ok"):
                    st.warning(preview.get("error", "Unknown yt-dlp error."))
                else:
                    st.success(
                        f"Fetched: **{preview['title']}** "
                        f"(Tier: `{preview['duration_tier']}`, "
                        f"Chapters: {len(preview.get('ground_truth_events', []))})"
                    )
                    yt_title = st.text_input(
                        "Title", value=preview["title"], key="yt_confirm_title"
                    )
                    yt_c1, yt_c2 = st.columns(2)
                    with yt_c1:
                        tier_idx = VALID_TIERS.index(preview["duration_tier"])
                        yt_tier = st.selectbox(
                            "Duration Tier", VALID_TIERS, index=tier_idx, key="yt_confirm_tier"
                        )
                    with yt_c2:
                        yt_local_path = st.text_input(
                            "Optional local .mp4 path (if downloaded)",
                            placeholder="data/videos/yt_video.mp4",
                            key="yt_local_path",
                        )
                    if st.button("Register YouTube Video", type="primary", key="btn_save_yt"):
                        try:
                            entry = register_local_video(
                                title=yt_title,
                                duration_tier=yt_tier,
                                video_path=yt_local_path.strip(),
                                duration_sec=preview.get("duration_sec"),
                                ground_truth_events=preview.get("ground_truth_events", []),
                                source_type="youtube",
                                youtube_url=preview.get("webpage_url", yt_url),
                            )
                            st.session_state.selected_video_id = entry["video_id"]
                            st.session_state.seek_time = 0
                            st.session_state.yt_preview = None
                            st.success(f"Registered `{entry['video_id']}`.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not save YouTube entry: {exc}")


def _render_sidebar(videos: list[dict[str, Any]], device_info: dict[str, Any]) -> dict[str, Any] | None:
    with st.sidebar:
        st.header("⚙️ Workbench Controls")
        if device_info["cuda_available"]:
            st.success(
                f"GPU Active: {device_info['device_name']} ({device_info['vram_gb']} GB)"
            )
        else:
            st.info("Mode: **Mock / Offline JSON** (No CUDA GPU detected)")

        st.divider()
        st.subheader("📚 Video Library")
        tier_filter = st.selectbox(
            "Filter by Duration Tier",
            ["All", *VALID_TIERS],
            key="tier_filter",
        )

        filtered = (
            videos
            if tier_filter == "All"
            else [v for v in videos if v.get("duration_tier") == tier_filter]
        )
        st.caption(f"Showing {len(filtered)} of {len(videos)} registered videos")

        selected_video: dict[str, Any] | None = None
        if filtered:
            id_list = [v["video_id"] for v in filtered]
            default_idx = (
                id_list.index(st.session_state.selected_video_id)
                if st.session_state.selected_video_id in id_list
                else 0
            )
            chosen_id = st.selectbox(
                "Select Video",
                id_list,
                index=default_idx,
                format_func=lambda vid: next(
                    f"[{v.get('duration_tier', '?')}] {v.get('title', vid)}"
                    for v in filtered
                    if v["video_id"] == vid
                ),
                key="sidebar_video_select",
            )
            if chosen_id != st.session_state.selected_video_id:
                st.session_state.selected_video_id = chosen_id
                st.session_state.seek_time = 0

            selected_video = next(v for v in filtered if v["video_id"] == chosen_id)

            with st.expander("🗑️ Manage / Delete Selected Video"):
                del_file = st.checkbox(
                    "Also delete local .mp4 in data/videos/",
                    value=False,
                    key="delete_local_file_chk",
                )
                if st.button("Delete Video from Registry", key="btn_delete_video"):
                    if delete_video(chosen_id, delete_local_file=del_file):
                        st.session_state.results_by_video.pop(chosen_id, None)
                        st.session_state.selected_video_id = None
                        st.session_state.seek_time = 0
                        st.success(f"Deleted `{chosen_id}`.")
                        st.rerun()
        else:
            st.warning("No videos match this tier filter.")

        st.divider()
        st.subheader("🧠 Qwen2.5-VL-7B Settings")
        st.slider(
            "Max Frames",
            min_value=16,
            max_value=128,
            value=64,
            step=8,
            key="cfg_max_frames",
        )
        pixel_choices = {
            "224 x 224 (T4 Safe)": 224 * 224,
            "256 x 256": 256 * 256,
            "336 x 336": 336 * 336,
        }
        pixel_label = st.selectbox(
            "Max Pixels per Frame",
            list(pixel_choices.keys()),
            index=0,
            key="cfg_pixel_label",
        )
        st.session_state.cfg_max_pixels = pixel_choices[pixel_label]
        st.checkbox(
            "Force Mock / Offline JSON Mode",
            value=not device_info["cuda_available"],
            key="cfg_force_mock",
        )
        mgr = get_model_manager()
        if device_info["cuda_available"]:
            if mgr.is_vlm_loaded:
                st.success(
                    f"VLM Preloaded (`4-bit={mgr.load_in_4bit}`, {mgr.vlm_load_time_sec}s)"
                )
            elif st.button("⚡ Preload Qwen2.5-VL-7B Now", use_container_width=True):
                with st.spinner("Preloading Qwen2.5-VL-7B (4-bit NF4 + SDPA)..."):
                    try:
                        info = preload_vlm()
                        st.success(
                            f"Preloaded in {info['load_time_sec']}s (4-bit={info['load_in_4bit']})"
                        )
                    except Exception as exc:
                        st.error(f"Preload failed: {exc}")

        st.divider()
        st.subheader("🧩 Agent 1: Segmentation Settings")
        st.selectbox(
            "Target Focus",
            VALID_FOCUSES,
            index=0,
            key="cfg_agent1_focus",
        )
        st.slider(
            "Coarse Sample FPS",
            min_value=0.5,
            max_value=2.0,
            value=0.5,
            step=0.5,
            key="cfg_agent1_fps",
        )
        st.slider(
            "Min Window Confidence",
            min_value=0.10,
            max_value=0.80,
            value=0.30,
            step=0.05,
            key="cfg_agent1_min_conf",
        )

        st.divider()
        st.subheader("🔬 Agent 2: Fine Recognition Settings")
        st.slider(
            "Fine Sample FPS",
            min_value=0.5,
            max_value=3.0,
            value=1.5,
            step=0.5,
            key="cfg_agent2_fps",
        )
        st.slider(
            "Max Keyframes / Window",
            min_value=4,
            max_value=24,
            value=8,
            step=2,
            key="cfg_agent2_max_frames",
        )
        st.slider(
            "Boundary Padding (sec)",
            min_value=0.0,
            max_value=8.0,
            value=4.0,
            step=1.0,
            key="cfg_agent2_pad",
        )
        fine_pixel_choices = {
            "256 x 256 (Fast T4 Default)": 256 * 256,
            "336 x 336 (Fine Detail)": 336 * 336,
            "448 x 448 (High Detail)": 448 * 448,
        }
        fine_pixel_label = st.selectbox(
            "Fine Pixels per Frame",
            list(fine_pixel_choices.keys()),
            index=0,
            key="cfg_agent2_pixel_label",
        )
        st.session_state.cfg_agent2_max_pixels = fine_pixel_choices[fine_pixel_label]

        st.divider()
        st.subheader("✅ Agent 3: Synthesis & Verification")
        st.selectbox(
            "Detail Level",
            VALID_DETAIL_LEVELS,
            index=0,
            key="cfg_agent3_detail",
        )
        st.selectbox(
            "Output Format",
            VALID_OUTPUT_FORMATS,
            index=0,
            key="cfg_agent3_format",
        )
        st.checkbox(
            "Re-sample Ambiguous Boundaries",
            value=True,
            key="cfg_agent3_refine",
        )

    return selected_video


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
                    f"**`{format_timestamp(start_sec)} – {format_timestamp(end_sec)}`** "
                    f"({start_sec:.0f}s – {end_sec:.0f}s)"
                )
                st.write(summary)
            with c_btn:
                if st.button(
                    f"▶ {format_timestamp(start_sec)}",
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
        badge = "✅ Shortlisted" if kept else "⏭️ Filtered Out"
        with st.container(border=True):
            c_txt, c_btn = st.columns([4, 1])
            with c_txt:
                st.markdown(
                    f"**`{win.get('window_id', idx)}`** · "
                    f"**`{format_timestamp(start_sec)} – {format_timestamp(end_sec)}`** · "
                    f"`{win.get('brief_tag', 'general_segment')}` · {badge}"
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
                    f"▶ {format_timestamp(start_sec)}",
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
                    f"**`{ev.get('event_id', idx)}`** ({ev.get('source_window_id', '?')}) · "
                    f"**`{format_timestamp(start_sec)} – {format_timestamp(end_sec)}`** · "
                    f"`{ev.get('step_type', 'demonstration')}`"
                )
                st.markdown(f"**{ev.get('event_title', '')}**")
                if objects:
                    st.caption("Tools / Code: " + " · ".join(f"`{o}`" for o in objects))
                for act in actions:
                    st.markdown(f"- {act}")
                st.caption(
                    f"Confidence: `{ev.get('confidence', 0.0):.2f}` | "
                    f"Frames used: `{ev.get('frames_used', 0)}`"
                )
            with c_btn:
                if st.button(
                    f"▶ {format_timestamp(start_sec)}",
                    key=f"seek_a2_{video_id}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.seek_time = int(start_sec)
                    st.rerun()


def _render_agent3_events(
    events: list[dict[str, Any]],
    video_id: str,
) -> None:
    if not events:
        st.info("No verified events available yet.")
        return
    for idx, ev in enumerate(events):
        start_sec = float(ev.get("start_sec", 0.0))
        end_sec = float(ev.get("end_sec", start_sec))
        actions = ev.get("actions") or []
        objects = ev.get("key_objects_or_code") or []
        badges = [f"`{ev.get('step_type', 'demonstration')}`"]
        if ev.get("grounded"):
            badges.append("✅ Grounded")
        if ev.get("boundary_refined"):
            badges.append("🎯 Boundary Refined")
        with st.container(border=True):
            c_txt, c_btn = st.columns([4, 1])
            with c_txt:
                st.markdown(
                    f"**`{ev.get('event_id', idx)}`** · "
                    f"**`{format_timestamp(start_sec)} – {format_timestamp(end_sec)}`** · "
                    + " · ".join(badges)
                )
                st.markdown(f"**{ev.get('title', '')}**")
                if objects:
                    st.caption("Tools / Code: " + " · ".join(f"`{o}`" for o in objects))
                for act in actions:
                    st.markdown(f"- {act}")
            with c_btn:
                if st.button(
                    f"▶ {format_timestamp(start_sec)}",
                    key=f"seek_a3_{video_id}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.seek_time = int(start_sec)
                    st.rerun()


def main() -> None:
    _init_session_state()
    device_info = get_runtime_device_info()
    videos = load_registry()

    st.title("🎬 Agentic Video Summarization Workbench")
    st.caption(
        "Comparing Monolithic `Qwen2.5-VL-7B-Instruct` against the complete 3-Agent Pipeline "
        "(Agent 1: Coarse Segmentation → Agent 2: Fine Recognition → Agent 3: Synthesis & Verification)."
    )

    _render_add_video_drawer()
    selected = _render_sidebar(videos, device_info)

    if selected is None:
        st.info("Add or select a video from the library to begin.")
        return

    video_id = selected["video_id"]
    cached_result = _load_cached_json(
        st.session_state.results_by_video, video_id, f"baseline_{video_id}.json"
    )
    cached_agent1 = _load_cached_json(
        st.session_state.agent1_by_video, video_id, f"agent1_segments_{video_id}.json"
    )
    cached_agent2 = _load_cached_json(
        st.session_state.agent2_by_video, video_id, f"agent2_events_{video_id}.json"
    )
    cached_agent3 = _load_cached_json(
        st.session_state.agent3_by_video, video_id, f"agent3_summary_{video_id}.json"
    )

    col_left, col_right = st.columns([1.1, 1.0], gap="large")

    with col_left:
        st.subheader(selected["title"])
        meta_cols = st.columns(3)
        meta_cols[0].metric("Video ID", video_id)
        meta_cols[1].metric("Tier", selected.get("duration_tier", "N/A"))
        dur = selected.get("duration_sec")
        meta_cols[2].metric("Duration", format_timestamp(dur) if dur else "Unknown")

        raw_path = selected.get("video_path", "")
        video_file = Path(raw_path) if raw_path else None
        if video_file and video_file.exists() and video_file.is_file():
            st.video(str(video_file), start_time=int(st.session_state.seek_time))
            st.caption(
                f"Player seek position: `{format_timestamp(st.session_state.seek_time)}` "
                f"({int(st.session_state.seek_time)}s)"
            )
        else:
            st.info(
                f"Local `.mp4` not found at `{raw_path or 'N/A'}`. "
                "You can still run **Mock / Offline JSON Mode** or attach a local `.mp4` via **Add Video**."
            )

        user_query = st.text_area(
            "Evaluation Prompt / User Query",
            value=(
                "Segment this FreeCodeCamp tutorial into chronological events and "
                "summarize each section clearly."
            ),
            height=80,
            key=f"query_{video_id}",
        )

        btn_base, btn_a1, btn_a2 = st.columns(3)
        with btn_base:
            if st.button(
                "🚀 Run Monolithic Baseline",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner("Running Qwen2.5-VL-7B baseline evaluation..."):
                    try:
                        result = evaluate_monolithic_video(
                            video_path=raw_path,
                            user_query=user_query,
                            max_frames=int(st.session_state.get("cfg_max_frames", 64)),
                            max_pixels=int(st.session_state.get("cfg_max_pixels", 224 * 224)),
                            video_id=video_id,
                            force_mock=bool(st.session_state.get("cfg_force_mock", True)),
                            duration_sec=selected.get("duration_sec"),
                            ground_truth_events=selected.get("ground_truth_events"),
                        )
                        st.session_state.results_by_video[video_id] = result
                        cached_result = result
                        st.success("Baseline evaluation complete!")
                    except Exception as exc:
                        st.error(f"Evaluation failed: {exc}")

        with btn_a1:
            if st.button(
                "🧩 Run Agent 1: Coarse",
                use_container_width=True,
            ):
                with st.spinner("Running Agent 1 (visual + speech coarse segmentation)..."):
                    try:
                        a1_result = segment_video_coarse(
                            video_path=raw_path,
                            user_query=user_query,
                            focus=str(st.session_state.get("cfg_agent1_focus", "practical_demos")),
                            video_id=video_id,
                            duration_sec=selected.get("duration_sec"),
                            sample_fps=float(st.session_state.get("cfg_agent1_fps", 0.5)),
                            min_confidence=float(st.session_state.get("cfg_agent1_min_conf", 0.30)),
                            ground_truth_events=selected.get("ground_truth_events"),
                        )
                        st.session_state.agent1_by_video[video_id] = a1_result
                        cached_agent1 = a1_result
                        st.success("Agent 1 coarse segmentation complete!")
                    except Exception as exc:
                        st.error(f"Agent 1 failed: {exc}")

        with btn_a2:
            if st.button(
                "🔬 Run Agent 2: Fine Pass",
                use_container_width=True,
            ):
                with st.spinner("Running Agent 2 (dense keyframe & action recognition)..."):
                    try:
                        a1_input = cached_agent1
                        if a1_input is None:
                            a1_input = segment_video_coarse(
                                video_path=raw_path,
                                user_query=user_query,
                                focus=str(st.session_state.get("cfg_agent1_focus", "practical_demos")),
                                video_id=video_id,
                                duration_sec=selected.get("duration_sec"),
                                sample_fps=float(st.session_state.get("cfg_agent1_fps", 0.5)),
                                min_confidence=float(st.session_state.get("cfg_agent1_min_conf", 0.30)),
                                ground_truth_events=selected.get("ground_truth_events"),
                            )
                            st.session_state.agent1_by_video[video_id] = a1_input
                            cached_agent1 = a1_input

                        a2_result = recognize_fine_events(
                            agent1_result=a1_input,
                            video_path=raw_path,
                            video_id=video_id,
                            fine_fps=float(st.session_state.get("cfg_agent2_fps", 1.5)),
                            max_frames_per_window=int(st.session_state.get("cfg_agent2_max_frames", 8)),
                            max_pixels=int(st.session_state.get("cfg_agent2_max_pixels", 256 * 256)),
                            pad_sec=float(st.session_state.get("cfg_agent2_pad", 4.0)),
                            force_cpu_mode=bool(st.session_state.get("cfg_force_mock", False)),
                            ground_truth_events=selected.get("ground_truth_events"),
                        )
                        st.session_state.agent2_by_video[video_id] = a2_result
                        cached_agent2 = a2_result
                        st.success("Agent 2 fine recognition complete!")
                    except Exception as exc:
                        st.error(f"Agent 2 failed: {exc}")

        btn_a3, btn_pipe = st.columns(2)
        with btn_a3:
            if st.button(
                "✅ Run Agent 3: Verify & Format",
                use_container_width=True,
            ):
                with st.spinner("Running Agent 3 (deduplication, boundary alignment & verification)..."):
                    try:
                        a2_input = cached_agent2
                        a1_input = cached_agent1
                        if a2_input is None:
                            out = run_3agent_pipeline(
                                video_path=raw_path,
                                user_query=user_query,
                                focus=str(st.session_state.get("cfg_agent1_focus", "practical_demos")),
                                detail_level=str(st.session_state.get("cfg_agent3_detail", "step_by_step")),
                                output_format=str(st.session_state.get("cfg_agent3_format", "markdown")),
                                video_id=video_id,
                                duration_sec=selected.get("duration_sec"),
                                sample_fps=float(st.session_state.get("cfg_agent1_fps", 0.5)),
                                min_confidence=float(st.session_state.get("cfg_agent1_min_conf", 0.30)),
                                fine_fps=float(st.session_state.get("cfg_agent2_fps", 2.0)),
                                max_frames_per_window=int(st.session_state.get("cfg_agent2_max_frames", 16)),
                                max_pixels=int(st.session_state.get("cfg_agent2_max_pixels", 336 * 336)),
                                pad_sec=float(st.session_state.get("cfg_agent2_pad", 4.0)),
                                force_cpu_mode=bool(st.session_state.get("cfg_force_mock", False)),
                                ground_truth_events=selected.get("ground_truth_events"),
                            )
                            st.session_state.agent1_by_video[video_id] = out["agent1"]
                            st.session_state.agent2_by_video[video_id] = out["agent2"]
                            st.session_state.agent3_by_video[video_id] = out["agent3"]
                            cached_agent1, cached_agent2, cached_agent3 = out["agent1"], out["agent2"], out["agent3"]
                        else:
                            a3_result = synthesize_and_verify(
                                agent2_result=a2_input,
                                agent1_result=a1_input,
                                video_path=raw_path,
                                video_id=video_id,
                                detail_level=str(st.session_state.get("cfg_agent3_detail", "step_by_step")),
                                output_format=str(st.session_state.get("cfg_agent3_format", "markdown")),
                                refine_boundaries=bool(st.session_state.get("cfg_agent3_refine", True)),
                                force_cpu_mode=bool(st.session_state.get("cfg_force_mock", False)),
                            )
                            st.session_state.agent3_by_video[video_id] = a3_result
                            cached_agent3 = a3_result
                        st.success("Agent 3 verification & formatting complete!")
                    except Exception as exc:
                        st.error(f"Agent 3 failed: {exc}")

        with btn_pipe:
            if st.button(
                "⚡ Run Full 3-Agent Pipeline",
                use_container_width=True,
            ):
                with st.spinner("Running full 3-Agent Pipeline (Agent 1 → Agent 2 → Agent 3)..."):
                    try:
                        out = run_3agent_pipeline(
                            video_path=raw_path,
                            user_query=user_query,
                            focus=str(st.session_state.get("cfg_agent1_focus", "practical_demos")),
                            detail_level=str(st.session_state.get("cfg_agent3_detail", "step_by_step")),
                            output_format=str(st.session_state.get("cfg_agent3_format", "markdown")),
                            video_id=video_id,
                            duration_sec=selected.get("duration_sec"),
                            sample_fps=float(st.session_state.get("cfg_agent1_fps", 0.5)),
                            min_confidence=float(st.session_state.get("cfg_agent1_min_conf", 0.30)),
                            fine_fps=float(st.session_state.get("cfg_agent2_fps", 1.5)),
                            max_frames_per_window=int(st.session_state.get("cfg_agent2_max_frames", 8)),
                            max_pixels=int(st.session_state.get("cfg_agent2_max_pixels", 256 * 256)),
                            pad_sec=float(st.session_state.get("cfg_agent2_pad", 4.0)),
                            force_cpu_mode=bool(st.session_state.get("cfg_force_mock", False)),
                            ground_truth_events=selected.get("ground_truth_events"),
                        )
                        st.session_state.agent1_by_video[video_id] = out["agent1"]
                        st.session_state.agent2_by_video[video_id] = out["agent2"]
                        st.session_state.agent3_by_video[video_id] = out["agent3"]
                        cached_agent1, cached_agent2, cached_agent3 = out["agent1"], out["agent2"], out["agent3"]
                        st.success("Full 3-Agent pipeline complete!")
                    except Exception as exc:
                        st.error(f"3-Agent pipeline failed: {exc}")

    with col_right:
        st.subheader("📋 Event Predictions & Evaluation")
        if cached_result:
            m1, m2, m3 = st.columns(3)
            m1.metric("Inference Time", f"{cached_result.get('inference_time_sec', 0)} s")
            m2.metric("Peak VRAM", f"{cached_result.get('peak_vram_gb', 0)} GB")
            m3.metric("Predicted Events", len(cached_result.get("events", [])))

        tab_pred, tab_a1, tab_a2, tab_a3, tab_gt, tab_json = st.tabs(
            [
                "Predicted Events",
                "Agent 1: Coarse Windows",
                "Agent 2: Fine Events",
                "Agent 3: Verified Summary",
                "Ground Truth",
                "Standardized JSON",
            ]
        )

        with tab_pred:
            if cached_result:
                _render_event_cards(cached_result.get("events", []), video_id, "pred")
            else:
                st.info("Click **Run Monolithic Baseline** to generate or load predictions.")

        with tab_a1:
            if cached_agent1:
                a1_m1, a1_m2, a1_m3 = st.columns(3)
                a1_m1.metric(
                    "Shortlisted / Total",
                    f"{len(cached_agent1.get('shortlisted_windows', []))} / {cached_agent1.get('total_windows_detected', 0)}",
                )
                a1_m2.metric("Coarse Time", f"{cached_agent1.get('inference_time_sec', 0)} s")
                a1_m3.metric("Transcript", cached_agent1.get("transcript_source", "none"))
                st.caption(
                    f"Method: `{cached_agent1.get('method', 'N/A')}` | "
                    f"Focus: `{cached_agent1.get('focus', 'N/A')}` | "
                    f"Visual boundaries: `{cached_agent1.get('visual_boundaries_sec', [])}`"
                )
                for warn_msg in cached_agent1.get("warnings", []):
                    st.warning(warn_msg)
                _render_agent1_windows(cached_agent1.get("all_windows", []), video_id)
                a1_json = json.dumps(cached_agent1, indent=2, ensure_ascii=False)
                st.download_button(
                    label="⬇️ Download Agent 1 Segments JSON",
                    data=a1_json,
                    file_name=f"agent1_segments_{video_id}.json",
                    mime="application/json",
                )
            else:
                st.info("Click **Run Agent 1: Coarse** to inspect candidate windows.")

        with tab_a2:
            if cached_agent2:
                a2_m1, a2_m2, a2_m3, a2_m4 = st.columns(4)
                a2_m1.metric("Fine Events", len(cached_agent2.get("events", [])))
                a2_m2.metric(
                    "Frames Inspected",
                    f"{cached_agent2.get('frames_inspected', 0)} / {cached_agent2.get('raw_frames_scanned', 0)}",
                )
                a2_m3.metric("Fine Time", f"{cached_agent2.get('inference_time_sec', 0)} s")
                a2_m4.metric("Peak VRAM", f"{cached_agent2.get('peak_vram_gb', 0)} GB")
                st.caption(
                    f"Mode: `{cached_agent2.get('inference_mode', 'N/A')}` | "
                    f"Windows inspected: `{cached_agent2.get('windows_inspected', 0)}` "
                    f"({cached_agent2.get('total_window_duration_sec', 0)} s total)"
                )
                for warn_msg in cached_agent2.get("warnings", []):
                    st.warning(warn_msg)
                _render_agent2_events(cached_agent2.get("events", []), video_id)
                a2_json = json.dumps(cached_agent2, indent=2, ensure_ascii=False)
                st.download_button(
                    label="⬇️ Download Agent 2 Events JSON",
                    data=a2_json,
                    file_name=f"agent2_events_{video_id}.json",
                    mime="application/json",
                )
            else:
                st.info("Click **Run Agent 2: Fine Pass** to extract detailed steps and actions.")

        with tab_a3:
            if cached_agent3:
                rep = cached_agent3.get("grounding_report", {})
                a3_m1, a3_m2, a3_m3, a3_m4 = st.columns(4)
                a3_m1.metric("Verified Steps", rep.get("verified_events_count", 0))
                a3_m2.metric(
                    "Merged / Filtered",
                    f"{rep.get('duplicates_merged', 0)} / {rep.get('non_matching_filtered', 0)}",
                )
                a3_m3.metric(
                    "Pipeline Time",
                    f"{cached_agent3.get('total_pipeline_time_sec', 0)} s",
                )
                a3_m4.metric(
                    "Total Frames",
                    cached_agent3.get("total_frames_inspected", 0),
                )
                st.caption(
                    f"Mode: `{cached_agent3.get('inference_mode', 'N/A')}` | "
                    f"Chronological: `{rep.get('chronological_order_valid', False)}` | "
                    f"Grounded: `{rep.get('all_timestamps_grounded', False)}` | "
                    f"Boundaries refined: `{rep.get('boundaries_refined', 0)}`"
                )
                for warn_msg in cached_agent3.get("warnings", []):
                    st.warning(warn_msg)

                if cached_agent3.get("output_format") == "json_chapters":
                    st.code(
                        json.dumps(cached_agent3.get("events", []), indent=2, ensure_ascii=False),
                        language="json",
                    )
                else:
                    with st.expander("📝 Formatted Markdown Summary", expanded=False):
                        st.markdown(cached_agent3.get("markdown_summary", ""))

                _render_agent3_events(cached_agent3.get("verified_events", []), video_id)
                a3_json = json.dumps(cached_agent3, indent=2, ensure_ascii=False)
                st.download_button(
                    label="⬇️ Download Agent 3 Summary JSON",
                    data=a3_json,
                    file_name=f"agent3_summary_{video_id}.json",
                    mime="application/json",
                )
            else:
                st.info("Click **Run Agent 3: Verify & Format** or **Run Full 3-Agent Pipeline**.")

        with tab_gt:
            gt_events = selected.get("ground_truth_events", [])
            _render_event_cards(gt_events, video_id, "gt")

        with tab_json:
            if cached_result:
                json_str = json.dumps(cached_result, indent=2, ensure_ascii=False)
                st.code(json_str, language="json")
                st.download_button(
                    label="⬇️ Download Standardized JSON",
                    data=json_str,
                    file_name=f"baseline_{video_id}.json",
                    mime="application/json",
                )
            else:
                st.info("No baseline JSON generated for this video yet.")


if __name__ == "__main__":
    main()

