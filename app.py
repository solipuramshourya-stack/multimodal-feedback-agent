import os
import time
import base64
import json
import re
import hashlib
import threading
import shutil
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

import cv2
from streamlit_autorefresh import st_autorefresh


# =========================
# Boot
# =========================
load_dotenv()
st.set_page_config(page_title="HW2 - Multimodal Feedback Agent", layout="wide")

# Light CSS to improve spacing + “card” feel (UI-only)
st.markdown(
    """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
h1, h2, h3 { letter-spacing: -0.02em; }
.card {
  border: 1px solid rgba(250,250,250,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 16px;
  padding: 16px 16px;
}
.card-tight {
  border: 1px solid rgba(250,250,250,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 16px;
  padding: 12px 14px;
}
.muted { color: rgba(255,255,255,0.70); }
.small { font-size: 0.92rem; }
.hr { height: 1px; background: rgba(255,255,255,0.10); margin: 14px 0; }
.kpi { font-size: 1.0rem; font-weight: 600; }
.badge {
  display:inline-block; padding: 2px 8px; border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.18); background: rgba(255,255,255,0.05);
  font-size: 0.82rem; margin-left: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("🎬 Multimodal Feedback Agent")
st.caption(
    "1) Load YouTube metadata + transcript → 2) Watch video while auto-capturing webcam frames (max 20, every 5s) → "
    "3) Visual evaluation → 4) Interview → 5) Final synthesis report"
)

IMAGES_DIR = os.path.join(os.getcwd(), "images")
PROMPT_REACTION_PATH = os.path.join(os.getcwd(), "prompt-reaction.txt")
FINAL_PROMPT_PATH = os.path.join(os.getcwd(), "final_prompt.txt")


# =========================
# OpenAI client
# =========================
def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        st.error("Missing OPENAI_API_KEY. Create a .env file with: OPENAI_API_KEY=sk-... (no quotes)")
        st.stop()
    return OpenAI(api_key=api_key)

client = get_openai_client()


# =========================
# Helpers
# =========================
def format_seconds(s: float) -> str:
    s = max(0.0, float(s))
    mm = int(s // 60)
    ss = int(s % 60)
    return f"{mm:02d}:{ss:02d}"

def to_b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("utf-8")

def md5_hash(img_bytes: bytes) -> str:
    return hashlib.md5(img_bytes).hexdigest()

def ensure_images_dir():
    os.makedirs(IMAGES_DIR, exist_ok=True)

def clear_images_dir():
    if os.path.exists(IMAGES_DIR):
        shutil.rmtree(IMAGES_DIR)
    os.makedirs(IMAGES_DIR, exist_ok=True)

def safe_read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# =========================
# YouTube utilities
# =========================
def extract_video_id(url: str) -> str:
    patterns = [
        r"v=([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/shorts/([A-Za-z0-9_-]{11})",
        r"youtube\.com/embed/([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    raise ValueError("Could not extract video id from URL.")

@dataclass
class VideoMetadata:
    url: str
    video_id: str
    title: str
    duration_seconds: int
    description: str
    transcript: str


def fetch_transcript_clean(video_id: str) -> str:
    """
    Best-effort transcript fetch:
    1) youtube_transcript_api.get_transcript (fast path)
    2) youtube_transcript_api.list_transcripts (manual → generated → any)
    3) yt_dlp captions URL (automatic_captions/subtitles) + download & parse timedtext (XML/VTT)
       - If yt_dlp returns an M3U playlist, follow the URL inside it.
    """
    # ---------- 1) Direct get_transcript ----------
    try:
        rows = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        return "\n".join([f"{r.get('start', 0):.2f}s: {r.get('text', '')}" for r in rows])
    except Exception:
        pass

    # ---------- 2) List transcripts fallback ----------
    try:
        transcripts = YouTubeTranscriptApi.list_transcripts(video_id)
        try:
            t = transcripts.find_manually_created_transcript(["en"])
        except Exception:
            try:
                t = transcripts.find_generated_transcript(["en"])
            except Exception:
                t = next(iter(transcripts))
        rows = t.fetch()
        return "\n".join([f"{r.get('start', 0):.2f}s: {r.get('text', '')}" for r in rows])
    except (TranscriptsDisabled, NoTranscriptFound):
        pass
    except Exception:
        pass

    # ---------- 3) yt_dlp captions URL fallback ----------
    try:
        import requests
        import xml.etree.ElementTree as ET
        import html as html_lib

        def _download_text(url: str) -> str:
            r = requests.get(url, timeout=10)
            if r.status_code != 200:
                raise RuntimeError(f"Caption download failed: HTTP {r.status_code}")
            return r.text.strip()

        def _maybe_follow_m3u(text_blob: str) -> str:
            # If it's an HLS playlist, follow first URL inside.
            if not text_blob.lstrip().startswith("#EXTM3U"):
                return text_blob
            for line in text_blob.splitlines():
                line = line.strip()
                if line.startswith("http://") or line.startswith("https://"):
                    return _download_text(line)
            return text_blob  # fallback

        def _parse_timedtext_xml(xml_str: str) -> str:
            root = ET.fromstring(xml_str)
            lines = []
            for node in root.findall(".//text"):
                start = node.attrib.get("start", "0")
                raw = node.text or ""
                raw = html_lib.unescape(raw).replace("\n", " ").strip()
                if not raw:
                    continue
                try:
                    start_f = float(start)
                except Exception:
                    start_f = 0.0
                lines.append(f"{start_f:.2f}s: {raw}")
            return "\n".join(lines)

        def _parse_vtt(vtt_str: str) -> str:
            # Minimal VTT -> plain text
            lines_out = []
            for line in vtt_str.splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.startswith("WEBVTT"):
                    continue
                if s.startswith("NOTE"):
                    continue
                # timestamps like: 00:00:00.000 --> 00:00:02.000
                if "-->" in s:
                    continue
                # cue numbers
                if re.fullmatch(r"\d+", s):
                    continue
                # remove basic tags
                s = re.sub(r"<[^>]+>", "", s).strip()
                if s:
                    lines_out.append(s)
            # de-dupe consecutive repeats
            deduped = []
            for s in lines_out:
                if not deduped or deduped[-1] != s:
                    deduped.append(s)
            return "\n".join(deduped)

        ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)

        captions = info.get("automatic_captions") or info.get("subtitles") or {}
        if not captions:
            return "Transcript unavailable for this video (no caption tracks found via yt-dlp)."

        # Prefer English variants first
        preferred_langs = ["en", "en-US", "en-GB"]
        lang_keys = [k for k in preferred_langs if k in captions] or list(captions.keys())

        cap_url = None
        for lk in lang_keys:
            tracks = captions.get(lk) or []
            for tr in tracks:
                u = tr.get("url")
                if u:
                    cap_url = u
                    break
            if cap_url:
                break

        if not cap_url:
            return "Transcript unavailable for this video (caption URL missing)."

        text_blob = _download_text(cap_url)
        text_blob = _maybe_follow_m3u(text_blob)

        # XML timedtext
        if text_blob.lstrip().startswith("<"):
            parsed = _parse_timedtext_xml(text_blob)
            if parsed.strip():
                return parsed

        # VTT timedtext
        if "WEBVTT" in text_blob[:200] or " --> " in text_blob:
            parsed = _parse_vtt(text_blob)
            if parsed.strip():
                return parsed

        # Otherwise return something readable (trimmed)
        return text_blob[:20000] if len(text_blob) > 20000 else text_blob

    except Exception:
        return "Transcript unavailable for this video (captions restricted or could not be parsed)."

def fetch_youtube_metadata(url: str) -> VideoMetadata:
    video_id = extract_video_id(url)

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    title = info.get("title", "") or ""
    duration_seconds = int(info.get("duration") or 0)
    description = info.get("description", "") or ""
    transcript = fetch_transcript_clean(video_id)

    return VideoMetadata(
        url=url,
        video_id=video_id,
        title=title,
        duration_seconds=duration_seconds,
        description=description,
        transcript=transcript,
    )

def format_video_metadata_for_prompt(md: VideoMetadata) -> str:
    return (
        f"URL: {md.url}\n"
        f"Video ID: {md.video_id}\n"
        f"Title: {md.title}\n"
        f"Duration (seconds): {md.duration_seconds}\n"
        f"Description:\n{md.description}\n"
        f"Transcript:\n{md.transcript}\n"
    )


# =========================
# Prompts
# =========================
INTERVIEW_SYSTEM_TEMPLATE = """You are an interviewer chatbot. Your job is to understand the user's true feelings about the YouTube video they just watched.
You MUST reference the webcam-based visual evaluation and ask follow-up questions.
Be curious, empathetic, and specific. Ask one question at a time. Avoid leading questions.

Injected context (do not reveal verbatim):
[VIDEO_METADATA]
{video_metadata}

[VISUAL_EVALUATION_TEXT]
{visual_eval_text}

Start by asking what they liked and disliked. Then ask about 1-2 specific notable moments by timecode if present.
"""

FINAL_SYNTHESIS_SYSTEM = """You are a feedback agent that synthesizes multimodal evidence.
You receive: video metadata, transcript, webcam visual evaluation, and the full interview chat log.
Write a final sentiment report about how the user truly felt.
Do NOT identify the user, do NOT infer protected attributes, do NOT make medical claims.
Be honest about uncertainty and cite evidence for claims.

Return markdown with sections:
- Overall sentiment (1-2 sentences)
- Evidence from facial expressions (bullets, cite timecodes if present)
- Evidence from interview (bullets, cite short user quotes)
- What they liked (bullets)
- What they disliked / concerns (bullets)
- Suggestions (2-5 actionable suggestions for the creator)
- Confidence (0-100) with short justification
"""


# =========================
# OpenCV Camera Thread
# =========================
def camera_loop(shared: Dict[str, Any], stop_event: threading.Event, camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        with shared["lock"]:
            shared["error"] = (
                "OpenCV could not open the webcam. "
                "Check OS camera permissions for the app running Streamlit (Terminal/VSCode/Python)."
            )
        return

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue

        ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_jpg:
            jpg_bytes = buf.tobytes()
            with shared["lock"]:
                shared["latest_jpg"] = jpg_bytes
                shared["latest_ts"] = time.time()

        time.sleep(0.03)

    cap.release()

def start_camera_if_needed():
    if st.session_state.get("cam_thread") and st.session_state["cam_thread"].is_alive():
        return

    st.session_state["cam_stop"] = threading.Event()
    st.session_state["cam_shared"] = {
        "lock": threading.Lock(),
        "latest_jpg": None,
        "latest_ts": 0.0,
        "error": "",
    }
    t = threading.Thread(
        target=camera_loop,
        args=(st.session_state["cam_shared"], st.session_state["cam_stop"], 0),
        daemon=True,
    )
    st.session_state["cam_thread"] = t
    t.start()

def stop_camera_if_running():
    ev = st.session_state.get("cam_stop")
    if ev:
        ev.set()


# =========================
# Visual Evaluation (prof prompt)
# =========================
def build_reaction_prompt(md: VideoMetadata) -> str:
    template = safe_read_text(PROMPT_REACTION_PATH).strip()
    if not template:
        raise FileNotFoundError("prompt-reaction.txt not found or empty.")

    prompt = template.format(
        video_title=md.title,
        video_duration_seconds=md.duration_seconds,
        video_description=md.description,
        video_transcript=md.transcript,
    )
    return prompt

def run_visual_evaluation_text(md: VideoMetadata, frames: List[Dict[str, Any]]) -> str:
    prompt_text = build_reaction_prompt(md)

    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for fr in frames[:20]:
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{fr['b64_jpeg']}"}}
        )

    resp = client.chat.completions.create(
        model="gpt-5-nano",
        messages=[{"role": "user", "content": content}],
    )
    return (resp.choices[0].message.content or "").strip()


def build_final_prompt(md: VideoMetadata, visual_eval_text: str, chat_history: List[Dict[str, str]]) -> str:
    lines = [
        "=== VIDEO METADATA ===",
        format_video_metadata_for_prompt(md),
        "",
        "=== VISUAL EVALUATION (TEXT) ===",
        visual_eval_text,
        "",
        "=== INTERVIEW CHAT HISTORY ===",
    ]
    for msg in chat_history:
        if msg["role"] == "system":
            lines.append("SYSTEM:\n" + msg["content"])
        elif msg["role"] == "user":
            lines.append("USER:\n" + msg["content"])
        elif msg["role"] == "assistant":
            lines.append("ASSISTANT:\n" + msg["content"])
        lines.append("")
    return "\n".join(lines)


# =========================
# UI rendering helpers (UI-only)
# =========================
def render_metadata_card(md: VideoMetadata):
    st.markdown(f"### {md.title}")
    st.markdown(
        f'<div class="muted small">Video ID: <span class="badge">{md.video_id}</span> '
        f'• Duration: <span class="badge">{format_seconds(md.duration_seconds)}</span></div>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    tabs = st.tabs(["Overview", "Description", "Transcript"])
    with tabs[0]:
        st.markdown("**What’s loaded**")
        st.write("• Title, duration (seconds), description, transcript")
        st.write("• Ready for webcam capture + evaluation")
    with tabs[1]:
        if md.description.strip():
            st.text(md.description)
        else:
            st.caption("No description available.")
    with tabs[2]:
        if md.transcript.strip():
            st.text(md.transcript)
        else:
            st.caption("No transcript available.")
    st.markdown("</div>", unsafe_allow_html=True)

def parse_reaction_text(text: str) -> Dict[str, str]:
    """
    UI-only parser: tries to pull out sections from the professor-style reaction output.
    Does NOT change stored text; just improves display.
    """
    result = {
        "title": "",
        "summary": "",
        "completion": "",
        "emotion": "",
        "engagement": "",
        "notable": "",
        "raw": text.strip(),
    }
    t = text.strip()

    # Title line
    m = re.search(r"(?i)\bTitle:\s*(.*)", t)
    if m:
        result["title"] = m.group(1).strip()

    # Summary line (up to newline)
    m = re.search(r"(?i)\bSummary:\s*(.*)", t)
    if m:
        result["summary"] = m.group(1).strip()

    # Completion
    m = re.search(r"(?i)\bCompletion\s*percent:\s*(.*)", t)
    if m:
        result["completion"] = m.group(1).strip()

    # Emotional reaction
    m = re.search(r"(?i)\bEmotional\s*reaction:\s*(.*)", t)
    if m:
        result["emotion"] = m.group(1).strip()

    # Engagement level
    m = re.search(r"(?i)\bEngagement\s*level:\s*(.*)", t)
    if m:
        result["engagement"] = m.group(1).strip()

    # Notable moments
    m = re.search(r"(?i)\bNotable\s*moments:\s*(.*)", t)
    if m:
        result["notable"] = m.group(1).strip()

    return result

def render_reaction_eval(text: str):
    parsed = parse_reaction_text(text)
    st.markdown("### ✅ Visual Evaluation (Reaction)")
    if parsed["title"]:
        st.markdown(f"**{parsed['title']}**")
    if parsed["summary"]:
        st.markdown(f"<span class='muted'><b>Summary</b>: {parsed['summary']}</span>", unsafe_allow_html=True)
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Completion percent**")
        st.write(parsed["completion"] or "—")
    with c2:
        st.markdown("**Engagement**")
        st.write(parsed["engagement"] or "—")
    with c3:
        st.markdown("**Emotional reaction**")
        st.write(parsed["emotion"] or "—")

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown("**Notable moments**")
    st.write(parsed["notable"] or "—")

    with st.expander("Show raw evaluation text", expanded=False):
        st.text(parsed["raw"])

    st.markdown("</div>", unsafe_allow_html=True)

def render_final_report(report_md: str):
    st.markdown("### 🧾 Final Synthesis Report")
    st.markdown("<span class='muted small'>Generated from video metadata + visual evaluation + full interview chat history.</span>", unsafe_allow_html=True)
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown(report_md)
    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# Session state
# =========================
if "video_md" not in st.session_state:
    st.session_state["video_md"] = None
if "frames" not in st.session_state:
    st.session_state["frames"] = []
if "max_frames" not in st.session_state:
    st.session_state["max_frames"] = 20
if "capture_every_s" not in st.session_state:
    st.session_state["capture_every_s"] = 5.0
if "watch_start_t" not in st.session_state:
    st.session_state["watch_start_t"] = None
if "visual_eval_text" not in st.session_state:
    st.session_state["visual_eval_text"] = ""
if "interview_started" not in st.session_state:
    st.session_state["interview_started"] = False
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "final_report" not in st.session_state:
    st.session_state["final_report"] = ""
if "final_prompt_path" not in st.session_state:
    st.session_state["final_prompt_path"] = ""
if "recording" not in st.session_state:
    st.session_state["recording"] = False
if "last_sample_t" not in st.session_state:
    st.session_state["last_sample_t"] = 0.0
if "last_sample_hash" not in st.session_state:
    st.session_state["last_sample_hash"] = ""
if "last_url" not in st.session_state:
    st.session_state["last_url"] = ""


# =========================
# 1) YouTube Video Metadata (UI improved)
# =========================
st.subheader("1) YouTube Video Metadata")

top = st.container()
with top:
    col1, col2 = st.columns([4, 1.5])
    with col1:
        yt_url = st.text_input(
            "YouTube URL",
            value="https://www.youtube.com/watch?v=_pa1KLXuW0Y",
            key="yt_url_input",
            placeholder="https://www.youtube.com/watch?v=...",
            help="Paste any YouTube URL. The app will fetch title, duration, description, and transcript."
        )
    with col2:
        st.write("")
        if st.button("Load Metadata", use_container_width=True):
            if yt_url.strip():
                with st.spinner("Fetching metadata & transcript..."):
                    try:
                        md = fetch_youtube_metadata(yt_url.strip())
                        st.session_state["video_md"] = md
                        st.success("Metadata loaded.")
                    except Exception as e:
                        st.error(f"Error: {e}")
            else:
                st.warning("Enter a YouTube URL first.")

# Cleanup if URL changed (logic unchanged)
if yt_url.strip() and yt_url.strip() != st.session_state["last_url"]:
    st.session_state["last_url"] = yt_url.strip()
    st.session_state["video_md"] = None
    st.session_state["frames"] = []
    st.session_state["visual_eval_text"] = ""
    st.session_state["interview_started"] = False
    st.session_state["chat_history"] = []
    st.session_state["final_report"] = ""
    st.session_state["recording"] = False
    st.session_state["watch_start_t"] = None
    st.session_state["last_sample_t"] = 0.0
    st.session_state["last_sample_hash"] = ""
    clear_images_dir()

md: Optional[VideoMetadata] = st.session_state["video_md"]
if md:
    render_metadata_card(md)
else:
    st.info("Load a YouTube URL to begin.")


# =========================
# 2) Watch + Record (unchanged logic)
# =========================
st.divider()
st.subheader("2) Watch Video + Capture Reactions (Auto, every 5 seconds)")

if md:
    ensure_images_dir()
    start_camera_if_needed()

    col_v, col_w = st.columns([3, 2])
    with col_v:
        st.write("**YouTube Video**")
        st.video(md.url)

    with col_w:
        st.markdown("**Webcam Auto-Capture**  <span class='badge'>OpenCV</span>", unsafe_allow_html=True)
        st.markdown("<div class='muted small'>Captures a frame automatically every N seconds while recording.</div>", unsafe_allow_html=True)

        with st.expander("⚙️ Recording Settings", expanded=False):
            st.session_state["max_frames"] = st.slider(
                "Max frames to capture (assignment max is 20)",
                5, 20,
                min(20, int(st.session_state["max_frames"]))
            )
            st.session_state["capture_every_s"] = st.slider(
                "Capture interval (seconds) — assignment uses 5 seconds",
                2.0, 10.0,
                float(st.session_state["capture_every_s"]),
                step=1.0
            )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("⏺️ Start Recording", use_container_width=True, disabled=st.session_state["recording"]):
                st.session_state["frames"] = []
                st.session_state["recording"] = True
                st.session_state["watch_start_t"] = time.time()
                st.session_state["last_sample_t"] = 0.0
                st.session_state["last_sample_hash"] = ""
                clear_images_dir()
                st.rerun()

        with b2:
            if st.button("🛑 Stop Recording", use_container_width=True, disabled=not st.session_state["recording"]):
                st.session_state["recording"] = False
                st.rerun()

        # Live preview (unchanged logic)
        shared = st.session_state.get("cam_shared")
        latest = None
        cam_err = ""
        if shared:
            with shared["lock"]:
                latest = shared.get("latest_jpg")
                cam_err = shared.get("error", "")

        if cam_err:
            st.error(cam_err)
        elif latest is None:
            st.info("Waiting for webcam frames… If this never updates, grant OS camera permission to Terminal/VSCode.")
        else:
            st.image(latest, caption="Live webcam preview", use_container_width=True)

        # Auto-sampling reruns (logic unchanged) — removed deprecated query params line
        if st.session_state["recording"] and len(st.session_state["frames"]) < st.session_state["max_frames"]:
            st_autorefresh(interval=500, key="rec_refresh")  # check twice a second

        if st.session_state["recording"] and latest is not None:
            now = time.time()
            every = float(st.session_state["capture_every_s"])
            frames: List[Dict[str, Any]] = st.session_state["frames"]
            max_frames = int(st.session_state["max_frames"])

            if len(frames) < max_frames and (now - float(st.session_state["last_sample_t"])) >= every:
                h = md5_hash(latest)
                if h != st.session_state["last_sample_hash"]:
                    t_rel = now - float(st.session_state["watch_start_t"] or now)
                    b64 = to_b64(latest)

                    idx = len(frames) + 1
                    fn = os.path.join(IMAGES_DIR, f"frame_{idx:02d}_{int(t_rel)}s.jpg")
                    with open(fn, "wb") as f:
                        f.write(latest)

                    frames.append({"t_rel_s": t_rel, "b64_jpeg": b64, "hash": h})
                    st.session_state["frames"] = frames
                    st.session_state["last_sample_t"] = now
                    st.session_state["last_sample_hash"] = h

                    if len(frames) >= max_frames:
                        st.session_state["recording"] = False

        frames = st.session_state["frames"]
        progress = len(frames) / int(st.session_state["max_frames"]) if st.session_state["max_frames"] > 0 else 0
        st.progress(progress, text=f"Captured: {len(frames)}/{int(st.session_state['max_frames'])} frames")

        if st.session_state["recording"]:
            st.info("Recording is running. Keep watching the video — frames are captured automatically.")
        else:
            st.caption("Click Start Recording, then play the video. Stops at max frames, or click Stop Recording.")

        if frames:
            with st.expander("🖼️ Preview sampled frames", expanded=False):
                cols = st.columns(5)
                for i, fr in enumerate(frames[:20]):
                    tc = format_seconds(fr["t_rel_s"])
                    cols[i % 5].image(base64.b64decode(fr["b64_jpeg"]), caption=tc, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

else:
    st.info("Load metadata first to enable video + webcam recording.")


# =========================
# 3) Visual Evaluation (UI improved only)
# =========================
st.divider()
st.subheader("3) Visual Evaluation")

cA, cB = st.columns([1.4, 1])
with cA:
    st.markdown("<div class='muted small'>Uses <b>gpt-5-nano</b> and up to <b>20 frames</b>.</div>", unsafe_allow_html=True)
with cB:
    pass

btn_col1, btn_col2 = st.columns([1.3, 1])
with btn_col1:
    if st.button(
        "🔍 Evaluate Reaction (uses up to 20 frames)",
        use_container_width=True,
        disabled=(len(st.session_state["frames"]) == 0 or md is None),
    ):
        with st.spinner("Evaluating reactions with gpt-5-nano..."):
            st.session_state["visual_eval_text"] = run_visual_evaluation_text(md, st.session_state["frames"][:20])
        st.success("Visual evaluation complete!")

with btn_col2:
    st.caption("Tip: Record while you watch the video.")

if st.session_state["visual_eval_text"]:
    render_reaction_eval(st.session_state["visual_eval_text"])
else:
    st.info("Record frames first, then click Evaluate Reaction.")


# =========================
# 4) Interview (logic unchanged; UI already OK)
# =========================
st.divider()
st.subheader("4) The Interviewer (Chatbot)")

md = st.session_state["video_md"]
visual_eval_text = st.session_state["visual_eval_text"]

interview_started = st.session_state["interview_started"]
start_enabled = (md is not None and bool(visual_eval_text.strip()) and not interview_started)
end_enabled = interview_started

cI1, cI2 = st.columns([1, 1])

if cI1.button("🎤 Start Interview", use_container_width=True, disabled=not start_enabled):
    sys_prompt = INTERVIEW_SYSTEM_TEMPLATE.format(
        video_metadata=format_video_metadata_for_prompt(md),
        visual_eval_text=visual_eval_text,
    )
    st.session_state["interview_started"] = True
    st.session_state["chat_history"] = [{"role": "system", "content": sys_prompt}]

    resp = client.chat.completions.create(
        model="gpt-5-nano",
        messages=st.session_state["chat_history"],
    )
    st.session_state["chat_history"].append(
        {"role": "assistant", "content": resp.choices[0].message.content or ""}
    )
    st.rerun()

if cI2.button("📊 End Chat & Generate Final Report", use_container_width=True, disabled=not end_enabled):
    final_prompt = build_final_prompt(md, visual_eval_text, st.session_state["chat_history"])

    with open(FINAL_PROMPT_PATH, "w", encoding="utf-8") as f:
        f.write(final_prompt)
    st.session_state["final_prompt_path"] = FINAL_PROMPT_PATH

    with st.spinner("Generating final synthesis report..."):
        resp = client.chat.completions.create(
            model="gpt-5-nano",
            messages=[
                {"role": "system", "content": FINAL_SYNTHESIS_SYSTEM},
                {"role": "user", "content": final_prompt},
            ],
        )
        st.session_state["final_report"] = resp.choices[0].message.content or ""

    st.success("Final report generated!")
    st.rerun()

if st.session_state["interview_started"]:
    for msg in st.session_state["chat_history"]:
        if msg["role"] == "system":
            continue
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    with st.form("interview_form_v2", clear_on_submit=True):
        user_msg = st.text_input(
            "Reply to the interviewer",
            key="interview_reply_v2",
            placeholder="Type your answer and press Enter…",
            label_visibility="collapsed",
        )
        send = st.form_submit_button("Send", use_container_width=True)

    if send and user_msg.strip():
        st.session_state["chat_history"].append({"role": "user", "content": user_msg})

        resp = client.chat.completions.create(
            model="gpt-5-nano",
            messages=st.session_state["chat_history"],
        )

        st.session_state["chat_history"].append(
            {"role": "assistant", "content": resp.choices[0].message.content or ""}
        )
        st.rerun()
else:
    st.caption("Start the interview after evaluating reaction.")


# =========================
# 5) Final Report (UI improved only)
# =========================
st.divider()
st.subheader("5) Final Synthesis Report")

if st.session_state["final_report"]:
    # Download button up-top (same file/logic)
    if st.session_state.get("final_prompt_path") and os.path.exists(st.session_state["final_prompt_path"]):
        with open(st.session_state["final_prompt_path"], "rb") as f:
            st.download_button(
                "📥 Download final_prompt.txt",
                data=f,
                file_name="final_prompt.txt",
                use_container_width=False,
            )

    render_final_report(st.session_state["final_report"])
else:
    st.info("Click 'End Chat & Generate Final Report' after completing the interview.")
