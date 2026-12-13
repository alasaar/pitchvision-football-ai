import html
import inspect
import os
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import requests
from PIL import Image

from football_pipeline import METRICS, FootballAnalyticsPipeline, compute_strike_index

UPSTREAM_REPO = "alasaar/footballer-assistant"
UPSTREAM_BRANCH = "main"

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

body, .gradio-container {
    background-color: #090d16 !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
    max-width: 1480px !important;
    margin: 0 auto !important;
    padding-top: 14px !important;
}

.pv-hero {
    background: linear-gradient(135deg, #0f172a 0%, #111827 60%, #06281e 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 18px 24px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}

.pv-hero-title {
    font-size: 21px;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: -0.02em;
    margin: 0 0 4px 0;
}

.pv-hero-sub {
    font-size: 13px;
    color: #94a3b8;
    margin: 0;
}

.pv-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.pv-pill {
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid #334155;
    color: #38bdf8;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 5px 10px;
    border-radius: 6px;
}

.pv-pill-green {
    border-color: #065f46;
    color: #34d399;
}

.pv-panel {
    background: #0f172a !important;
    border: 1px solid #1e293b !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

.pv-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 14px;
}

@media (max-width: 960px) {
    .pv-kpi-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}

.pv-kpi {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 13px 15px;
}

.pv-kpi-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
    font-weight: 600;
    margin-bottom: 5px;
}

.pv-kpi-value {
    font-size: 16px;
    font-weight: 700;
    color: #f8fafc;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 3px;
}

.pv-kpi-sub {
    font-size: 12px;
    color: #94a3b8;
}

.pv-badge-kick {
    color: #38bdf8;
}

.pv-badge-wide {
    color: #34d399;
}

.pv-spec-box {
    background: #0b1120;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 12px 14px;
    margin-top: 12px;
    font-size: 12px;
    color: #94a3b8;
    line-height: 1.55;
}

.pv-spec-box strong {
    color: #e2e8f0;
}

.pv-report-card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 16px 18px;
    line-height: 1.65;
    font-size: 13.5px;
    min-height: 360px;
}

button.primary {
    background: linear-gradient(135deg, #059669 0%, #0284c7 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}

.tab-nav button {
    font-weight: 600 !important;
    font-size: 13px !important;
}

.tab-nav button.selected {
    color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8 !important;
}
"""

HERO_HTML = """
<div class="pv-hero">
  <div>
    <h1 class="pv-hero-title">PitchVision AI &mdash; Tactical &amp; Biomechanical Analytics Engine</h1>
    <p class="pv-hero-sub">Automated view-routing across wide broadcast pitch telemetry and close-up 3DSP kick biomechanics with 200-shot Pro Twin retrieval</p>
  </div>
  <div class="pv-pills">
    <span class="pv-pill">YOLO26 + BoT-SORT</span>
    <span class="pv-pill">ViTPose-B 3DSP-17</span>
    <span class="pv-pill pv-pill-green">Strike Index 0-100</span>
    <span class="pv-pill pv-pill-green">200-Shot Pro Twin L2</span>
    <span class="pv-pill">Qwen3-VL-8B</span>
  </div>
</div>
"""

ROUTER_SPEC_HTML = """
<div class="pv-spec-box">
  <strong>Automated View-Router Architecture</strong><br>
  &bull; <strong>Wide Tactical Mode</strong> (p75 player height &lt; 180 px): 22-player BoT-SORT tracking, ROI + 6-tile ball detection, 105m x 68m RANSAC pitch radar.<br>
  &bull; <strong>Biomechanical Kick Mode</strong> (p75 player height &ge; 180 px or &ge; 22% frame): 3DSP-17 soft-argmax + flip TTA, Savitzky-Golay smoothing, 7-frame mirrored Pro Twin retrieval, and slow-motion impact replay.
</div>
"""

IDLE_KPI_HTML = """
<div class="pv-kpi-grid">
  <div class="pv-kpi">
    <div class="pv-kpi-label">Active Pipeline</div>
    <div class="pv-kpi-value">STANDBY</div>
    <div class="pv-kpi-sub">Select a match shot or upload video</div>
  </div>
  <div class="pv-kpi">
    <div class="pv-kpi-label">Primary Detection</div>
    <div class="pv-kpi-value">--</div>
    <div class="pv-kpi-sub">Awaiting telemetry input</div>
  </div>
  <div class="pv-kpi">
    <div class="pv-kpi-label">Strike Efficiency Index</div>
    <div class="pv-kpi-value">-- / 100</div>
    <div class="pv-kpi-sub">Composite kinematic alignment</div>
  </div>
  <div class="pv-kpi">
    <div class="pv-kpi-label">Closest Pro Twin</div>
    <div class="pv-kpi-value">--</div>
    <div class="pv-kpi-sub">200-shot DB &amp; pitch homography ready</div>
  </div>
</div>
"""

API_DOCS_MD = """
### Pipeline Telemetry Schema

- **`analysis_mode`** — Automatically routes between `BIOMECHANICAL_KICK` and `WIDE_TACTICAL`.
- **`strike_efficiency`** — Composite `0-100` biomechanical efficiency score combining pro-percentile alignment, knee-extension whip delta, and plant-leg stability.
- **`metrics` & `percentiles_vs_200_pros`** — 7 biomechanical angles/speeds benchmarked against 200 Premier League shots.
- **`pro_twins`** — Top 3 ranked professional matches with camera-aligned 7-frame L2 motion-window distance.
"""


def fetch_example_frames(shot_name: str) -> list[Image.Image]:
    shot_dir = Path("examples") / shot_name
    shot_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for idx in range(1, 21):
        fpath = shot_dir / f"{idx:03d}.jpg"
        if not fpath.exists():
            url = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_BRANCH}/examples/{shot_name}/{idx:03d}.jpg"
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            fpath.write_bytes(resp.content)
        frames.append(Image.open(fpath).convert("RGB"))
    return frames


def render_kick_kpis(payload: dict) -> str:
    foot = "Left Foot" if payload["kick"] == "L" else "Right Foot"
    st_frame = payload["strike_frame"] + 1
    st_sec = round(payload["strike_frame"] / payload.get("fps", 25.0), 2)
    top_twin = payload["pro_twins"][0]
    pcts = payload["percentiles_vs_200_pros"]
    in_range_count = sum(1 for v in pcts.values() if 10.0 <= v <= 90.0)
    qual = payload["quality"]
    eff = payload.get("strike_efficiency") or compute_strike_index(payload.get("metrics", {}), pcts)
    return f"""
    <div class="pv-kpi-grid">
      <div class="pv-kpi">
        <div class="pv-kpi-label">Active Pipeline</div>
        <div class="pv-kpi-value pv-badge-kick">BIOMECHANICAL KICK</div>
        <div class="pv-kpi-sub">Tracking: {html.escape(qual['level'].upper())} (conf {qual['mean_conf']})</div>
      </div>
      <div class="pv-kpi">
        <div class="pv-kpi-label">Strike Impact</div>
        <div class="pv-kpi-value">{foot} &middot; F{st_frame}</div>
        <div class="pv-kpi-sub">Contact: {st_sec:.2f}s &middot; Knee Whip +{eff['knee_extension_delta_deg']}&deg;</div>
      </div>
      <div class="pv-kpi">
        <div class="pv-kpi-label">Strike Efficiency Index</div>
        <div class="pv-kpi-value pv-badge-wide">{eff['strike_index_100']} / 100</div>
        <div class="pv-kpi-sub">{html.escape(eff['tier'])} ({in_range_count}/7 in pro range)</div>
      </div>
      <div class="pv-kpi">
        <div class="pv-kpi-label">Closest Pro Twin</div>
        <div class="pv-kpi-value">#{html.escape(top_twin['id'])} &middot; L2 {top_twin['distance']}</div>
        <div class="pv-kpi-sub">{html.escape(top_twin['game'])} ({html.escape(top_twin['closeness'])})</div>
      </div>
    </div>
    """


def render_wide_kpis(payload: dict) -> str:
    frames = payload["frames"]
    ball_pts = [np.array(f["ball"]["pitch_xy_m"]) for f in frames if f.get("ball") is not None]
    net_disp = round(float(np.linalg.norm(ball_pts[-1] - ball_pts[0])), 2) if len(ball_pts) >= 2 else 0.0
    peak_spd = max((f["ball"]["speed_mps"] for f in frames if f.get("ball") is not None), default=0.0)
    carriers = [f["nearest_player"] for f in frames if f.get("nearest_player") is not None]
    last_c = carriers[-1] if carriers else None
    carrier_str = f"ID #{last_c['track_id']} ({last_c['dist_m']}m)" if last_c else "No Active Carrier"
    carrier_sub = f"Carrier sprint speed: {last_c['speed_mps']} m/s" if last_c else "Ball uncontested"
    return f"""
    <div class="pv-kpi-grid">
      <div class="pv-kpi">
        <div class="pv-kpi-label">Active Pipeline</div>
        <div class="pv-kpi-value pv-badge-wide">WIDE TACTICAL</div>
        <div class="pv-kpi-sub">p75 player height: {payload['p75_player_height_px']} px</div>
      </div>
      <div class="pv-kpi">
        <div class="pv-kpi-label">Ball Progression</div>
        <div class="pv-kpi-value">{net_disp:.2f} m &middot; {peak_spd:.1f} m/s</div>
        <div class="pv-kpi-sub">2D metric displacement &amp; peak velocity</div>
      </div>
      <div class="pv-kpi">
        <div class="pv-kpi-label">Active Possession</div>
        <div class="pv-kpi-value">{carrier_str}</div>
        <div class="pv-kpi-sub">{carrier_sub}</div>
      </div>
      <div class="pv-kpi">
        <div class="pv-kpi-label">Pitch Calibration</div>
        <div class="pv-kpi-value">105m x 68m</div>
        <div class="pv-kpi-sub">RANSAC homography ({len(frames)} frames)</div>
      </div>
    </div>
    """


def format_kick_tables(payload: dict, pipe: FootballAnalyticsPipeline):
    metrics = payload["metrics"]
    pcts = payload["percentiles_vs_200_pros"]
    if hasattr(pipe, "pro_quantiles"):
        quants = pipe.pro_quantiles()
    else:
        quants = {
            m: [round(float(v), 2) for v in pipe.pro_db[m].quantile([0.1, 0.5, 0.9]).values]
            for m in METRICS
        }
    metric_rows = []
    for key, (label, unit, _) in METRICS.items():
        p = pcts[key]
        q = quants.get(key, [0, 0, 0])
        status = "Coaching Point" if (p < 10.0 or p > 90.0) else ("Pro Strength" if 25.0 <= p <= 75.0 else "Within Pro Range")
        metric_rows.append(
            {
                "Biomechanical Metric": label,
                "Measured Value": f"{metrics[key]} {unit}",
                "Pro p10 / p50 / p90": f"{q[0]} / {q[1]} / {q[2]}",
                "Pro Percentile": f"{p:.1f}%",
                "Evaluation": status,
            }
        )

    twin_rows = []
    for rank, tw in enumerate(payload["pro_twins"], 1):
        twin_rows.append(
            {
                "Rank": rank,
                "Shot ID": f"#{tw['id']}",
                "Premier League Fixture": tw["game"],
                "Date": tw["date"],
                "Match Clock": tw["when"],
                "Kicking Foot": tw["kick"],
                "Outcome": tw["label"],
                "L2 Window Distance": tw["distance"],
                "Similarity Tier": tw["closeness"].title(),
            }
        )
    return pd.DataFrame(metric_rows), pd.DataFrame(twin_rows)


def format_wide_table(payload: dict):
    rows = []
    fps = payload.get("fps", 25.0)
    for fd in payload["frames"]:
        if fd["frame_idx"] % 5 == 0:
            ball = fd.get("ball") or {}
            np_info = fd.get("nearest_player") or {}
            rows.append(
                {
                    "Frame": fd["frame_idx"],
                    "Timestamp (s)": round(fd["frame_idx"] / fps, 2),
                    "Tracked Players": len(fd.get("players", [])),
                    "Ball Pitch XY (m)": str(ball.get("pitch_xy_m", "Unobserved")),
                    "Ball Speed (m/s)": ball.get("speed_mps", "N/A"),
                    "Nearest Player ID": np_info.get("track_id", "N/A"),
                    "Player-Ball Dist (m)": np_info.get("dist_m", "N/A"),
                    "Player Sprint (m/s)": np_info.get("speed_mps", "N/A"),
                }
            )
    return pd.DataFrame(rows)


def build_demo(pipeline: FootballAnalyticsPipeline | None = None) -> gr.Blocks:
    state = {"pipe": pipeline}

    def get_pipe() -> FootballAnalyticsPipeline:
        if state["pipe"] is None:
            state["pipe"] = FootballAnalyticsPipeline()
        return state["pipe"]

    def _handle_exc(exc: Exception):
        tb = traceback.format_exc()
        print(tb)
        tail = " | ".join(tb.strip().splitlines()[-3:])
        raise gr.Error(f"{type(exc).__name__}: {exc} ({tail})")

    def run_video_pipeline(video_path, player_name: str, max_frames: int):
        if isinstance(video_path, dict):
            video_path = video_path.get("video") or video_path.get("path")
        if not video_path:
            raise gr.Error("Upload a video clip or select the broadcast example first.")
        try:
            pipe = get_pipe()
            payload, context = pipe.process_video(str(video_path), player=player_name or "Player", max_frames=int(max_frames))
            mode = payload.get("analysis_mode", "WIDE_TACTICAL")

            if mode == "BIOMECHANICAL_KICK":
                report, vis_img = pipe.generate_report(payload, context)
                m_df, t_df = format_kick_tables(payload, pipe)
                replay_vid = context.get("replay_video_path") if isinstance(context, dict) else None
                return render_kick_kpis(payload), vis_img, replay_vid, report, m_df, t_df, payload

            report, vis_img = pipe.generate_report(payload, context)
            w_df = format_wide_table(payload)
            empty_twins = pd.DataFrame([{"Notice": "Pro Twin matching applies to close-up kick footage (p75 player height >= 180 px)."}])
            return render_wide_kpis(payload), vis_img, None, report, w_df, empty_twins, payload
        except gr.Error:
            raise
        except Exception as exc:
            _handle_exc(exc)

    def run_example_shot(shot_name: str, player_name: str):
        try:
            pipe = get_pipe()
            frames = fetch_example_frames(shot_name)
            payload, artifacts = pipe.analyse_shot_frames(frames, player=player_name or shot_name)
            report, vis_img = pipe.generate_report(payload, artifacts)
            m_df, t_df = format_kick_tables(payload, pipe)
            replay_vid = artifacts.get("replay_video_path") if isinstance(artifacts, dict) else None
            return render_kick_kpis(payload), vis_img, replay_vid, report, m_df, t_df, payload
        except gr.Error:
            raise
        except Exception as exc:
            _handle_exc(exc)

    def run_uploaded_frames(file_objs, player_name: str, fps_val: float):
        if not file_objs or len(file_objs) < 8:
            raise gr.Error("Upload at least 8 consecutive frame images around the shot.")
        try:
            pipe = get_pipe()
            sorted_files = sorted(file_objs, key=lambda x: os.path.basename(x.name))
            frames = [Image.open(f.name).convert("RGB") for f in sorted_files]
            payload, artifacts = pipe.analyse_shot_frames(frames, player=player_name or "Player", fps=float(fps_val))
            report, vis_img = pipe.generate_report(payload, artifacts)
            m_df, t_df = format_kick_tables(payload, pipe)
            replay_vid = artifacts.get("replay_video_path") if isinstance(artifacts, dict) else None
            return render_kick_kpis(payload), vis_img, replay_vid, report, m_df, t_df, payload
        except gr.Error:
            raise
        except Exception as exc:
            _handle_exc(exc)

    wide_sample = None
    for cand in ("examples/wide_broadcast_sample.mp4", "121364_0.mp4"):
        if os.path.exists(cand):
            wide_sample = cand
            break

    blocks_kwargs = {"title": "PitchVision AI | Tactical & Biomechanical Analytics"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    vid_out_kwargs = {"label": "0.5x Slow-Motion 3DSP Replay + Ball Impact Freeze-Frame"}
    vid_sig = inspect.signature(gr.Video.__init__).parameters
    if "autoplay" in vid_sig:
        vid_out_kwargs["autoplay"] = True
    if "loop" in vid_sig:
        vid_out_kwargs["loop"] = True

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(HERO_HTML)

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, elem_classes=["pv-panel"]):
                with gr.Tabs():
                    with gr.Tab("Held-Out Match Shots"):
                        ex_choice = gr.Dropdown(
                            choices=["test_shot_00001", "test_shot_00002", "test_shot_00003"],
                            value="test_shot_00001",
                            label="3DSP Validation Clip (20 Frames @ 25 FPS)",
                        )
                        ex_player = gr.Textbox(value="Test Shot 01", label="Athlete / Clip Identifier")
                        btn_ex = gr.Button("Run Biomechanical & Pro Twin Analysis", variant="primary")

                    with gr.Tab("Video Auto-Router"):
                        vid_in = gr.Video(label="Broadcast Tactical or Close-Up Kick Clip")
                        if wide_sample is not None:
                            gr.Examples(
                                examples=[[wide_sample]],
                                inputs=[vid_in],
                                label="Sample Wide Broadcast Clip",
                            )
                        vid_player = gr.Textbox(value="Striker_01", label="Player Label (Kick Mode)")
                        vid_frames = gr.Slider(minimum=20, maximum=90, value=45, step=5, label="Frames to Process")
                        btn_vid = gr.Button("Auto-Route & Analyze Video", variant="primary")

                    with gr.Tab("Frame Sequence"):
                        frames_in = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            label="Consecutive Player Crops (8-24 Frames)",
                        )
                        fr_player = gr.Textbox(value="Academy_Player", label="Player Label")
                        fr_fps = gr.Number(value=25.0, label="Capture Frame Rate (FPS)")
                        btn_fr = gr.Button("Analyze Frame Sequence", variant="primary")

                gr.HTML(ROUTER_SPEC_HTML)

            with gr.Column(scale=8):
                kpi_banner = gr.HTML(IDLE_KPI_HTML)

                with gr.Row(equal_height=True):
                    with gr.Column(scale=6):
                        with gr.Tabs():
                            with gr.Tab("Pro Twin Overlay / Pitch Radar"):
                                vis_out = gr.Image(
                                    label="3DSP Strike Overlay vs. Pro Twin  |  Broadcast & 2D Pitch Radar",
                                    type="pil",
                                )
                            with gr.Tab("Slow-Motion 3DSP Replay"):
                                replay_out = gr.Video(**vid_out_kwargs)
                    with gr.Column(scale=6):
                        report_out = gr.Markdown(
                            value="### Qwen3-VL Coaching & Tactical Report\nRun an analysis to generate a telemetry-grounded coaching or tactical report.",
                            elem_classes=["pv-report-card"],
                        )

        with gr.Row():
            metrics_table = gr.Dataframe(
                label="7-Point Biomechanical Benchmark (vs. 200 Pro Shots) / Wide Pitch Telemetry",
                interactive=False,
            )

        with gr.Row():
            twins_table = gr.Dataframe(
                label="Top 3 Ranked Professional Matches (Mirrored 7-Frame L2 Motion Window)",
                interactive=False,
            )

        with gr.Accordion("REST API Endpoints & Raw Telemetry JSON", open=False):
            gr.Markdown(API_DOCS_MD)
            json_out = gr.JSON(label="Structured Pipeline Payload")

        outputs = [kpi_banner, vis_out, replay_out, report_out, metrics_table, twins_table, json_out]
        btn_ex.click(run_example_shot, inputs=[ex_choice, ex_player], outputs=outputs)
        btn_vid.click(run_video_pipeline, inputs=[vid_in, vid_player, vid_frames], outputs=outputs)
        btn_fr.click(run_uploaded_frames, inputs=[frames_in, fr_player, fr_fps], outputs=outputs)

    return demo


def launch_app(pipeline: FootballAnalyticsPipeline | None = None, share: bool = True):
    gr.close_all()
    demo = build_demo(pipeline)
    launch_kwargs = {"share": share, "debug": False}
    if "css" in inspect.signature(demo.launch).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    return demo.launch(**launch_kwargs)


if __name__ == "__main__":
    launch_app(share=True)
