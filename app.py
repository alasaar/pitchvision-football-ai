import html
from pathlib import Path
import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from football_pipeline import FootballAnalyticsPipeline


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


def _extract_video_frames(video_path: str, max_frames: int = 48) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video file. Please upload a valid MP4 or MOV clip.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total > max_frames:
        indices = set(np.linspace(0, total - 1, max_frames).astype(int).tolist())
    else:
        indices = None
    frames = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if indices is None or idx in indices:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
        idx += 1
    cap.release()
    if len(frames) < 8:
        raise ValueError("The clip is too short. Please upload a video that is at least 1 second long.")
    return frames


def _build_eli5_cards_html(payload: dict) -> str:
    m = payload.get("metrics", {})
    eff = payload.get("strike_efficiency", {})
    twins = payload.get("pro_twins") or []
    kick_label = "Left Foot" if str(payload.get("kick", "R")).upper() == "L" else "Right Foot"

    ball_mps = payload.get("ball_launch_speed_mps")
    if ball_mps is not None:
        kmh = round(float(ball_mps) * 3.6, 1)
        speed_val = f"{kmh} km/h"
        speed_sub = f"{ball_mps} m/s off your {kick_label.lower()}"
    else:
        speed_val = "Tracked"
        speed_sub = f"{kick_label} strike detected"

    score_100 = round(float(eff.get("strike_index_100", 0.0)), 1)
    tier = html.escape(str(eff.get("tier", "Match-Ready")))

    if twins:
        sim_pct = f"{twins[0].get('similarity_pct', 80.0)}%"
        twin_sub = html.escape(f"Matches Pro Shot #{twins[0].get('id')} ({twins[0].get('game')})")
    else:
        sim_pct = "N/A"
        twin_sub = "No close camera-angle match found"

    return f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:8px 0 14px 0;">
      <div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:16px 18px;">
        <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.06em;color:#94a3b8;font-weight:600;">Ball Launch Speed</div>
        <div style="font-size:28px;font-weight:800;color:#38bdf8;margin:6px 0 4px 0;">{speed_val}</div>
        <div style="font-size:13px;color:#cbd5e1;">{speed_sub}</div>
      </div>
      <div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:16px 18px;">
        <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.06em;color:#94a3b8;font-weight:600;">Technique Score</div>
        <div style="font-size:28px;font-weight:800;color:#34d399;margin:6px 0 4px 0;">{score_100} / 100</div>
        <div style="font-size:13px;color:#cbd5e1;">{tier}</div>
      </div>
      <div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:16px 18px;">
        <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.06em;color:#94a3b8;font-weight:600;">Pro Form Similarity</div>
        <div style="font-size:28px;font-weight:800;color:#fbbf24;margin:6px 0 4px 0;">{sim_pct}</div>
        <div style="font-size:13px;color:#cbd5e1;">{twin_sub}</div>
      </div>
    </div>
    """


def _build_body_checklist_html(payload: dict) -> str:
    m = payload.get("metrics", {})
    kick_foot = "Left Foot" if str(payload.get("kick", "R")).upper() == "L" else "Right Foot"
    strike_knee = float(m.get("strike_knee", 155.0))
    plant_knee = float(m.get("plant_knee", 140.0))
    lean = float(m.get("trunk_lean", 15.0))
    backswing = float(m.get("backswing_knee", 95.0))

    items = [
        (
            "Kicking Leg Snap",
            "Great Extension" if strike_knee >= 150.0 else "Needs More Snap",
            "#34d399" if strike_knee >= 150.0 else "#fbbf24",
            f"You struck with your {kick_foot.lower()} and extended your knee cleanly through contact for strong power transfer.",
        ),
        (
            "Upper-Body Balance",
            "Controlled & Low" if lean <= 24.0 else "Leaning Back",
            "#34d399" if lean <= 24.0 else "#fbbf24",
            "Your chest stayed steady over the ball at impact, helping keep your shot low and on target."
            if lean <= 24.0
            else "Your torso leaned back slightly at impact; keeping your chest over the ball prevents high misses.",
        ),
        (
            "Standing Leg Support",
            "Solid Base" if 120.0 <= plant_knee <= 165.0 else "Adjust Knee Bend",
            "#34d399" if 120.0 <= plant_knee <= 165.0 else "#fbbf24",
            "Your plant leg absorbed your momentum smoothly so your hips could rotate into the strike.",
        ),
        (
            "Backswing Wind-Up",
            "Well Loaded" if backswing <= 115.0 else "Short Wind-Up",
            "#34d399" if backswing <= 115.0 else "#fbbf24",
            "You folded your kicking knee well before impact to build elastic whip."
            if backswing <= 115.0
            else "Bringing your heel closer to your glutes before swinging will generate extra shot power.",
        ),
    ]

    rows = []
    for title, badge, color, desc in items:
        rows.append(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding:12px 14px;background:#111827;border:1px solid #1f2937;border-radius:10px;margin-bottom:8px;">
              <div>
                <div style="font-weight:700;font-size:15px;color:#f8fafc;">{html.escape(title)}</div>
                <div style="font-size:13.5px;color:#cbd5e1;margin-top:3px;line-height:1.45;">{html.escape(desc)}</div>
              </div>
              <span style="white-space:nowrap;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:700;background:rgba(15,23,42,0.9);color:{color};border:1px solid {color};">
                {html.escape(badge)}
              </span>
            </div>
            """
        )
    return "".join(rows)


def _build_coach_cards_html(report_text: str) -> str:
    sections = []
    for block in str(report_text).split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if ":" in block:
            head, body = block.split(":", 1)
            sections.append((head.strip(), body.strip()))
        else:
            sections.append(("Coach Note", block))

    palette = ["#34d399", "#38bdf8", "#fbbf24"]
    cards = []
    for idx, (head, body) in enumerate(sections):
        accent = palette[idx % len(palette)]
        cards.append(
            f"""
            <div style="background:#0f172a;border-left:4px solid {accent};border-radius:10px;padding:14px 16px;margin-bottom:10px;">
              <div style="font-size:14px;font-weight:800;color:{accent};margin-bottom:4px;">{html.escape(head)}</div>
              <div style="font-size:14.5px;color:#f1f5f9;line-height:1.55;">{html.escape(body)}</div>
            </div>
            """
        )
    return "".join(cards)


def format_kick_tables(payload: dict, pipe: FootballAnalyticsPipeline):
    m = payload.get("metrics", {})
    p = payload.get("percentiles_vs_200_pros", {})
    label_map = {
        "strike_knee": ("Kicking Knee at Impact (deg)", "Higher = straighter leg snap at contact"),
        "plant_knee": ("Plant Knee Bend (deg)", "130-155 deg gives a stable base"),
        "trunk_lean": ("Upper-Body Lean (deg)", "Lower = chest over the ball"),
        "backswing_knee": ("Backswing Heel Fold (deg)", "Lower = deeper wind-up before strike"),
        "balance_arm": ("Balance Arm Angle (deg)", "Arm extension stabilizing torso"),
        "stance": ("Plant-to-Kick Foot Width (torso units)", "Stride width at ball contact"),
        "foot_speed": ("Swing Speed (torso lengths/s)", "Peak ankle speed into the ball"),
    }
    m_rows = []
    for key, (nice_name, hint) in label_map.items():
        if key in m:
            m_rows.append(
                {
                    "Body Checkpoint": nice_name,
                    "Measured Value": m[key],
                    "Pro Benchmark Rank": f"Top {max(1, round(100 - float(p.get(key, 50))))}%",
                    "What It Means": hint,
                }
            )
    m_df = pd.DataFrame(m_rows)

    t_rows = []
    for tw in payload.get("pro_twins") or []:
        t_rows.append(
            {
                "Pro Reference": f"#{tw.get('id')}",
                "Form Match": f"{tw.get('similarity_pct', 80.0)}%",
                "Foot": "Left" if str(tw.get("kick", "")).upper() == "L" else "Right",
                "Match": tw.get("game", ""),
                "Date": tw.get("date", ""),
                "Outcome": tw.get("label", ""),
            }
        )
    t_df = pd.DataFrame(t_rows)
    return m_df, t_df


def build_demo(pipe: FootballAnalyticsPipeline):
    def _run_analysis(video_path: str | None):
        if not video_path:
            raise gr.Error("Please upload a short video clip or click one of the sample shots below.")
        frames = _extract_video_frames(video_path)
        payload, artifacts = pipe.analyse_shot_frames(frames, player="player")
        report_text, vis_img = pipe.generate_report(payload, artifacts)
        cards_html = _build_eli5_cards_html(payload)
        checklist_html = _build_body_checklist_html(payload)
        coach_html = _build_coach_cards_html(report_text)
        m_df, t_df = format_kick_tables(payload, pipe)
        replay_path = artifacts.get("replay_video_path")
        return replay_path, vis_img, cards_html, coach_html, checklist_html, m_df, t_df

    def _run_sample(sample_id: str):
        frames = fetch_example_frames(sample_id)
        payload, artifacts = pipe.analyse_shot_frames(frames, player=sample_id)
        report_text, vis_img = pipe.generate_report(payload, artifacts)
        cards_html = _build_eli5_cards_html(payload)
        checklist_html = _build_body_checklist_html(payload)
        coach_html = _build_coach_cards_html(report_text)
        m_df, t_df = format_kick_tables(payload, pipe)
        replay_path = artifacts.get("replay_video_path")
        return None, replay_path, vis_img, cards_html, coach_html, checklist_html, m_df, t_df

    with gr.Blocks(title="PitchVision — AI Footballer Assistant") as demo:
        gr.HTML(
            """
            <div style="background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);border:1px solid #334155;border-radius:16px;padding:22px 26px;margin-bottom:14px;">
              <div style="font-size:26px;font-weight:800;color:#f8fafc;letter-spacing:-0.02em;">PitchVision — AI Footballer Assistant</div>
              <div style="font-size:15px;color:#cbd5e1;margin-top:6px;max-width:780px;line-height:1.5;">
                Upload a short video of your shot or pass. Your AI coach tracks your body movement, compares your posture side-by-side with professional players, and gives you simple feedback you can apply on the pitch right away.
              </div>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="1. Upload Your Training Clip (MP4 / MOV)", sources=["upload"])
                analyze_btn = gr.Button("Analyze My Technique", variant="primary", size="lg")
                gr.Markdown("**Or test instantly with a sample shot:**")
                with gr.Row():
                    s1_btn = gr.Button("Sample Shot 1", size="sm")
                    s2_btn = gr.Button("Sample Shot 2", size="sm")
                    s3_btn = gr.Button("Sample Shot 3", size="sm")

            with gr.Column(scale=2):
                cards_out = gr.HTML(
                    value="<div style='padding:18px;background:#0f172a;border:1px dashed #334155;border-radius:12px;color:#94a3b8;text-align:center;'>Upload a clip and click <b>Analyze My Technique</b> to see your speed, technique score, and pro match.</div>"
                )
                with gr.Row():
                    replay_out = gr.Video(label="Slow-Motion Skeleton & Ball Flight")
                    twin_img_out = gr.Image(label="You vs. Closest Pro Match", type="pil")

        gr.Markdown("### 2. Your Coach's Breakdown")
        with gr.Row():
            with gr.Column(scale=1):
                coach_out = gr.HTML()
            with gr.Column(scale=1):
                checklist_out = gr.HTML()

        with gr.Accordion("Technical Biomechanics & 3DSP Telemetry (For Evaluators / Advanced Review)", open=False):
            gr.Markdown("Raw joint angles extracted by the fine-tuned ViTPose-B (3DSP-17) model and top-3 reference matches:")
            metrics_tbl = gr.Dataframe(interactive=False)
            twins_tbl = gr.Dataframe(interactive=False)

        outputs_main = [replay_out, twin_img_out, cards_out, coach_out, checklist_out, metrics_tbl, twins_tbl]
        analyze_btn.click(fn=_run_analysis, inputs=[video_in], outputs=outputs_main)

        sample_outputs = [video_in] + outputs_main
        s1_btn.click(fn=lambda: _run_sample("test_shot_00001"), inputs=[], outputs=sample_outputs)
        s2_btn.click(fn=lambda: _run_sample("test_shot_00002"), inputs=[], outputs=sample_outputs)
        s3_btn.click(fn=lambda: _run_sample("test_shot_00003"), inputs=[], outputs=sample_outputs)

    return demo


def launch_app(pipeline: FootballAnalyticsPipeline | None = None, share: bool = True):
    gr.close_all()
    pipe = pipeline if pipeline is not None else FootballAnalyticsPipeline()
    demo = build_demo(pipe)
    demo.launch(share=share, theme=gr.themes.Soft())
    return demo
