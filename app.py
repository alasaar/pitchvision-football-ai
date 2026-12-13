import html
import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from football_pipeline import FootballAnalyticsPipeline, enable_pipeline_speedups, generate_tactical_demo_frames
import player_tracker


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


CUSTOM_CSS = """
.gradio-container {
    max-width: 1460px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.pv-media-frame video, .pv-media-frame .wrap, .pv-media-frame [data-testid="video"], .pv-media-frame img {
    object-fit: contain !important;
    max-height: 490px !important;
    width: 100% !important;
    background: #070b14 !important;
    border-radius: 10px !important;
}
"""


SKILL_MODES = {
    "Power Shot": {
        "desc": "Maximum ball velocity and straight knee extension through the laces.",
        "ranges": {
            "strike_knee": (150.0, 176.0, "150 - 176 deg"),
            "plant_knee": (122.0, 156.0, "122 - 156 deg"),
            "trunk_lean": (6.0, 23.0, "6 - 23 deg"),
            "backswing_knee": (55.0, 112.0, "55 - 112 deg"),
            "foot_speed": (17.5, 34.0, "17.5 - 34.0 torso/s"),
            "balance_arm": (60.0, 138.0, "60 - 138 deg"),
            "stance": (0.48, 1.15, "0.48 - 1.15 torso units"),
        },
    },
    "Curled / Finesse Finish": {
        "desc": "Inside-of-foot wrap around the ball with wider hip-open posture and controlled follow-through.",
        "ranges": {
            "strike_knee": (138.0, 168.0, "138 - 168 deg"),
            "plant_knee": (120.0, 155.0, "120 - 155 deg"),
            "trunk_lean": (10.0, 28.0, "10 - 28 deg"),
            "backswing_knee": (65.0, 122.0, "65 - 122 deg"),
            "foot_speed": (14.5, 28.0, "14.5 - 28.0 torso/s"),
            "balance_arm": (65.0, 145.0, "65 - 145 deg"),
            "stance": (0.52, 1.22, "0.52 - 1.22 torso units"),
        },
    },
    "Driven / Long Pass": {
        "desc": "Low, crisp trajectory with chest locked over the ball and firm ankle follow-through.",
        "ranges": {
            "strike_knee": (146.0, 174.0, "146 - 174 deg"),
            "plant_knee": (125.0, 158.0, "125 - 158 deg"),
            "trunk_lean": (4.0, 20.0, "4 - 20 deg"),
            "backswing_knee": (65.0, 120.0, "65 - 120 deg"),
            "foot_speed": (14.0, 27.0, "14.0 - 27.0 torso/s"),
            "balance_arm": (55.0, 130.0, "55 - 130 deg"),
            "stance": (0.45, 1.10, "0.45 - 1.10 torso units"),
        },
    },
    "First-Touch Control": {
        "desc": "Soft cushioning knee flexion and balanced torso to settle the ball out of your feet.",
        "ranges": {
            "strike_knee": (118.0, 152.0, "118 - 152 deg"),
            "plant_knee": (125.0, 160.0, "125 - 160 deg"),
            "trunk_lean": (5.0, 22.0, "5 - 22 deg"),
            "backswing_knee": (85.0, 145.0, "85 - 145 deg"),
            "foot_speed": (6.0, 16.5, "6.0 - 16.5 torso/s"),
            "balance_arm": (50.0, 130.0, "50 - 130 deg"),
            "stance": (0.40, 1.05, "0.40 - 1.05 torso units"),
        },
    },
    "Penalty / Set-Piece Strike": {
        "desc": "Repeatable plant-foot placement, controlled torso lean, and deceptive hip alignment.",
        "ranges": {
            "strike_knee": (148.0, 175.0, "148 - 175 deg"),
            "plant_knee": (124.0, 156.0, "124 - 156 deg"),
            "trunk_lean": (6.0, 22.0, "6 - 22 deg"),
            "backswing_knee": (60.0, 115.0, "60 - 115 deg"),
            "foot_speed": (16.0, 31.0, "16.0 - 31.0 torso/s"),
            "balance_arm": (58.0, 135.0, "58 - 135 deg"),
            "stance": (0.46, 1.12, "0.46 - 1.12 torso units"),
        },
    },
}


BASE_METRIC_META = [
    (
        "strike_knee",
        "Kicking Knee Extension at Impact",
        "deg",
        "How straight your kicking leg is at ball contact. Higher extension drives clean force through the ball.",
        "Strong knee snap at contact; power transfers cleanly into the ball.",
        "Knee remained bent at impact; snap your lower leg straighter toward the target.",
    ),
    (
        "plant_knee",
        "Standing Plant Knee Flexion",
        "deg",
        "Bend in your non-kicking standing knee when planting beside the ball. Absorbs approach momentum.",
        "Athletic plant-leg flexion stabilizes your base for hip rotation.",
        "Adjust plant-knee bend (avoid locking rigid or sinking too low) for cleaner hip rotation.",
    ),
    (
        "trunk_lean",
        "Upper-Body Trunk Lean Angle",
        "deg",
        "Sideways or backward torso tilt at contact. Chest over the ball keeps trajectory low and accurate.",
        "Balanced upper-body posture keeps the ball trajectory controlled.",
        "Torso tilted outside the target band; keep your chest slightly over the ball at contact.",
    ),
    (
        "backswing_knee",
        "Backswing Heel Fold Angle",
        "deg",
        "How tightly you fold your kicking heel back before swinging forward to load elastic quadriceps tension.",
        "Deep backswing wind-up stores strong elastic whip before contact.",
        "Backswing wind-up was compact; fold your heel closer toward your glutes for extra whip.",
    ),
    (
        "foot_speed",
        "Peak Kicking Foot Swing Speed",
        "torso/s",
        "Peak ankle velocity into the ball normalized by torso length so camera distance never distorts readings.",
        "Explosive lower-leg acceleration through the contact zone.",
        "Take a sharper final plant step and whip your lower leg faster through impact.",
    ),
    (
        "balance_arm",
        "Non-Kicking Balance Arm Angle",
        "deg",
        "Extension of your opposite arm away from your torso to counter-balance hip rotation.",
        "Active balance arm stabilizes upper-body rotation at contact.",
        "Extend your non-kicking arm wider as you plant to prevent falling off-balance.",
    ),
    (
        "stance",
        "Contact Stride Width (Plant-to-Kick)",
        "torso units",
        "Distance between your standing ankle and kicking ankle at impact, scaled to your torso height.",
        "Optimal stride spacing gives your kicking leg full swing clearance.",
        "Plant your standing foot roughly one boot-width beside the ball to avoid jamming your swing.",
    ),
]


def _extract_video_frames(video_path: str, max_frames: int = 48) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video. Please upload a valid MP4 or MOV clip.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    indices = set(np.linspace(0, total - 1, max_frames).astype(int).tolist()) if total > max_frames else None
    frames = []
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if indices is None or idx in indices:
            ok_ret, bgr = cap.retrieve()
            if ok_ret and bgr is not None:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap.release()
    if len(frames) < 8:
        raise ValueError("The clip is too short. Please upload a video that is at least 1 second long.")
    return frames


def _compute_skill_adjusted_score(payload: dict, skill_mode: str) -> tuple[float, str]:
    base_score = float(payload.get("strike_efficiency", {}).get("strike_index_100", 65.0))
    m = payload.get("metrics", {})
    ranges = SKILL_MODES.get(skill_mode, SKILL_MODES["Power Shot"])["ranges"]
    in_band = 0
    total = 0
    for key, (lo, hi, _) in ranges.items():
        if key in m:
            total += 1
            if lo <= float(m[key]) <= hi:
                in_band += 1
    band_pct = (in_band / max(total, 1)) * 100.0
    blended = round(0.65 * base_score + 0.35 * band_pct, 1)
    if blended >= 82.0:
        tier = "Pro-Caliber Form"
    elif blended >= 68.0:
        tier = "Match-Ready"
    elif blended >= 54.0:
        tier = "Developing Technique"
    else:
        tier = "Foundation Building"
    return blended, tier


def _build_executive_kpis_html(payload: dict, skill_mode: str) -> str:
    m = payload.get("metrics", {})
    p = payload.get("percentiles_vs_200_pros", {})
    twins = payload.get("pro_twins") or []
    kick_is_left = str(payload.get("kick", "R")).upper() == "L"
    kick_label = "Left Foot" if kick_is_left else "Right Foot"
    plant_label = "Right Foot" if kick_is_left else "Left Foot"
    strike_f = int(payload.get("strike_frame", 0)) + 1

    ball_mps = payload.get("ball_launch_speed_mps")
    if ball_mps is not None:
        kmh = round(float(ball_mps) * 3.6, 1)
        speed_val = f"{kmh} km/h"
        speed_sub = f"{ball_mps} m/s exit velocity (Pro avg: 95-115 km/h)"
        speed_pct = min(100, max(12, int(round((kmh / 115.0) * 100))))
    else:
        speed_val = "Occluded"
        speed_sub = "Ball exited frame immediately after contact"
        speed_pct = 50

    score_val, tier = _compute_skill_adjusted_score(payload, skill_mode)
    score_pct = min(100, max(8, int(round(score_val))))

    swing_val = m.get("foot_speed", 0.0)
    swing_p = round(float(p.get("foot_speed", 50.0)), 1)

    if twins:
        t0 = twins[0]
        sim_val = f"{t0.get('similarity_pct', 82.0)}%"
        sim_sub = html.escape(f"Pro #{t0.get('id')} • Dist {t0.get('distance')} vs {t0.get('median_db_distance')} median")
        sim_pct = min(100, max(10, int(round(float(t0.get("similarity_pct", 82.0))))))
    else:
        sim_val = "N/A"
        sim_sub = "No matching camera angle in pro database"
        sim_pct = 0

    return f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:14px;">
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.07em;color:#94a3b8;font-weight:700;">Ball Launch Speed</div>
        <div style="font-size:25px;font-weight:800;color:#38bdf8;margin:5px 0 3px 0;">{speed_val}</div>
        <div style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">{speed_sub}</div>
        <div style="height:5px;background:#1e293b;border-radius:999px;overflow:hidden;">
          <div style="width:{speed_pct}%;height:100%;background:#38bdf8;"></div>
        </div>
      </div>

      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span style="font-size:11px;text-transform:uppercase;letter-spacing:0.07em;color:#94a3b8;font-weight:700;">{html.escape(skill_mode)} Score</span>
          <span style="font-size:11px;color:#34d399;font-weight:700;">{html.escape(tier)}</span>
        </div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0 3px 0;">{score_val} <span style="font-size:14px;color:#94a3b8;font-weight:600;">/ 100</span></div>
        <div style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">Calibrated to {html.escape(skill_mode)} target bands</div>
        <div style="height:5px;background:#1e293b;border-radius:999px;overflow:hidden;">
          <div style="width:{score_pct}%;height:100%;background:#34d399;"></div>
        </div>
      </div>

      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span style="font-size:11px;text-transform:uppercase;letter-spacing:0.07em;color:#94a3b8;font-weight:700;">Peak Foot Swing Speed</span>
          <span style="font-size:11px;color:#a5b4fc;font-weight:700;">{swing_p}th pct</span>
        </div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0 3px 0;">{swing_val} <span style="font-size:13px;color:#94a3b8;font-weight:600;">torso/s</span></div>
        <div style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">Ankle whip velocity vs. 200 pro shots</div>
        <div style="height:5px;background:#1e293b;border-radius:999px;overflow:hidden;">
          <div style="width:{min(100, max(8, int(round(swing_p))))}%;height:100%;background:#818cf8;"></div>
        </div>
      </div>

      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span style="font-size:11px;text-transform:uppercase;letter-spacing:0.07em;color:#94a3b8;font-weight:700;">Pro Form Similarity</span>
          <span style="font-size:11px;color:#fbbf24;font-weight:700;">3DSP-17</span>
        </div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0 3px 0;">{sim_val}</div>
        <div style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">{sim_sub}</div>
        <div style="height:5px;background:#1e293b;border-radius:999px;overflow:hidden;">
          <div style="width:{sim_pct}%;height:100%;background:#fbbf24;"></div>
        </div>
      </div>

      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span style="font-size:11px;text-transform:uppercase;letter-spacing:0.07em;color:#94a3b8;font-weight:700;">Impact Identification</span>
          <span style="font-size:11px;color:#38bdf8;font-weight:700;">Frame {strike_f}</span>
        </div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0 3px 0;">{kick_label}</div>
        <div style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">Plant leg: {plant_label} (Viterbi locked)</div>
        <div style="height:5px;background:#1e293b;border-radius:999px;overflow:hidden;">
          <div style="width:100%;height:100%;background:#38bdf8;"></div>
        </div>
      </div>
    </div>
    """


def _build_all_metrics_grid_html(payload: dict, skill_mode: str) -> str:
    m = payload.get("metrics", {})
    p = payload.get("percentiles_vs_200_pros", {})
    ranges = SKILL_MODES.get(skill_mode, SKILL_MODES["Power Shot"])["ranges"]
    cards = []
    for key, title, unit, plain_desc, good_cue, fix_cue in BASE_METRIC_META:
        if key not in m:
            continue
        val = float(m[key])
        pct = round(float(p.get(key, 50.0)), 1)
        lo, hi, ideal_label = ranges[key]
        in_ideal = lo <= val <= hi
        status_label = f"Optimal for {skill_mode}" if in_ideal else "Adjustment Opportunity"
        status_color = "#34d399" if in_ideal else "#fbbf24"
        cue_text = good_cue if in_ideal else fix_cue
        bar_w = min(100, max(6, int(round(pct))))

        cards.append(
            f"""
            <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:15px 17px;display:flex;flex-direction:column;justify-content:space-between;">
              <div>
                <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:7px;">
                  <div style="font-size:14.5px;font-weight:700;color:#f8fafc;">{html.escape(title)}</div>
                  <span style="white-space:nowrap;font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;color:{status_color};border:1px solid {status_color};">
                    {html.escape(status_label)}
                  </span>
                </div>

                <div style="display:flex;align-items:baseline;gap:12px;margin-bottom:8px;flex-wrap:wrap;">
                  <span style="font-size:23px;font-weight:800;color:#f8fafc;">{val} <span style="font-size:12.5px;font-weight:600;color:#94a3b8;">{html.escape(unit)}</span></span>
                  <span style="font-size:12.5px;color:#38bdf8;font-weight:600;">{pct}th Pro Percentile</span>
                  <span style="font-size:12px;color:#94a3b8;">{html.escape(skill_mode)} Target: {html.escape(ideal_label)}</span>
                </div>

                <div style="height:5px;background:#1e293b;border-radius:999px;overflow:hidden;margin-bottom:9px;">
                  <div style="width:{bar_w}%;height:100%;background:{status_color};"></div>
                </div>

                <div style="font-size:12.5px;color:#cbd5e1;line-height:1.48;margin-bottom:8px;">
                  <strong style="color:#e2e8f0;">What this measures:</strong> {html.escape(plain_desc)}
                </div>
              </div>

              <div style="font-size:12.5px;color:{status_color};background:rgba(15,23,42,0.9);border:1px solid #1e293b;border-radius:8px;padding:8px 10px;line-height:1.45;">
                <strong>Coaching Verdict:</strong> {html.escape(cue_text)}
              </div>
            </div>
            """
        )

    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:13px;margin-top:8px;">'
        + "".join(cards)
        + "</div>"
    )


def _build_coach_plan_html(report_text: str) -> str:
    sections = []
    for block in str(report_text).split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if ":" in block:
            head, body = block.split(":", 1)
            sections.append((head.strip(), body.strip()))
        else:
            sections.append(("Qwen3-VL-8B Telemetry Translation", block))

    accents = ["#34d399", "#38bdf8", "#fbbf24"]
    cards = []
    for idx, (head, body) in enumerate(sections):
        col = accents[idx % len(accents)]
        cards.append(
            f"""
            <div style="background:#0b1120;border:1px solid #1e293b;border-left:4px solid {col};border-radius:10px;padding:13px 15px;margin-bottom:9px;">
              <div style="font-size:11.5px;text-transform:uppercase;letter-spacing:0.06em;font-weight:800;color:{col};margin-bottom:4px;">{html.escape(head)}</div>
              <div style="font-size:13.5px;color:#f1f5f9;line-height:1.52;">{html.escape(body)}</div>
            </div>
            """
        )
    return "".join(cards)


def _build_diagnostic_card_html(title: str, text: str) -> str:
    return f"""
    <div style="background:#0b1120;border:1px solid #1e293b;border-left:4px solid #818cf8;border-radius:10px;padding:14px 16px;margin-top:8px;">
      <div style="font-size:11.5px;text-transform:uppercase;letter-spacing:0.06em;font-weight:800;color:#a5b4fc;margin-bottom:5px;">
        Telemetry-Locked VLM Focus • {html.escape(title)}
      </div>
      <div style="font-size:13.5px;color:#f1f5f9;line-height:1.55;">
        {html.escape(text)}
      </div>
    </div>
    """


def _build_weak_foot_cards_html(sym: dict) -> str:
    return f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin-bottom:14px;">
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;color:#38bdf8;font-weight:700;">Left Foot Average ({sym['left_count']} clips)</div>
        <div style="font-size:24px;font-weight:800;color:#f8fafc;margin:5px 0;">{sym['left_score']} / 100</div>
        <div style="font-size:12px;color:#cbd5e1;">Ball: {sym['left_speed']} km/h • Swing: {sym['left_swing']} torso/s</div>
      </div>
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;color:#fbbf24;font-weight:700;">Right Foot Average ({sym['right_count']} clips)</div>
        <div style="font-size:24px;font-weight:800;color:#f8fafc;margin:5px 0;">{sym['right_score']} / 100</div>
        <div style="font-size:12px;color:#cbd5e1;">Ball: {sym['right_speed']} km/h • Swing: {sym['right_swing']} torso/s</div>
      </div>
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;color:#34d399;font-weight:700;">Bilateral Symmetry Index</div>
        <div style="font-size:24px;font-weight:800;color:#f8fafc;margin:5px 0;">{sym['symmetry_pct']}%</div>
        <div style="font-size:12px;color:#cbd5e1;">Focus Foot: {html.escape(sym['weak_foot'])}</div>
      </div>
    </div>
    <div style="background:#0b1120;border:1px solid #1e293b;border-left:4px solid #38bdf8;border-radius:10px;padding:13px 16px;margin-bottom:14px;font-size:13.5px;color:#f1f5f9;line-height:1.5;">
      <strong>Two-Footed Scouting Verdict:</strong> {html.escape(sym['verdict'])}
    </div>
    """


def _build_tactical_kpis_html(tp: dict) -> str:
    return f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:14px;">
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;color:#38bdf8;font-weight:700;">Voronoi Pitch Control</div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0;">{tp['home_pitch_control_pct']}% <span style="font-size:13px;color:#94a3b8;">vs {tp['away_pitch_control_pct']}%</span></div>
        <div style="font-size:12px;color:#cbd5e1;">Home vs. Away spatial dominance (105x68m)</div>
      </div>
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;color:#34d399;font-weight:700;">Projected 90-Min Work Rate</div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0;">{tp['projected_90min_km']} km</div>
        <div style="font-size:12px;color:#cbd5e1;">Clip distance covered: {tp['clip_distance_m']} m</div>
      </div>
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;color:#fbbf24;font-weight:700;">Peak Off-Ball Sprint</div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0;">{tp['peak_sprint_kmh']} km/h</div>
        <div style="font-size:12px;color:#cbd5e1;">High-intensity burst speed tracked</div>
      </div>
      <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;text-transform:uppercase;color:#a5b4fc;font-weight:700;">Team Shape Compactness</div>
        <div style="font-size:25px;font-weight:800;color:#f8fafc;margin:5px 0;">{tp['team_compactness_m']} m</div>
        <div style="font-size:12px;color:#cbd5e1;">{tp['home_players_detected']} Home vs {tp['away_players_detected']} Away tracked</div>
      </div>
    </div>
    """


def format_kick_tables(payload: dict, pipe: FootballAnalyticsPipeline, skill_mode: str = "Power Shot"):
    m = payload.get("metrics", {})
    p = payload.get("percentiles_vs_200_pros", {})
    ranges = SKILL_MODES.get(skill_mode, SKILL_MODES["Power Shot"])["ranges"]
    m_rows = []
    for key, title, unit, _, good_cue, fix_cue in BASE_METRIC_META:
        if key in m:
            val = float(m[key])
            pct = round(float(p.get(key, 50.0)), 1)
            lo, hi, ideal_label = ranges[key]
            in_ideal = lo <= val <= hi
            m_rows.append(
                {
                    "Biomechanical Metric": title,
                    "Your Value": f"{val} {unit}",
                    f"{skill_mode} Target": ideal_label,
                    "Percentile vs. 200 Pros": f"{pct}th",
                    "Status": "Optimal" if in_ideal else "Needs Adjustment",
                    "Plain-English Summary": good_cue if in_ideal else fix_cue,
                }
            )
    m_df = pd.DataFrame(m_rows)

    t_rows = []
    for rank_i, tw in enumerate(payload.get("pro_twins") or [], start=1):
        t_rows.append(
            {
                "Rank": f"#{rank_i}",
                "Pro Reference ID": f"#{tw.get('id')}",
                "Form Similarity": f"{tw.get('similarity_pct', 80.0)}%",
                "Pose Distance (vs. DB Median)": f"{tw.get('distance')} (median {tw.get('median_db_distance')})",
                "Kicking Foot": "Left" if str(tw.get("kick", "")).upper() == "L" else "Right",
                "Fixture": tw.get("game", ""),
                "Date": tw.get("date", ""),
                "Match Timestamp": tw.get("when", ""),
                "Shot Outcome": tw.get("label", ""),
            }
        )
    t_df = pd.DataFrame(t_rows)
    return m_df, t_df


def _refresh_progress_views(player_name: str, skill_mode: str, scope: str = "Current Profile"):
    query_name = "all" if scope == "All Logged Sessions" else player_name
    df = player_tracker.load_sessions(query_name)
    sym = player_tracker.compute_weak_foot_summary(df)
    wf_html = _build_weak_foot_cards_html(sym)
    chart_img = player_tracker.render_progression_chart(df)
    plan_df = player_tracker.generate_7day_training_plan(df, skill_mode=skill_mode)
    hist_df = df.iloc[::-1].reset_index(drop=True) if not df.empty else df
    return wf_html, chart_img, plan_df, hist_df


def build_demo(pipe: FootballAnalyticsPipeline):
    def _execute_clip(frames: list[Image.Image], label_tag: str, player_name: str, skill_mode: str, scope: str):
        payload, artifacts = pipe.analyse_shot_frames(frames, player=label_tag)
        report_text, vis_img = pipe.generate_report(payload, artifacts)
        twins_gallery = pipe.render_top3_twin_gallery(payload, artifacts, primary_pair_img=vis_img)
        adj_score, _ = _compute_skill_adjusted_score(payload, skill_mode)
        player_tracker.log_session(
            payload,
            player_name=player_name,
            skill_mode=skill_mode,
            adjusted_score=adj_score,
        )
        kpi_html = _build_executive_kpis_html(payload, skill_mode)
        coach_html = _build_coach_plan_html(report_text)
        default_diag = pipe.run_structured_diagnostic("power", payload, artifacts, skill_mode)
        diag_html = _build_diagnostic_card_html("Shot Power & Kinetic Chain", default_diag)
        metrics_grid_html = _build_all_metrics_grid_html(payload, skill_mode)
        m_df, t_df = format_kick_tables(payload, pipe, skill_mode)
        replay_path = artifacts.get("replay_video_path")
        wf_html, chart_img, plan_df, hist_df = _refresh_progress_views(player_name, skill_mode, scope)

        state_bundle = {"payload": payload, "artifacts": artifacts, "skill_mode": skill_mode}
        return (
            state_bundle,
            kpi_html,
            vis_img,
            replay_path,
            coach_html,
            diag_html,
            twins_gallery,
            t_df,
            metrics_grid_html,
            m_df,
            wf_html,
            chart_img,
            plan_df,
            hist_df,
        )

    def _run_analysis(video_path: str | None, player_name: str, skill_mode: str, scope: str):
        if not video_path:
            raise gr.Error("Upload a video clip on the left or select one of the 3 Pro Demo Clips.")
        frames = _extract_video_frames(video_path)
        return _execute_clip(frames, player_name or "player", player_name or "Player 1", skill_mode, scope)

    def _run_sample(sample_id: str, player_name: str, skill_mode: str, scope: str):
        frames = fetch_example_frames(sample_id)
        out = _execute_clip(frames, sample_id, player_name or "Player 1", skill_mode, scope)
        return (None,) + out

    def _run_preset(preset_key: str, title: str, state_bundle: dict | None, skill_mode: str):
        if not state_bundle or not state_bundle.get("payload"):
            return _build_diagnostic_card_html(title, "Analyze a clip first to unlock telemetry-locked diagnostics.")
        txt = pipe.run_structured_diagnostic(
            preset_key=preset_key,
            payload=state_bundle["payload"],
            artifacts=state_bundle.get("artifacts"),
            skill_mode=skill_mode,
        )
        return _build_diagnostic_card_html(title, txt)

    def _run_tactical(match_video_path: str | None, focus_team: str):
        if match_video_path:
            frames = _extract_video_frames(match_video_path, max_frames=32)
        else:
            frames = generate_tactical_demo_frames(24)
        tp, radar_img, tac_report = pipe.analyse_match_clip(frames, focus_team=focus_team)
        kpi_html = _build_tactical_kpis_html(tp)
        rep_html = _build_coach_plan_html(tac_report)
        pos_rows = []
        for idx, pt in enumerate(tp.get("home_positions_m", [])[:11], start=1):
            pos_rows.append({"Team": "Home", "Player": f"H{idx}", "Pitch X (m)": round(pt[0], 1), "Pitch Y (m)": round(pt[1], 1)})
        for idx, pt in enumerate(tp.get("away_positions_m", [])[:11], start=1):
            pos_rows.append({"Team": "Away", "Player": f"A{idx}", "Pitch X (m)": round(pt[0], 1), "Pitch Y (m)": round(pt[1], 1)})
        return kpi_html, radar_img, rep_html, pd.DataFrame(pos_rows)

    def _clear_history_btn(player_name: str, skill_mode: str, scope: str = "Current Profile"):
        player_tracker.clear_sessions()
        return _refresh_progress_views(player_name, skill_mode, scope)

    init_wf, init_chart, init_plan, init_hist = _refresh_progress_views("Player 1", "Power Shot", "Current Profile")

    with gr.Blocks(title="PitchVision — Complete AI Footballer Assistant") as demo:
        clip_state = gr.State({})

        gr.HTML(
            """
            <div style="background:#0b1120;border:1px solid #1e293b;border-radius:14px;padding:18px 22px;margin-bottom:14px;">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;">
                <div>
                  <div style="font-size:11.5px;text-transform:uppercase;letter-spacing:0.08em;color:#38bdf8;font-weight:700;margin-bottom:3px;">Full-Stack AI Footballer Assistant • Biomechanics, Progression & Tactics</div>
                  <div style="font-size:24px;font-weight:800;color:#f8fafc;letter-spacing:-0.02em;">PitchVision Performance Studio</div>
                  <div style="font-size:13.5px;color:#cbd5e1;margin-top:4px;max-width:820px;line-height:1.48;">
                    Computer vision extracts 3DSP-17 kinematics and matches your Top-3 Pro Twins visually, while Qwen3-VL-8B-Instruct translates raw telemetry and impact pixels into human-readable coaching.
                  </div>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:6px;max-width:440px;justify-content:flex-end;">
                  <span style="font-size:11px;padding:4px 8px;border-radius:6px;background:#111827;border:1px solid #334155;color:#cbd5e1;font-weight:600;">YOLO26l + BoT-SORT</span>
                  <span style="font-size:11px;padding:4px 8px;border-radius:6px;background:#111827;border:1px solid #334155;color:#cbd5e1;font-weight:600;">ViTPose-B (3DSP-17)</span>
                  <span style="font-size:11px;padding:4px 8px;border-radius:6px;background:#111827;border:1px solid #334155;color:#cbd5e1;font-weight:600;">2nd-Order Viterbi</span>
                  <span style="font-size:11px;padding:4px 8px;border-radius:6px;background:#111827;border:1px solid #334155;color:#cbd5e1;font-weight:600;">SigLIP + Homography</span>
                  <span style="font-size:11px;padding:4px 8px;border-radius:6px;background:#111827;border:1px solid #334155;color:#cbd5e1;font-weight:600;">Qwen3-VL-8B Telemetry Translator</span>
                </div>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("1. Technical Strike & Skill Lab"):
                with gr.Row():
                    with gr.Column(scale=3):
                        player_name_in = gr.Textbox(label="Player Profile Name", value="Player 1")
                        skill_mode_in = gr.Dropdown(
                            label="Training Skill Focus",
                            choices=list(SKILL_MODES.keys()),
                            value="Power Shot",
                        )
                        video_in = gr.Video(
                            label="Upload Training Clip (MP4 / MOV)",
                            sources=["upload"],
                            elem_classes=["pv-media-frame"],
                        )
                        analyze_btn = gr.Button("Analyze My Technique", variant="primary", size="lg")

                        gr.Markdown("**Quick 1-Click Pro Benchmark Clips:**")
                        with gr.Row():
                            s1_btn = gr.Button("Pro Shot 1", size="sm")
                            s2_btn = gr.Button("Pro Shot 2", size="sm")
                            s3_btn = gr.Button("Pro Shot 3", size="sm")

                        gr.HTML(
                            """
                            <div style="background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:13px 15px;margin-top:10px;font-size:12px;color:#cbd5e1;line-height:1.5;">
                              <div style="font-weight:800;color:#f8fafc;margin-bottom:5px;text-transform:uppercase;font-size:11px;">Quick Guide & Overlay Legend</div>
                              <div><span style="color:#fb923c;font-weight:800;">● Orange:</span> Kicking leg & post-impact ball flight</div>
                              <div><span style="color:#4ade80;font-weight:800;">● Green:</span> Standing plant leg</div>
                              <div><span style="color:#facc15;font-weight:800;">● Gold Frame:</span> Exact ball contact frame</div>
                              <div style="margin-top:6px;color:#94a3b8;">Every run logs automatically to Tab 2 for progression & weak-foot tracking.</div>
                            </div>
                            """
                        )

                    with gr.Column(scale=9):
                        kpi_out = gr.HTML(
                            value="<div style='padding:20px;background:#0b1120;border:1px dashed #334155;border-radius:12px;color:#94a3b8;text-align:center;font-size:14px;'>Select your skill focus, upload a video clip (or click Pro Shot 1-3), and run the analysis to inspect your Top-3 Pro Twins visually, all 7 biomechanical metrics, and Qwen3-VL-8B telemetry translation.</div>"
                        )

                        with gr.Row():
                            with gr.Column(scale=6):
                                twin_img_out = gr.Image(
                                    label="Impact Frame Comparison: You vs. #1 Pro Twin",
                                    type="pil",
                                    elem_classes=["pv-media-frame"],
                                )
                            with gr.Column(scale=6):
                                replay_out = gr.Video(
                                    label="Slow-Motion AI Skeleton & Ball Flight Replay (Native Aspect Ratio)",
                                    elem_classes=["pv-media-frame"],
                                )

                        with gr.Row():
                            with gr.Column(scale=6):
                                gr.Markdown("### Qwen3-VL-8B Telemetry-to-Coaching Synthesis")
                                gr.HTML("<div style='font-size:12px;color:#94a3b8;margin-bottom:6px;'>Converts your raw 3DSP-17 angles, pro percentiles, and impact frame pixels into human-readable coaching.</div>")
                                coach_out = gr.HTML()
                            with gr.Column(scale=6):
                                gr.Markdown("### Guided Biomechanical Deep-Dives (Telemetry-Locked)")
                                gr.HTML("<div style='font-size:12px;color:#94a3b8;margin-bottom:6px;'>One-click VLM focus lenses strictly grounded in your verified measurements (zero off-topic hallucination).</div>")
                                with gr.Row():
                                    d_power_btn = gr.Button("Shot Power & Kinetic Chain", size="sm", variant="secondary")
                                    d_traj_btn = gr.Button("Ball Trajectory & Contact", size="sm", variant="secondary")
                                with gr.Row():
                                    d_gap_btn = gr.Button("Gap vs. Pro Twin #1", size="sm", variant="secondary")
                                    d_drill_btn = gr.Button("Targeted Solo Wall Drill", size="sm", variant="secondary")
                                diag_out = gr.HTML()

                gr.Markdown("### Visual Top-3 Pro Twin Matches (Annotated 3DSP-17 Impact Frames)")
                twins_gallery_out = gr.Gallery(
                    label="Side-by-Side Pro Reference Poses (No Match Searching Needed)",
                    columns=3,
                    rows=1,
                    height=330,
                    object_fit="contain",
                )
                twins_tbl = gr.Dataframe(interactive=False)

                gr.Markdown("### Complete 7-Point Biomechanical Breakdown (Plain-English Explanations & Skill Targets)")
                metrics_grid_out = gr.HTML()

            with gr.Tab("2. Player Progress, Weak-Foot Symmetry & 7-Day Plan"):
                with gr.Row():
                    prog_scope_in = gr.Radio(
                        label="History Scope",
                        choices=["Current Profile", "All Logged Sessions"],
                        value="Current Profile",
                    )
                    refresh_prog_btn = gr.Button("Refresh Player Stats", variant="secondary", size="sm")
                    clear_prog_btn = gr.Button("Reset Session History", size="sm")

                wf_cards_out = gr.HTML(value=init_wf)
                prog_chart_out = gr.Image(value=init_chart, label="Longitudinal Progression Curves", type="pil")

                gr.Markdown("### Adaptive 7-Day Solo & Partner Training Micro-Cycle")
                plan_tbl_out = gr.Dataframe(value=init_plan, interactive=False)

                gr.Markdown("### Logged Session History (SQLite Telemetry)")
                hist_tbl_out = gr.Dataframe(value=init_hist, interactive=False)

            with gr.Tab("3. Match Tactics, Pitch Heatmap & Voronoi Control"):
                with gr.Row():
                    with gr.Column(scale=4):
                        match_video_in = gr.Video(
                            label="Upload Sideline / Broadcast Match Clip (Optional)",
                            sources=["upload"],
                            elem_classes=["pv-media-frame"],
                        )
                        focus_team_in = gr.Radio(
                            label="Tracked Team Focus",
                            choices=["Home", "Away"],
                            value="Home",
                        )
                        run_tac_btn = gr.Button("Analyze Match Tactics & Pitch Control", variant="primary")
                        run_tac_demo_btn = gr.Button("Run 1-Click 11v11 Tactical Demo", variant="secondary")

                    with gr.Column(scale=8):
                        tac_kpi_out = gr.HTML(
                            value="<div style='padding:18px;background:#0b1120;border:1px dashed #334155;border-radius:12px;color:#94a3b8;text-align:center;'>Upload a wide-angle match clip or click <b>Run 1-Click 11v11 Tactical Demo</b> to compute 105x68m Voronoi space control, work-rate distance, and sprint telemetry.</div>"
                        )
                        with gr.Row():
                            with gr.Column(scale=7):
                                tac_radar_out = gr.Image(
                                    label="2D Tactical Pitch Radar & Voronoi Spatial Control (105m x 68m)",
                                    type="pil",
                                    elem_classes=["pv-media-frame"],
                                )
                            with gr.Column(scale=5):
                                gr.Markdown("### Tactical Coach Assessment")
                                tac_report_out = gr.HTML()

                gr.Markdown("### Tracked Pitch Coordinates (105m x 68m Homography Plane)")
                tac_pos_tbl = gr.Dataframe(interactive=False)

            with gr.Tab("4. Evaluator Telemetry & Benchmark Matrix"):
                gr.Markdown("Exportable biomechanical telemetry extracted by **YOLO26l + BoT-SORT**, fine-tuned **ViTPose-B (3DSP-17)** with 2nd-order Viterbi leg-chirality stabilization, and **Qwen3-VL-8B-Instruct**:")
                metrics_tbl = gr.Dataframe(interactive=False)

        outputs_main = [
            clip_state,
            kpi_out,
            twin_img_out,
            replay_out,
            coach_out,
            diag_out,
            twins_gallery_out,
            twins_tbl,
            metrics_grid_out,
            metrics_tbl,
            wf_cards_out,
            prog_chart_out,
            plan_tbl_out,
            hist_tbl_out,
        ]
        analyze_btn.click(
            fn=_run_analysis,
            inputs=[video_in, player_name_in, skill_mode_in, prog_scope_in],
            outputs=outputs_main,
        )

        sample_outputs = [video_in] + outputs_main
        s1_btn.click(fn=lambda p, s, sc: _run_sample("test_shot_00001", p, s, sc), inputs=[player_name_in, skill_mode_in, prog_scope_in], outputs=sample_outputs)
        s2_btn.click(fn=lambda p, s, sc: _run_sample("test_shot_00002", p, s, sc), inputs=[player_name_in, skill_mode_in, prog_scope_in], outputs=sample_outputs)
        s3_btn.click(fn=lambda p, s, sc: _run_sample("test_shot_00003", p, s, sc), inputs=[player_name_in, skill_mode_in, prog_scope_in], outputs=sample_outputs)

        d_power_btn.click(fn=lambda st, sk: _run_preset("power", "Shot Power & Kinetic Chain", st, sk), inputs=[clip_state, skill_mode_in], outputs=[diag_out])
        d_traj_btn.click(fn=lambda st, sk: _run_preset("trajectory", "Ball Trajectory & Contact", st, sk), inputs=[clip_state, skill_mode_in], outputs=[diag_out])
        d_gap_btn.click(fn=lambda st, sk: _run_preset("pro_gap", "Gap vs. Pro Twin #1", st, sk), inputs=[clip_state, skill_mode_in], outputs=[diag_out])
        d_drill_btn.click(fn=lambda st, sk: _run_preset("drill", "Targeted Solo Wall Drill", st, sk), inputs=[clip_state, skill_mode_in], outputs=[diag_out])

        refresh_prog_btn.click(
            fn=_refresh_progress_views,
            inputs=[player_name_in, skill_mode_in, prog_scope_in],
            outputs=[wf_cards_out, prog_chart_out, plan_tbl_out, hist_tbl_out],
        )
        prog_scope_in.change(
            fn=_refresh_progress_views,
            inputs=[player_name_in, skill_mode_in, prog_scope_in],
            outputs=[wf_cards_out, prog_chart_out, plan_tbl_out, hist_tbl_out],
        )
        clear_prog_btn.click(
            fn=_clear_history_btn,
            inputs=[player_name_in, skill_mode_in, prog_scope_in],
            outputs=[wf_cards_out, prog_chart_out, plan_tbl_out, hist_tbl_out],
        )

        run_tac_btn.click(
            fn=_run_tactical,
            inputs=[match_video_in, focus_team_in],
            outputs=[tac_kpi_out, tac_radar_out, tac_report_out, tac_pos_tbl],
        )
        run_tac_demo_btn.click(
            fn=lambda ft: _run_tactical(None, ft),
            inputs=[focus_team_in],
            outputs=[tac_kpi_out, tac_radar_out, tac_report_out, tac_pos_tbl],
        )

    return demo


def launch_app(pipeline: FootballAnalyticsPipeline | None = None, share: bool = True):
    gr.close_all()
    pipe = pipeline if pipeline is not None else FootballAnalyticsPipeline()
    enable_pipeline_speedups(pipe)
    demo = build_demo(pipe)
    demo.launch(share=share, theme=gr.themes.Soft(), css=CUSTOM_CSS)
    return demo
