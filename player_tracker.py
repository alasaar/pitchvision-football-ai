from datetime import datetime
import io
import sqlite3
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


DB_PATH = Path("/kaggle/working/pitchvision-football-ai/player_sessions.db")


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS kick_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            player_name TEXT NOT NULL,
            skill_mode TEXT NOT NULL,
            kick_foot TEXT NOT NULL,
            score_100 REAL NOT NULL,
            ball_kmh REAL,
            foot_speed REAL NOT NULL,
            strike_knee REAL NOT NULL,
            plant_knee REAL NOT NULL,
            trunk_lean REAL NOT NULL,
            backswing_knee REAL NOT NULL,
            balance_arm REAL NOT NULL,
            stance REAL NOT NULL,
            top_pro_id TEXT,
            top_pro_sim REAL
        )
        """
    )
    conn.commit()
    return conn


def log_session(
    payload: dict,
    player_name: str = "Player 1",
    skill_mode: str = "Power Shot",
    adjusted_score: float | None = None,
    db_path: Path = DB_PATH,
) -> int:
    m = payload.get("metrics", {})
    eff = payload.get("strike_efficiency", {})
    twins = payload.get("pro_twins") or []
    kick_foot = "Left" if str(payload.get("kick", "R")).upper() == "L" else "Right"
    ball_mps = payload.get("ball_launch_speed_mps")
    ball_kmh = round(float(ball_mps) * 3.6, 1) if ball_mps is not None else None
    score_val = round(float(adjusted_score if adjusted_score is not None else eff.get("strike_index_100", 0.0)), 1)
    top_id = str(twins[0].get("id")) if twins else ""
    top_sim = float(twins[0].get("similarity_pct", 0.0)) if twins else 0.0

    conn = _connect(db_path)
    cur = conn.execute(
        """
        INSERT INTO kick_sessions (
            created_at, player_name, skill_mode, kick_foot, score_100, ball_kmh,
            foot_speed, strike_knee, plant_knee, trunk_lean, backswing_knee,
            balance_arm, stance, top_pro_id, top_pro_sim
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            str(player_name or "Player 1").strip(),
            str(skill_mode),
            kick_foot,
            score_val,
            ball_kmh,
            float(m.get("foot_speed", 0.0)),
            float(m.get("strike_knee", 0.0)),
            float(m.get("plant_knee", 0.0)),
            float(m.get("trunk_lean", 0.0)),
            float(m.get("backswing_knee", 0.0)),
            float(m.get("balance_arm", 0.0)),
            float(m.get("stance", 0.0)),
            top_id,
            top_sim,
        ),
    )
    conn.commit()
    row_id = int(cur.lastrowid)
    conn.close()
    return row_id


def load_sessions(player_name: str | None = None, db_path: Path = DB_PATH) -> pd.DataFrame:
    conn = _connect(db_path)
    if player_name and str(player_name).strip() and str(player_name).strip().lower() != "all":
        df = pd.read_sql_query(
            "SELECT * FROM kick_sessions WHERE LOWER(player_name) = LOWER(?) ORDER BY id ASC",
            conn,
            params=(str(player_name).strip(),),
        )
    else:
        df = pd.read_sql_query("SELECT * FROM kick_sessions ORDER BY id ASC", conn)
    conn.close()
    return df


def clear_sessions(db_path: Path = DB_PATH) -> None:
    conn = _connect(db_path)
    conn.execute("DELETE FROM kick_sessions")
    conn.commit()
    conn.close()


def compute_weak_foot_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "has_both": False,
            "left_count": 0,
            "right_count": 0,
            "left_score": 0.0,
            "right_score": 0.0,
            "left_speed": 0.0,
            "right_speed": 0.0,
            "left_swing": 0.0,
            "right_swing": 0.0,
            "symmetry_pct": 0.0,
            "weak_foot": "Unknown",
            "verdict": "Analyze at least one Left-foot clip and one Right-foot clip to unlock bilateral weak-foot symmetry diagnostics.",
        }

    l_df = df[df["kick_foot"] == "Left"]
    r_df = df[df["kick_foot"] == "Right"]
    l_cnt, r_cnt = int(len(l_df)), int(len(r_df))
    l_score = round(float(l_df["score_100"].mean()), 1) if l_cnt else 0.0
    r_score = round(float(r_df["score_100"].mean()), 1) if r_cnt else 0.0
    l_spd = round(float(l_df["ball_kmh"].dropna().mean()), 1) if l_cnt and not l_df["ball_kmh"].dropna().empty else 0.0
    r_spd = round(float(r_df["ball_kmh"].dropna().mean()), 1) if r_cnt and not r_df["ball_kmh"].dropna().empty else 0.0
    l_swg = round(float(l_df["foot_speed"].mean()), 1) if l_cnt else 0.0
    r_swg = round(float(r_df["foot_speed"].mean()), 1) if r_cnt else 0.0

    if l_cnt > 0 and r_cnt > 0:
        hi = max(l_score, r_score, 1.0)
        lo = min(l_score, r_score)
        sym_pct = round((lo / hi) * 100.0, 1)
        weak = "Left Foot" if l_score < r_score else "Right Foot"
        gap = round(abs(r_score - l_score), 1)
        verdict = (
            f"Your {weak} trails your dominant side by {gap} technique points ({sym_pct}% bilateral symmetry). "
            f"Dedicate 20% of solo wall-pass reps to planting with your dominant foot and locking your {weak.lower()} ankle at impact."
            if gap >= 4.0
            else f"Elite two-footed balance ({sym_pct}% symmetry): your Left ({l_score}/100) and Right ({r_score}/100) strikes are nearly equal."
        )
        return {
            "has_both": True,
            "left_count": l_cnt,
            "right_count": r_cnt,
            "left_score": l_score,
            "right_score": r_score,
            "left_speed": l_spd,
            "right_speed": r_spd,
            "left_swing": l_swg,
            "right_swing": r_swg,
            "symmetry_pct": sym_pct,
            "weak_foot": weak,
            "verdict": verdict,
        }

    recorded = "Left Foot" if l_cnt > 0 else "Right Foot"
    missing = "Right Foot" if l_cnt > 0 else "Left Foot"
    return {
        "has_both": False,
        "left_count": l_cnt,
        "right_count": r_cnt,
        "left_score": l_score,
        "right_score": r_score,
        "left_speed": l_spd,
        "right_speed": r_spd,
        "left_swing": l_swg,
        "right_swing": r_swg,
        "symmetry_pct": 0.0,
        "weak_foot": missing,
        "verdict": f"You have logged {max(l_cnt, r_cnt)} {recorded} strike(s). Upload 1 {missing} clip to compare bilateral power and posture.",
    }


def render_progression_chart(df: pd.DataFrame) -> Image.Image:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=110)
    fig.patch.set_facecolor("#0b1120")
    for ax in axes:
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    if df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No logged sessions yet", color="#94a3b8", ha="center", va="center", fontsize=11)
        axes[0].set_title("Technique Score Progression", color="#f8fafc", fontsize=11, fontweight="bold")
        axes[1].set_title("Swing Speed & Ball Velocity", color="#f8fafc", fontsize=11, fontweight="bold")
    else:
        n = len(df)
        x = np.arange(1, n + 1)
        axes[0].axhline(75.0, color="#64748b", linestyle=":", linewidth=1.4, label="Pro Median Benchmark (75)")
        axes[0].plot(x, df["score_100"], color="#34d399", marker="o", linewidth=2.4, label="Technique Score (/100)")
        for foot, col in [("Left", "#38bdf8"), ("Right", "#fbbf24")]:
            sub = df[df["kick_foot"] == foot]
            if not sub.empty:
                idx_pts = [df.index.get_loc(i) + 1 for i in sub.index]
                axes[0].scatter(idx_pts, sub["score_100"], color=col, s=65, zorder=5, label=f"{foot} Foot")
        axes[0].set_ylim(0, 105)
        axes[0].set_xlim(0.5, max(2.2, n + 0.5))
        axes[0].set_xticks(np.arange(1, max(2, n) + 1))
        axes[0].set_xlabel("Session #", color="#94a3b8", fontsize=9)
        axes[0].set_ylabel("Score (/100)", color="#94a3b8", fontsize=9)
        axes[0].set_title("Technique Score Over Time (By Foot)", color="#f8fafc", fontsize=11, fontweight="bold")
        if n == 1:
            axes[0].annotate(
                "1 session logged — analyze 1 more clip to connect trend curve",
                xy=(1, float(df["score_100"].iloc[0])),
                xytext=(1.08, min(92.0, float(df["score_100"].iloc[0]) + 16.0)),
                color="#cbd5e1",
                fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0),
            )
        axes[0].legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8, loc="lower right")

        axes[1].axhline(21.5, color="#64748b", linestyle=":", linewidth=1.4, label="Pro Median Swing (21.5 torso/s)")
        axes[1].plot(x, df["foot_speed"], color="#818cf8", marker="s", linewidth=2.4, label="Swing Speed (torso/s)")
        valid_spd = df.dropna(subset=["ball_kmh"])
        if not valid_spd.empty:
            idx_s = [df.index.get_loc(i) + 1 for i in valid_spd.index]
            axes[1].plot(idx_s, valid_spd["ball_kmh"], color="#38bdf8", marker="^", linewidth=2.0, label="Ball Speed (km/h)")
        axes[1].set_xlim(0.5, max(2.2, n + 0.5))
        axes[1].set_xticks(np.arange(1, max(2, n) + 1))
        axes[1].set_xlabel("Session #", color="#94a3b8", fontsize=9)
        axes[1].set_ylabel("Speed", color="#94a3b8", fontsize=9)
        axes[1].set_title("Swing Whip & Ball Launch Speed", color="#f8fafc", fontsize=11, fontweight="bold")
        axes[1].legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8, loc="lower right")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_7day_training_plan(df: pd.DataFrame, skill_mode: str = "Power Shot") -> pd.DataFrame:
    sym = compute_weak_foot_summary(df)
    weak_foot = sym["weak_foot"] if sym["weak_foot"] in ("Left Foot", "Right Foot") else "Non-Dominant Foot"

    focus_drill = "Explosive Plant-Step & Lower-Leg Whip Strikes (3x8 reps)"
    if not df.empty:
        latest = df.iloc[-1]
        if float(latest["strike_knee"]) < 148.0:
            focus_drill = "Laces-Through Knee-Extension Strikes (3x10 reps focusing on straight leg snap)"
        elif float(latest["trunk_lean"]) > 24.0:
            focus_drill = "Chest-Over-Ball Low Driven Finishes (3x10 reps keeping head over contact)"
        elif float(latest["backswing_knee"]) > 115.0:
            focus_drill = "Heel-to-Glute Elastic Wind-Up Strikes (3x8 reps with deep backswing)"

    rows = [
        {"Day": "Day 1 (Mon)", "Session Theme": f"{skill_mode} Mechanics", "Primary Drill & Volume": focus_drill, "Coaching Cue": "Film 3 reps from side view to verify posture"},
        {"Day": "Day 2 (Tue)", "Session Theme": "Two-Footed Balance", "Primary Drill & Volume": f"One-Touch Wall Passes with {weak_foot} (4x25 touches)", "Coaching Cue": "Lock ankle firm and plant standing foot 1 boot-width beside ball"},
        {"Day": "Day 3 (Wed)", "Session Theme": "Explosive Approach & Agility", "Primary Drill & Volume": "5m Sprint + Deceleration Plant + First-Time Strike (3x6 reps)", "Coaching Cue": "Sink plant-knee to 135 deg to absorb momentum before hip rotation"},
        {"Day": "Day 4 (Thu)", "Session Theme": "Active Recovery & Mobility", "Primary Drill & Volume": "Hip Flexor Opening, Thoracic Rotation & Single-Leg Balance (25 min)", "Coaching Cue": "Hold 30s single-leg balance eyes closed to sharpen plant stability"},
        {"Day": "Day 5 (Fri)", "Session Theme": "Game-Speed Finishing", "Primary Drill & Volume": f"Touch Out of Feet + {skill_mode} Under 2-Second Clock (3x8 reps)", "Coaching Cue": "Scan target before touch; keep non-kicking arm wide for balance"},
        {"Day": "Day 6 (Sat)", "Session Theme": "Match / Small-Sided Application", "Primary Drill & Volume": "7v7 or 11v11 Match Play — Track 5+ Pre-Receive Shoulder Scans", "Coaching Cue": "Angle first touch into open space away from nearest defender"},
        {"Day": "Day 7 (Sun)", "Session Theme": "AI Video Benchmark Check", "Primary Drill & Volume": "Record 2 Dominant + 2 Weak-Foot Strikes & Upload to PitchVision", "Coaching Cue": "Compare Technique Score & Ball km/h against Day 1 baseline"},
    ]
    return pd.DataFrame(rows)
