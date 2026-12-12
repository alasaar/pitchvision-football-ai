import datetime as _dt
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.signal import savgol_filter
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    VitPoseConfig,
    VitPoseForPoseEstimation,
)
from ultralytics import YOLO
import shutil
import subprocess
import tempfile

INPUT_W, INPUT_H = 192, 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FPS = 25.0

KP_NAMES = [
    "Center_Hips", "L_Hip", "L_Knee", "L_Ankle", "R_Hip", "R_Knee", "R_Ankle",
    "Center_Body", "Center_Shoulder", "Neck", "Head",
    "R_Shoulder", "R_Elbow", "R_Wrist", "L_Shoulder", "L_Elbow", "L_Wrist",
]
EXACT = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]
FLIP = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
FLIP_INV = [FLIP.index(j) for j in range(17)]
SKELETON = [
    (0, 7), (7, 8), (8, 9), (9, 10),
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (8, 14), (14, 15), (15, 16),
    (8, 11), (11, 12), (12, 13),
]
C_HIP, L_HIP, L_KNEE, L_ANK, R_HIP, R_KNEE, R_ANK = 0, 1, 2, 3, 4, 5, 6
C_SH, R_SH, R_EL, L_SH, L_EL = 8, 11, 12, 14, 15
MOTION_WINDOW = (-4, 3)

METRICS = {
    "backswing_knee": ("Backswing knee angle", "deg", "smallest kicking-knee angle before the strike (smaller = leg more loaded)"),
    "strike_knee":    ("Strike knee angle",    "deg", "kicking-knee angle at the strike (larger = leg extended through the ball)"),
    "plant_knee":     ("Plant knee angle",     "deg", "support-leg knee angle at the strike (180 = locked straight)"),
    "trunk_lean":     ("Trunk lean",           "deg", "torso tilt from vertical at the strike"),
    "balance_arm":    ("Balance arm",          "deg", "opposite-arm abduction from the torso at the strike"),
    "stance":         ("Stance width",         "torso", "ankle separation at the strike, in torso lengths"),
    "foot_speed":     ("Foot speed",           "torso/s", "peak kicking-ankle speed relative to the hips"),
}

RULES = {
    "backswing_knee": ("low", None, "Short backswing: bend the kicking knee more before you strike to load the leg; it is the main source of power."),
    "strike_knee":    ("low", None, "Kicking leg still bent at contact: extend the knee through the ball for a cleaner, firmer strike."),
    "plant_knee":     ("both", "Plant leg is very bent: you may be over-reaching for the ball; plant closer to it.",
                       "Plant leg is locked straight: keep a slight bend in the support knee for balance and control."),
    "trunk_lean":     ("high", None, "Large trunk lean at contact: keep your chest over the ball. Leaning away is the classic cause of shots flying over the bar."),
    "balance_arm":    ("low", None, "Opposite arm tucked in: swing it out to the side to counter-balance the kicking leg."),
    "stance":         ("both", "Feet very close at contact: plant next to the ball, not behind it, so your hips can rotate.",
                       "Very wide stance at contact: you may be stretching; take a shorter final stride."),
    "foot_speed":     ("low", None, "Foot speed is lower than most pros: work on hip flexor power and a quicker leg whip."),
}

DRILLS = {
    "backswing_knee": "10 slow-motion strikes, pausing with the heel high behind you before each kick.",
    "strike_knee":    "Volleys off a partner's hand toss, focusing on a straight leg through contact.",
    "plant_knee":     "Mark a spot beside the ball with a cone and practise planting there with a soft knee.",
    "trunk_lean":     "Shoot at a low target (under a rope or bench) with your chest over the ball.",
    "balance_arm":    "Shadow-kick in front of a mirror with your opposite arm out wide.",
    "stance":         "Place a cone one foot-width beside the ball and plant on it for 20 shots.",
    "foot_speed":     "Resistance-band leg swings, 3 sets of 12, then 10 full-power shots.",
}


def compute_angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def normalise_3dsp(seq):
    torso = np.linalg.norm(seq[:, C_SH] - seq[:, C_HIP], axis=-1).mean()
    return (seq - seq[:, C_HIP : C_HIP + 1]) / (torso + 1e-9)


def smooth_seq(seq, conf=None, low_conf=None, window=5, order=2):
    seq = np.array(seq, dtype=float, copy=True)
    T = len(seq)
    if low_conf is not None and conf is not None:
        t = np.arange(T)
        for j in range(seq.shape[1]):
            good = conf[:, j] >= low_conf
            if 2 <= good.sum() < T:
                for c in range(2):
                    seq[~good, j, c] = np.interp(t[~good], t[good], seq[good, j, c])
    if T >= window:
        seq = savgol_filter(seq, window, order, axis=0, mode="interp")
    return seq


def motion_window(seq, kick, strike, win=MOTION_WINDOW):
    n = normalise_3dsp(np.asarray(seq, dtype=float))
    if kick == "L":
        n = n[:, FLIP].copy()
        n[..., 0] *= -1
    idx = np.clip(np.arange(strike + win[0], strike + win[1]), 0, len(n) - 1)
    return n[idx]


def canonical_view_signature(win_seq):
    st_idx = min(4, len(win_seq) - 1)
    head_idx = globals().get('HEAD', globals().get('NOSE', 10))
    sh_vec = win_seq[st_idx, L_SH] - win_seq[st_idx, R_SH]
    hip_vec = win_seq[st_idx, L_HIP] - win_seq[st_idx, R_HIP]
    head_vec = win_seq[st_idx, head_idx] - win_seq[st_idx, C_SH]
    swing_vec = win_seq[-1, R_ANK] - win_seq[0, R_ANK]
    return np.concatenate([sh_vec, hip_vec, 0.75 * head_vec, 0.5 * swing_vec])


def is_clean_pro_pose(kps):
    pts = np.asarray(kps, dtype=float)
    torso = float(np.linalg.norm(pts[C_SH] - pts[C_HIP])) + 1e-6
    l_shin = float(np.linalg.norm(pts[L_ANK] - pts[L_KNEE])) / torso
    r_shin = float(np.linalg.norm(pts[R_ANK] - pts[R_KNEE])) / torso
    l_thigh = float(np.linalg.norm(pts[L_KNEE] - pts[L_HIP])) / torso
    r_thigh = float(np.linalg.norm(pts[R_KNEE] - pts[R_HIP])) / torso
    if min(l_shin, r_shin, l_thigh, r_thigh) < 0.25:
        return False
    if max(l_shin, r_shin, l_thigh, r_thigh) > 1.35:
        return False
    return True


def _interpolate_ball_xy(ball_xy):
    arr = np.asarray(ball_xy, dtype=float).copy()
    valid = ~np.isnan(arr[:, 0])
    if valid.sum() < 2:
        return arr
    t = np.arange(len(arr))
    for c in range(2):
        arr[~valid, c] = np.interp(t[~valid], t[valid], arr[valid, c])
    return arr


def analyse_shot(seq, fps=FPS, ball_xy=None, ball_diam_px=None, ball_full_xy=None):
    seq = np.asarray(seq, dtype=float)
    T = len(seq)
    if T < 8:
        raise ValueError(f"Need at least 8 frames around the shot (got {T}).")
    torso_px = float(np.linalg.norm(seq[:, C_SH] - seq[:, C_HIP], axis=-1).mean()) + 1e-9
    n = normalise_3dsp(seq)
    speed = {
        s: np.r_[0, np.linalg.norm(np.diff(n[:, a], axis=0), axis=-1)]
        for s, a in [("L", L_ANK), ("R", R_ANK)]
    }
    knee_ext = {
        "L": compute_angle(seq[:, L_HIP], seq[:, L_KNEE], seq[:, L_ANK]) / 180.0,
        "R": compute_angle(seq[:, R_HIP], seq[:, R_KNEE], seq[:, R_ANK]) / 180.0,
    }
    lo, hi = 2, T - 2
    kin_scores = {}
    for s, other_s in [("L", "R"), ("R", "L")]:
        post_follow = np.r_[speed[s][1:], 0.0]
        other_post = np.r_[speed[other_s][1:], 0.0]
        swing_energy = 0.65 * speed[s][lo:hi] + 0.45 * post_follow[lo:hi] - 0.35 * other_post[lo:hi]
        kin_scores[s] = swing_energy * (0.55 + 0.45 * knee_ext[s][lo:hi])
    kick = "R" if kin_scores["R"].max() >= kin_scores["L"].max() else "L"
    strike = lo + int(np.argmax(kin_scores[kick]))
    ball_launch_mps = None

    if ball_xy is not None:
        b_raw = np.asarray(ball_xy, dtype=float)
        valid_mask = ~np.isnan(b_raw[:, 0])
        if valid_mask.sum() >= 3:
            b_interp = _interpolate_ball_xy(b_raw)
            ball_spd = np.r_[0.0, np.linalg.norm(np.diff(b_interp, axis=0), axis=-1)]
            best_score = -1e9
            for s, ank, other_s in [("L", L_ANK, "R"), ("R", R_ANK, "L")]:
                d_ball = np.linalg.norm(seq[:, ank] - b_interp, axis=-1)
                max_s = speed[s][lo:hi].max()
                for t in range(lo, hi):
                    if speed[s][t] < 0.55 * max_s:
                        continue
                    post_ank = speed[s][t + 1] if t + 1 < T else 0.0
                    other_post_ank = speed[other_s][t + 1] if t + 1 < T else 0.0
                    imm_post_b = ball_spd[t + 1 : min(T, t + 3)].max() if t + 1 < T else 0.0
                    pre_b = ball_spd[max(0, t - 2) : t + 1].mean()
                    plant_margin = 0.25 * max(0.0, (speed[s][t] + post_ank) - 2.0 * other_post_ank)
                    score = (
                        (0.70 * speed[s][t] + 0.50 * post_ank + plant_margin) * (0.65 + 0.35 * knee_ext[s][t])
                        + 0.85 * max(0.0, imm_post_b - pre_b) / torso_px
                        - 1.15 * (d_ball[t] / torso_px)
                    )
                    if score > best_score:
                        best_score, kick, strike = score, s, t

    full_src = ball_full_xy if ball_full_xy is not None else ball_xy
    if full_src is not None and ball_diam_px is not None and ball_diam_px > 4.0 and strike + 1 < T:
        f_raw = np.asarray(full_src, dtype=float)
        post_obs = [(idx, f_raw[idx]) for idx in range(strike, min(T, strike + 6)) if not np.isnan(f_raw[idx, 0])]
        if len(post_obs) >= 2:
            step_speeds_px = []
            for (i0, p0), (i1, p1) in zip(post_obs[:-1], post_obs[1:]):
                dt_frames = max(i1 - i0, 1)
                if dt_frames <= 3:
                    step_speeds_px.append(float(np.linalg.norm(p1 - p0)) / dt_frames)
            if step_speeds_px:
                peak_exit_px = max(step_speeds_px)
                if peak_exit_px >= 0.35 * float(ball_diam_px):
                    px_per_m = float(ball_diam_px) / 0.22
                    est_mps = (peak_exit_px * fps) / px_per_m
                    if 4.0 <= est_mps <= 38.0:
                        ball_launch_mps = round(float(est_mps), 2)

    if kick == "R":
        kh, kk, ka, ph, pk, pa, ash, ael = R_HIP, R_KNEE, R_ANK, L_HIP, L_KNEE, L_ANK, L_SH, L_EL
    else:
        kh, kk, ka, ph, pk, pa, ash, ael = L_HIP, L_KNEE, L_ANK, R_HIP, R_KNEE, R_ANK, R_SH, R_EL

    kick_knee = compute_angle(seq[:, kh], seq[:, kk], seq[:, ka])
    plant_knee = compute_angle(seq[:, ph], seq[:, pk], seq[:, pa])
    trunk = seq[:, C_SH] - seq[:, C_HIP]
    lean = np.degrees(np.arctan2(np.abs(trunk[:, 0]), -trunk[:, 1]))
    arm = compute_angle(seq[:, ael], seq[:, ash], seq[:, C_HIP])
    stance = np.linalg.norm(n[:, L_ANK] - n[:, R_ANK], axis=-1)

    pre = slice(max(0, strike - 6), strike + 1)
    at = slice(max(0, strike - 1), strike + 2)

    metrics = {
        "backswing_knee": round(float(kick_knee[pre].min()), 2),
        "strike_knee": round(float(kick_knee[at].mean()), 2),
        "plant_knee": round(float(plant_knee[at].mean()), 2),
        "trunk_lean": round(float(lean[at].mean()), 2),
        "balance_arm": round(float(arm[at].mean()), 2),
        "stance": round(float(stance[at].mean()), 3),
        "foot_speed": round(float(speed[kick][max(1, strike - 2) : strike + 1].max() * fps), 2),
    }
    return {"kick": kick, "strike": strike, "metrics": metrics, "ball_launch_speed_mps": ball_launch_mps}


def _stabilize_leg_chirality(pts: np.ndarray, conf: np.ndarray | None = None) -> np.ndarray:
    out = pts.copy()
    T = len(out)
    if T < 4 or out.ndim != 3 or out.shape[1] < 17:
        return out

    g = globals()
    l_hip = int(g.get("L_HIP", 1))
    l_knee = int(g.get("L_KNEE", 2))
    l_ank = int(g.get("L_ANK", 3))
    r_hip = int(g.get("R_HIP", 4))
    r_knee = int(g.get("R_KNEE", 5))
    r_ank = int(g.get("R_ANK", 6))

    dp = np.zeros((T, 2), dtype=np.float64)
    parent = np.zeros((T, 2), dtype=int)

    for s in (0, 1):
        lk = out[0, l_knee] if s == 0 else out[0, r_knee]
        rk = out[0, r_knee] if s == 0 else out[0, l_knee]
        dp[0, s] = 0.30 * (np.linalg.norm(lk - out[0, l_hip]) + np.linalg.norm(rk - out[0, r_hip]))

    for t in range(1, T):
        for s_curr in (0, 1):
            lk_c = out[t, l_knee] if s_curr == 0 else out[t, r_knee]
            la_c = out[t, l_ank] if s_curr == 0 else out[t, r_ank]
            rk_c = out[t, r_knee] if s_curr == 0 else out[t, l_knee]
            ra_c = out[t, r_ank] if s_curr == 0 else out[t, l_ank]
            hip_term = 0.30 * (np.linalg.norm(lk_c - out[t, l_hip]) + np.linalg.norm(rk_c - out[t, r_hip]))

            best_val = 1e18
            best_prev = 0
            for s_prev in (0, 1):
                lk_p = out[t - 1, l_knee] if s_prev == 0 else out[t - 1, r_knee]
                la_p = out[t - 1, l_ank] if s_prev == 0 else out[t - 1, r_ank]
                rk_p = out[t - 1, r_knee] if s_prev == 0 else out[t - 1, l_knee]
                ra_p = out[t - 1, r_ank] if s_prev == 0 else out[t - 1, l_ank]

                trans = (
                    np.linalg.norm(lk_c - lk_p)
                    + 1.6 * np.linalg.norm(la_c - la_p)
                    + np.linalg.norm(rk_c - rk_p)
                    + 1.6 * np.linalg.norm(ra_c - ra_p)
                )
                val = dp[t - 1, s_prev] + trans + hip_term
                if val < best_val:
                    best_val = val
                    best_prev = s_prev
            dp[t, s_curr] = best_val
            parent[t, s_curr] = best_prev

    states = np.zeros(T, dtype=int)
    states[-1] = int(np.argmin(dp[-1]))
    for t in range(T - 2, -1, -1):
        states[t] = parent[t + 1, states[t + 1]]

    ank_sep = np.linalg.norm(out[:, l_ank] - out[:, r_ank], axis=1)
    anchor_mask = ank_sep >= float(np.median(ank_sep))
    if np.any(anchor_mask) and float(np.mean(states[anchor_mask] == 1)) > 0.5:
        states = 1 - states

    for t in range(T):
        if states[t] == 1:
            out[t, [l_knee, r_knee]] = out[t, [r_knee, l_knee]]
            out[t, [l_ank, r_ank]] = out[t, [r_ank, l_ank]]
            if conf is not None and conf.ndim >= 2 and conf.shape[1] >= 7:
                conf[t, [l_knee, r_knee]] = conf[t, [r_knee, l_knee]]
                conf[t, [l_ank, r_ank]] = conf[t, [r_ank, l_ank]]
    return out


class FootballAnalyticsPipeline:
    def __init__(
        self,
        yolo_weights="yolo26l.pt",
        vitpose_repo="alasaar/footballer-vitpose",
        vitpose_filename="vitpose_B_mix_best.pt",
        vlm_id="Qwen/Qwen3-VL-8B-Instruct",
        data_dir="assistant_data",
        vision_device="cuda:0",
    ):
        self.vision_device = vision_device
        self.data_dir = Path(data_dir)
        self.detector = YOLO(yolo_weights)

        weights_path = hf_hub_download(repo_id=vitpose_repo, filename=vitpose_filename, repo_type="model")
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        pose_config = VitPoseConfig.from_pretrained("usyd-community/vitpose-base-simple", num_labels=17)
        self.pose_model = VitPoseForPoseEstimation(pose_config)
        self.pose_model.load_state_dict(ckpt, strict=True)
        self.pose_model.to(self.vision_device).eval()

        self._load_pro_db()

        max_mem = {0: "11GiB", 1: "14GiB"} if torch.cuda.device_count() > 1 else None
        self.vlm_processor = AutoProcessor.from_pretrained(vlm_id)
        self.vlm_model = AutoModelForImageTextToText.from_pretrained(
            vlm_id,
            dtype=torch.float16,
            device_map="auto",
            max_memory=max_mem,
        ).eval()

    def _load_pro_db(self):
        self.pro_db = pd.read_csv(self.data_dir / "pro_db.csv", dtype={"id": str}).set_index("id")
        z = np.load(self.data_dir / "pro_motion.npz")
        self.pro_windows = {k[2:]: z[k] for k in z.files if k.startswith("w_")}
        self.pro_kps = {k[2:]: z[k] for k in z.files if k.startswith("k_")}

    @staticmethod
    def _preprocess_crop(pil_img: Image.Image) -> torch.Tensor:
        arr = np.array(pil_img.convert("RGB").resize((INPUT_W, INPUT_H), Image.BILINEAR), dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        return torch.from_numpy(arr).permute(2, 0, 1).float()

    @staticmethod
    def _decode_heatmaps(hm: torch.Tensor):
        B, K, Hh, Ww = hm.shape
        conf = hm.view(B, K, -1).max(-1).values.clamp(0, 1)
        prob = torch.softmax(hm.view(B, K, -1) * 100.0, dim=-1).view(B, K, Hh, Ww)
        xr = torch.arange(Ww, device=hm.device, dtype=hm.dtype)
        yr = torch.arange(Hh, device=hm.device, dtype=hm.dtype)
        x = (prob.sum(2) * xr).sum(-1) / (Ww - 1)
        y = (prob.sum(3) * yr).sum(-1) / (Hh - 1)
        return torch.stack([x, y], -1), conf

    @torch.inference_mode()
    def predict_3dsp_crops(self, pil_crops, tta=True, batch_size=16):
        kps, confs = [], []
        for i in range(0, len(pil_crops), batch_size):
            chunk = pil_crops[i : i + batch_size]
            pv = torch.stack([self._preprocess_crop(im) for im in chunk]).to(self.vision_device)
            hm = self.pose_model(pixel_values=pv).heatmaps
            if tta:
                hm_f = torch.flip(self.pose_model(pixel_values=torch.flip(pv, dims=[-1])).heatmaps, dims=[-1])
                hm = (hm + hm_f[:, FLIP_INV]) / 2.0
            xy, conf = self._decode_heatmaps(hm)
            sizes = torch.tensor([im.size for im in chunk], dtype=xy.dtype, device=xy.device)
            kps.append((xy * sizes[:, None, :]).cpu().numpy())
            confs.append(conf.cpu().numpy())
        return np.concatenate(kps), np.concatenate(confs)

    def pro_info(self, sid):
        sid_str = str(sid).zfill(5)
        row = self.pro_db.loc[sid_str]
        game, date = str(row["game"]), ""
        parts = game.split(" - ", 2)
        if len(parts) == 3 and len(parts[0]) == 10:
            try:
                date = _dt.date.fromisoformat(parts[0]).strftime("%d %b %Y")
            except ValueError:
                date = parts[0]
            game = (parts[1].split(" ", 1)[1] if " " in parts[1] else parts[1]) + " - " + parts[2]
        half, _, clock = str(row["time"]).partition(" - ")
        when = f"{'1st' if half.strip() == '1' else '2nd'} half, {clock.strip()}" if clock else str(row["time"])
        return game, date, when

    def percentiles(self, metrics, exclude=None):
        db = self.pro_db.drop(index=exclude, errors="ignore") if exclude else self.pro_db
        return {m: round(float((db[m] < v).mean() * 100.0), 1) for m, v in metrics.items()}

    def pro_twins(self, seq, kick, strike, k=3, exclude=None, same_foot=True):
        w = motion_window(seq, kick, strike)
        user_view = canonical_view_signature(w)
        pool = [
            sid
            for sid in self.pro_windows
            if sid != exclude
            and (not same_foot or str(self.pro_db.loc[sid, "kick"]).upper() == str(kick).upper())
            and (sid not in self.pro_kps or is_clean_pro_pose(self.pro_kps[sid]))
        ]
        if len(pool) < k:
            pool = [
                sid
                for sid in self.pro_windows
                if sid != exclude and (not same_foot or str(self.pro_db.loc[sid, "kick"]).upper() == str(kick).upper())
            ]
        if len(pool) < k:
            pool = [sid for sid in self.pro_windows if sid != exclude]
        dists = {}
        for sid in pool:
            pw = self.pro_windows[sid]
            pose_d = float(np.linalg.norm(w - pw, axis=-1).mean())
            view_d = float(np.linalg.norm(user_view - canonical_view_signature(pw)))
            dists[sid] = pose_d + 0.25 * view_d
        ranked = sorted(dists.items(), key=lambda x: x[1])
        med_dist = float(np.median(list(dists.values())))
        results = []
        for sid, d in ranked[:k]:
            game, date, when = self.pro_info(sid)
            ratio = d / (med_dist + 1e-8)
            closeness = "very similar" if ratio < 0.5 else "similar" if ratio < 0.75 else "loosely similar"
            results.append(
                {
                    "id": sid,
                    "distance": round(d, 4),
                    "median_db_distance": round(med_dist, 4),
                    "closeness": closeness,
                    "kick": str(self.pro_db.loc[sid, "kick"]),
                    "game": game,
                    "date": date,
                    "when": when,
                    "label": str(self.pro_db.loc[sid, "label"]),
                }
            )
        return results

    def analyse_shot_frames(
        self,
        frames_pil,
        player="Player",
        fps=FPS,
        low_conf=0.3,
        exclude_pro_id=None,
        ball_xy=None,
        ball_diam_px=None,
        ball_full_xy=None,
        crop_boxes=None,
    ):
        frames_pil = [f.convert("RGB") for f in frames_pil]
        if len(frames_pil) < 8:
            raise ValueError(f"Need at least 8 frames around the shot (got {len(frames_pil)}).")

        if ball_xy is None and hasattr(self, "detector"):
            dev_idx = int(self.vision_device.split(":")[-1]) if ":" in self.vision_device else 0
            det_list = self.detector.predict(frames_pil, imgsz=320, classes=[32], conf=0.12, device=dev_idx, verbose=False)
            auto_b = []
            for im_p, res_b in zip(frames_pil, det_list):
                iw, ih = im_p.size
                pt_b = [np.nan, np.nan]
                if res_b.boxes is not None and len(res_b.boxes) > 0:
                    bxs = res_b.boxes.xyxy.cpu().numpy()
                    cfs = res_b.boxes.conf.cpu().numpy()
                    valid_b = [
                        (bx, cf)
                        for bx, cf in zip(bxs, cfs)
                        if max(bx[2] - bx[0], bx[3] - bx[1]) <= 0.35 * max(iw, ih)
                    ]
                    if valid_b:
                        bx, _ = max(valid_b, key=lambda x: x[1])
                        pt_b = [float((bx[0] + bx[2]) * 0.5), float((bx[1] + bx[3]) * 0.5)]
                auto_b.append(pt_b)
            if sum(not np.isnan(p[0]) for p in auto_b) >= 3:
                ball_xy = auto_b

        b_arr = np.asarray(ball_xy, dtype=float) if ball_xy is not None else None
        bf_arr = np.asarray(ball_full_xy, dtype=float) if ball_full_xy is not None else None
        cb_arr = np.asarray(crop_boxes, dtype=float) if crop_boxes is not None else None
        raw, conf = self.predict_3dsp_crops(frames_pil, tta=True)
        seq = smooth_seq(raw, conf, low_conf=None)
        if len(frames_pil) > 24:
            quick = analyse_shot(seq, fps=fps, ball_xy=b_arr, ball_diam_px=ball_diam_px, ball_full_xy=bf_arr)
            lo = max(0, min(quick["strike"] - 10, len(frames_pil) - 20))
            frames_pil = frames_pil[lo : lo + 20]
            raw, seq, conf = raw[lo : lo + 20], seq[lo : lo + 20], conf[lo : lo + 20]
            if b_arr is not None:
                b_arr = b_arr[lo : lo + 20]
            if bf_arr is not None:
                bf_arr = bf_arr[lo : lo + 20]
            if cb_arr is not None:
                cb_arr = cb_arr[lo : lo + 20]

        analysis = analyse_shot(seq, fps=fps, ball_xy=b_arr, ball_diam_px=ball_diam_px, ball_full_xy=bf_arr)
        st = analysis["strike"]
        win = conf[max(0, st - 1) : st + 2]
        mean_c = win.mean(0)
        unreliable = [KP_NAMES[j] for j in EXACT if mean_c[j] < low_conf]
        share = 1.0 - len(unreliable) / len(EXACT)
        level = "good" if share >= 0.8 else "fair" if share >= 0.5 else "poor"

        pct = self.percentiles(analysis["metrics"], exclude=exclude_pro_id)
        tips, strengths = [], []
        if level != "poor":
            for m, (side, low_msg, high_msg) in RULES.items():
                p = pct[m]
                if p < 10.0 and side in ("low", "both"):
                    tips.append({"metric": m, "label": METRICS[m][0], "percentile": p, "advice": low_msg or high_msg, "drill": DRILLS[m]})
                elif p > 90.0 and side in ("high", "both"):
                    tips.append({"metric": m, "label": METRICS[m][0], "percentile": p, "advice": high_msg, "drill": DRILLS[m]})
                elif 25.0 <= p <= 75.0:
                    strengths.append(METRICS[m][0])

        twins = self.pro_twins(seq, analysis["kick"], st, k=3, exclude=exclude_pro_id)
        payload = {
            "analysis_mode": "BIOMECHANICAL_KICK",
            "player": player,
            "fps": fps,
            "kick": analysis["kick"],
            "strike_frame": int(st),
            "ball_launch_speed_mps": analysis.get("ball_launch_speed_mps"),
            "metrics": analysis["metrics"],
            "percentiles_vs_200_pros": pct,
            "quality": {"level": level, "unreliable_joints": unreliable, "mean_conf": round(float(mean_c[EXACT].mean()), 3)},
            "tips": tips,
            "strengths": strengths,
            "pro_twins": twins,
        }
        artifacts = {
            "frames_pil": frames_pil,
            "seq": seq,
            "conf": conf,
            "strike_idx": int(st),
            "ball_xy": b_arr,
            "ball_full_xy": bf_arr,
            "crop_boxes": cb_arr,
        }
        return payload, artifacts

    def detect_view_mode(self, video_path, sample_frames=16):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        h_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        dev_idx = int(self.vision_device.split(":")[-1]) if ":" in self.vision_device else 0
        step = max(1, total_f // sample_frames) if total_f > sample_frames else 1
        heights, counts = [], []
        idx = 0
        while len(counts) < sample_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if idx % step == 0:
                res = self.detector.predict(frame_bgr, imgsz=640, classes=[0], conf=0.4, device=dev_idx, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    boxes = res.boxes.xyxy.cpu().numpy()
                    heights.extend((boxes[:, 3] - boxes[:, 1]).tolist())
                    counts.append(len(boxes))
                else:
                    counts.append(0)
            idx += 1
        cap.release()
        if not heights:
            return "WIDE_TACTICAL", 0.0
        p75_h = float(np.percentile(heights, 75))
        max_h = float(np.max(heights))
        med_players = float(np.median(counts)) if counts else 0.0
        if p75_h >= 165.0 or (p75_h / h_frame) >= 0.20 or (med_players <= 4 and (max_h / h_frame) >= 0.24):
            return "BIOMECHANICAL_KICK", round(p75_h, 1)
        return "WIDE_TACTICAL", round(p75_h, 1)

    def process_video(self, video_path, player="Player", max_frames=75, keyframe_stride=15):
        mode, p75_h = self.detect_view_mode(video_path)
        if mode == "BIOMECHANICAL_KICK":
            return self._process_kick_video(video_path, player=player, max_frames=max(max_frames, 150))
        return self._process_wide_video(video_path, max_frames=max_frames, keyframe_stride=keyframe_stride, p75_height=p75_h)

    def _process_kick_video(self, video_path, player="Player", max_frames=150):
        self.detector.predictor = None
        cap = cv2.VideoCapture(video_path)
        fps_val = cap.get(cv2.CAP_PROP_FPS) or FPS
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        w_f = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_f = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dev_idx = int(self.vision_device.split(":")[-1]) if ":" in self.vision_device else 0
        stride = max(1, int(round(fps_val / 30.0))) if fps_val > 35.0 else 1
        eff_fps = fps_val / stride

        tracks = {}
        ball_series = []
        raw_frames = []
        read_idx = 0
        while len(raw_frames) < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if read_idx % stride != 0:
                read_idx += 1
                continue
            read_idx += 1
            f_idx = len(raw_frames)
            raw_frames.append(frame_bgr)

            res = self.detector.track(
                frame_bgr, imgsz=640, persist=True, tracker="botsort.yaml", classes=[0, 32], conf=0.20, device=dev_idx, verbose=False
            )[0]
            b_center = None
            b_diam = None
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else np.arange(len(boxes))

                b_mask = clss == 32
                if b_mask.any():
                    cand_b = []
                    for bb, bc in zip(boxes[b_mask], confs[b_mask]):
                        bbw, bbh = bb[2] - bb[0], bb[3] - bb[1]
                        if max(bbw, bbh) <= 0.25 * max(w_f, h_f):
                            cand_b.append((bb, bc, (bbw + bbh) * 0.5))
                    if cand_b:
                        bb, _, b_diam = max(cand_b, key=lambda x: x[1])
                        b_center = np.array([(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5], dtype=np.float32)

                p_mask = (clss == 0) & (confs >= 0.4)
                for box, pid in zip(boxes[p_mask], ids[p_mask]):
                    tracks.setdefault(int(pid), []).append((f_idx, box))
            ball_series.append((b_center, b_diam))
        cap.release()

        valid_tracks = {pid: obs for pid, obs in tracks.items() if len(obs) >= 8}
        if not valid_tracks:
            raise ValueError("No tracked player found across at least 8 frames in the uploaded clip.")

        def score_track(obs):
            area_score = float(np.median([(b[2] - b[0]) * (b[3] - b[1]) for _, b in obs]))
            ball_dists = []
            for fi, b in obs:
                bc, _ = ball_series[fi]
                if bc is not None:
                    foot = np.array([(b[0] + b[2]) * 0.5, b[3]], dtype=np.float32)
                    bh = max(float(b[3] - b[1]), 1.0)
                    ball_dists.append(float(np.linalg.norm(foot - bc)) / bh)
            prox_bonus = (1.0 / (0.25 + float(np.min(ball_dists)))) if ball_dists else 1.0
            return area_score * prox_bonus

        best_pid = max(valid_tracks.keys(), key=lambda pid: score_track(valid_tracks[pid]))
        obs_map = {fi: box for fi, box in valid_tracks[best_pid]}
        seq_indices = sorted(obs_map.keys())

        crops_pil, ball_rel, ball_full, crop_boxes, ball_diams = [], [], [], [], []
        prev_bc = None
        for fi in seq_indices:
            frame_bgr = raw_frames[fi]
            b = obs_map[fi]
            bw, bh = b[2] - b[0], b[3] - b[1]
            x1 = int(max(0, b[0] - 0.18 * bw))
            y1 = int(max(0, b[1] - 0.12 * bh))
            x2 = int(min(w_f, b[2] + 0.18 * bw))
            y2 = int(min(h_f, b[3] + 0.12 * bh))
            crop_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            crops_pil.append(Image.fromarray(crop_rgb))
            crop_boxes.append([float(x1), float(y1), float(x2), float(y2)])

            bc, bd = ball_series[fi]
            if bc is not None and prev_bc is not None:
                max_jump = max(140.0, 0.45 * max(bw, bh))
                if float(np.linalg.norm(bc - prev_bc)) > max_jump:
                    bc = None
            if bc is not None:
                prev_bc = bc
                ball_rel.append([float(bc[0] - x1), float(bc[1] - y1)])
                ball_full.append([float(bc[0]), float(bc[1])])
                if bd is not None:
                    ball_diams.append(float(bd))
            else:
                ball_rel.append([np.nan, np.nan])
                ball_full.append([np.nan, np.nan])

        med_diam = float(np.median(ball_diams)) if ball_diams else None
        return self.analyse_shot_frames(
            crops_pil,
            player=player,
            fps=eff_fps,
            ball_xy=ball_rel,
            ball_diam_px=med_diam,
            ball_full_xy=ball_full,
            crop_boxes=crop_boxes,
        )

    @staticmethod
    def get_pitch_tiles(frame):
        h, w = frame.shape[:2]
        y_mid, y_split = int(h * 0.185), int(h * 0.537)
        x1_end, x2_start, x2_end, x3_start = int(w * 0.375), int(w * 0.3125), int(w * 0.6875), int(w * 0.625)
        coords = [
            (0, y_mid, x1_end, int(h * 0.648)),
            (x2_start, y_mid, x2_end, int(h * 0.648)),
            (x3_start, y_mid, w, int(h * 0.648)),
            (0, y_split, x1_end, h),
            (x2_start, y_split, x2_end, h),
            (x3_start, y_split, w, h),
        ]
        return [frame[y1:y2, x1:x2] for (x1, y1, x2, y2) in coords], coords

    @staticmethod
    def filter_ball_boxes(res, x_off, y_off):
        found = []
        if res.boxes is None or len(res.boxes) == 0:
            return found
        for box, b_conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            bw, bh = box[2] - box[0], box[3] - box[1]
            aspect = max(bw, bh) / (min(bw, bh) + 1e-6)
            if 4.0 <= bw <= 45.0 and 4.0 <= bh <= 45.0 and aspect < 2.2:
                found.append((np.array([box[0] + x_off, box[1] + y_off, box[2] + x_off, box[3] + y_off], dtype=np.float32), float(b_conf)))
        return found

    @staticmethod
    def estimate_pitch_homography(frame_bgr):
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        grass_mask = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([90, 255, 255]))
        grass_mask = cv2.morphologyEx(grass_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        ys, xs = np.where(grass_mask > 0)
        h, w = frame_bgr.shape[:2]
        if len(xs) < 1000:
            src_pts = np.array([[w * 0.146, h * 0.241], [w * 0.854, h * 0.241], [w * 0.99, h * 0.907], [w * 0.01, h * 0.907]], dtype=np.float32)
        else:
            y_top, y_bot = float(np.percentile(ys, 2)), float(np.percentile(ys, 98))
            top_xs, bot_xs = xs[np.abs(ys - y_top) < 15], xs[np.abs(ys - y_bot) < 15]
            tl_x = float(np.percentile(top_xs, 5)) if len(top_xs) > 10 else w * 0.18
            tr_x = float(np.percentile(top_xs, 95)) if len(top_xs) > 10 else w * 0.82
            bl_x = float(np.percentile(bot_xs, 2)) if len(bot_xs) > 10 else 0.0
            br_x = float(np.percentile(bot_xs, 98)) if len(bot_xs) > 10 else float(w)
            src_pts = np.array([[tl_x, y_top], [tr_x, y_top], [br_x, y_bot], [bl_x, y_bot]], dtype=np.float32)
        dst_pts = np.array([[15.0, 4.0], [90.0, 4.0], [102.0, 64.0], [3.0, 64.0]], dtype=np.float32)
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        return H

    @staticmethod
    def project_to_pitch(H, pt_xy):
        pt = np.array([[[float(pt_xy[0]), float(pt_xy[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, H)[0][0]
        return [round(float(np.clip(mapped[0], 0.0, 105.0)), 2), round(float(np.clip(mapped[1], 0.0, 68.0)), 2)]

    def _process_wide_video(self, video_path, max_frames=75, keyframe_stride=15, p75_height=0.0):
        self.detector.predictor = None
        cap = cv2.VideoCapture(video_path)
        fps_val = cap.get(cv2.CAP_PROP_FPS) or FPS
        w_frame = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dev_idx = int(self.vision_device.split(":")[-1]) if ":" in self.vision_device else 0

        ball_state = {"pos": None, "vel": np.zeros(2, dtype=np.float32), "missed": 99}
        telemetry, keyframes, H_pitch = [], {}, None

        for frame_idx in range(max_frames):
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if H_pitch is None:
                H_pitch = self.estimate_pitch_homography(frame_bgr)

            det_res = self.detector.track(
                frame_bgr, imgsz=960, persist=True, tracker="botsort.yaml", classes=[0], conf=0.35, device=dev_idx, verbose=False
            )[0]

            candidates = []
            if ball_state["pos"] is not None and ball_state["missed"] <= 3 and w_frame >= 512 and h_frame >= 512:
                pred = ball_state["pos"] + ball_state["vel"]
                rx1 = int(np.clip(pred[0] - 256, 0, w_frame - 512))
                ry1 = int(np.clip(pred[1] - 256, 0, h_frame - 512))
                roi_res = self.detector.predict(
                    frame_bgr[ry1 : ry1 + 512, rx1 : rx1 + 512], imgsz=512, classes=[32], conf=0.12, device=dev_idx, verbose=False
                )[0]
                candidates.extend(self.filter_ball_boxes(roi_res, rx1, ry1))

            if not candidates:
                tiles, tile_coords = self.get_pitch_tiles(frame_bgr)
                tile_results = self.detector.predict(tiles, imgsz=736, classes=[32], conf=0.15, device=dev_idx, verbose=False)
                for res, (x_off, y_off, _, _) in zip(tile_results, tile_coords):
                    candidates.extend(self.filter_ball_boxes(res, x_off, y_off))

            selected_ball = None
            if candidates:
                if ball_state["pos"] is not None and ball_state["missed"] <= 5:
                    pred = ball_state["pos"] + ball_state["vel"]
                    max_jump = 110.0 * (1.0 + 0.4 * ball_state["missed"])
                    gated = []
                    for box, b_conf in candidates:
                        center = np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float32)
                        dist = float(np.linalg.norm(center - pred))
                        if dist <= max_jump:
                            gated.append((box, b_conf, center, dist))
                    if gated:
                        box, b_conf, center, _ = max(gated, key=lambda x: x[1] - 0.001 * x[3])
                        selected_ball = (box, b_conf, center)
                else:
                    box, b_conf = max(candidates, key=lambda x: x[1])
                    center = np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float32)
                    selected_ball = (box, b_conf, center)

            ball_payload = None
            if selected_ball is not None:
                box, b_conf, center = selected_ball
                ball_state["vel"] = (
                    0.7 * (center - ball_state["pos"]) + 0.3 * ball_state["vel"]
                    if ball_state["pos"] is not None and ball_state["missed"] == 0
                    else np.zeros(2, dtype=np.float32)
                )
                ball_state["pos"] = center
                ball_state["missed"] = 0
                ball_payload = {
                    "bbox_xyxy": [round(float(v), 1) for v in box],
                    "center_xy": [round(float(center[0]), 1), round(float(center[1]), 1)],
                    "conf": round(b_conf, 3),
                }
            else:
                ball_state["missed"] += 1
                if ball_state["missed"] > 5:
                    ball_state["pos"] = None
                    ball_state["vel"] = np.zeros(2, dtype=np.float32)

            players_payload = []
            if det_res.boxes is not None and len(det_res.boxes) > 0:
                person_xyxy = det_res.boxes.xyxy.cpu().numpy()
                person_ids = (
                    det_res.boxes.id.cpu().numpy().astype(int)
                    if det_res.boxes.id is not None
                    else np.arange(len(person_xyxy))
                )
                for pid, box in zip(person_ids, person_xyxy):
                    foot = [(box[0] + box[2]) * 0.5, box[3]]
                    players_payload.append(
                        {
                            "track_id": int(pid),
                            "foot_xy": [round(float(foot[0]), 1), round(float(foot[1]), 1)],
                        }
                    )

            telemetry.append({"frame_idx": frame_idx, "ball": ball_payload, "players": players_payload})
            if frame_idx % keyframe_stride == 0 or frame_idx == max_frames - 1:
                keyframes[frame_idx] = frame_bgr

        cap.release()
        if not telemetry:
            raise ValueError("No readable video frames found in the uploaded clip.")
        self._postprocess_wide(telemetry, H_pitch, fps_val)
        return {
            "analysis_mode": "WIDE_TACTICAL",
            "p75_player_height_px": p75_height,
            "pitch_dimensions_m": [105.0, 68.0],
            "fps": fps_val,
            "frames": telemetry,
        }, keyframes

    def _postprocess_wide(self, telemetry, H_pitch, fps_val):
        valid_idxs = [i for i, f in enumerate(telemetry) if f["ball"] is not None]
        for a, b in zip(valid_idxs[:-1], valid_idxs[1:]):
            gap = b - a
            if 1 < gap <= 4:
                c0, c1 = np.array(telemetry[a]["ball"]["center_xy"]), np.array(telemetry[b]["ball"]["center_xy"])
                b0, b1 = np.array(telemetry[a]["ball"]["bbox_xyxy"]), np.array(telemetry[b]["ball"]["bbox_xyxy"])
                for step in range(1, gap):
                    alpha = step / gap
                    telemetry[a + step]["ball"] = {
                        "bbox_xyxy": [round(float(v), 1) for v in ((1.0 - alpha) * b0 + alpha * b1)],
                        "center_xy": [round(float(v), 1) for v in ((1.0 - alpha) * c0 + alpha * c1)],
                        "conf": None,
                        "interpolated": True,
                    }

        prev_player_pitch, prev_ball = {}, None
        for fd in telemetry:
            fidx = fd["frame_idx"]
            if fd["ball"] is None:
                fd["nearest_player"] = None
            else:
                b_m = np.array(self.project_to_pitch(H_pitch, fd["ball"]["center_xy"]), dtype=np.float32)
                fd["ball"]["pitch_xy_m"] = [round(float(b_m[0]), 2), round(float(b_m[1]), 2)]
                if prev_ball is not None:
                    prev_f, prev_m = prev_ball
                    dt = max((fidx - prev_f) / fps_val, 1e-3)
                    disp_m = float(np.linalg.norm(b_m - prev_m))
                    fd["ball"]["displacement_m"] = round(disp_m, 2)
                    fd["ball"]["speed_mps"] = round(min(disp_m / dt, 38.0), 2)
                else:
                    fd["ball"]["displacement_m"] = 0.0
                    fd["ball"]["speed_mps"] = 0.0
                prev_ball = (fidx, b_m)

            for p in fd["players"]:
                pid = p["track_id"]
                pitch_xy = self.project_to_pitch(H_pitch, p["foot_xy"])
                p["pitch_xy_m"] = pitch_xy
                if pid in prev_player_pitch:
                    prev_f, prev_xy = prev_player_pitch[pid]
                    dt = max((fidx - prev_f) / fps_val, 1e-3)
                    p["speed_mps"] = round(min(float(np.linalg.norm(np.array(pitch_xy) - np.array(prev_xy))) / dt, 11.5), 2)
                else:
                    p["speed_mps"] = 0.0
                prev_player_pitch[pid] = (fidx, pitch_xy)
                p["dist_to_ball_m"] = (
                    round(float(np.linalg.norm(np.array(pitch_xy) - np.array(fd["ball"]["pitch_xy_m"]))), 2)
                    if fd["ball"] is not None
                    else None
                )

            if fd["ball"] is not None and fd["players"]:
                closest = min(fd["players"], key=lambda x: x["dist_to_ball_m"])
                fd["nearest_player"] = {
                    "track_id": closest["track_id"],
                    "dist_m": closest["dist_to_ball_m"],
                    "speed_mps": closest["speed_mps"],
                }

    def render_shot_comparison(self, payload, artifacts, twin_img_pil=None):
        st = artifacts["strike_idx"]
        user_img = artifacts["frames_pil"][st].copy()
        kpts = artifacts["seq"][st]
        kick = payload["kick"]
        twin = payload["pro_twins"][0]

        def draw_3dsp(pil_im, pts, kick_side, target_size=(320, 420)):
            orig_w, orig_h = pil_im.size
            out_w, out_h = target_size
            resized = pil_im.resize((out_w, out_h), Image.BICUBIC)
            bgr = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2BGR)
            scaled = np.asarray(pts, dtype=np.float32).copy()
            scaled[:, 0] *= out_w / max(orig_w, 1)
            scaled[:, 1] *= out_h / max(orig_h, 1)
            kick_edges = {(4, 5), (5, 6)} if kick_side == "R" else {(1, 2), (2, 3)}
            plant_edges = {(1, 2), (2, 3)} if kick_side == "R" else {(4, 5), (5, 6)}
            for i, j in SKELETON:
                color = (0, 140, 255) if (i, j) in kick_edges else (34, 197, 94) if (i, j) in plant_edges else (245, 245, 245)
                cv2.line(bgr, (int(scaled[i][0]), int(scaled[i][1])), (int(scaled[j][0]), int(scaled[j][1])), color, 2, cv2.LINE_AA)
            for idx in EXACT:
                cv2.circle(bgr, (int(scaled[idx][0]), int(scaled[idx][1])), 4, (0, 255, 255), -1, cv2.LINE_AA)
            return bgr

        left_bgr = draw_3dsp(user_img, kpts, kick)
        bf_traj = artifacts.get("ball_full_xy")
        c_boxes = artifacts.get("crop_boxes")
        if bf_traj is not None and c_boxes is not None and st < len(c_boxes):
            x1_st, y1_st, x2_st, y2_st = c_boxes[st]
            cw = max(x2_st - x1_st, 1.0)
            ch = max(y2_st - y1_st, 1.0)
            pts_draw = []
            for idx_f in range(st, len(bf_traj)):
                pt = bf_traj[idx_f]
                if not np.isnan(pt[0]):
                    px = int((pt[0] - x1_st) * 320.0 / cw)
                    py = int((pt[1] - y1_st) * 420.0 / ch)
                    if 0 <= px < 320 and 0 <= py < 420:
                        pts_draw.append((idx_f == st, (px, py)))
            for (_, p0), (_, p1) in zip(pts_draw[:-1], pts_draw[1:]):
                cv2.line(left_bgr, p0, p1, (0, 140, 255), 2, cv2.LINE_AA)
            for is_impact, p_b in pts_draw:
                cv2.circle(left_bgr, p_b, 5 if is_impact else 3, (0, 230, 255), -1, cv2.LINE_AA)
        spd_val = payload.get("ball_launch_speed_mps")
        sub_lbl = f"User ({kick}-foot) | F{st+1}" + (f" | {spd_val} m/s" if spd_val else "")
        cv2.putText(left_bgr, sub_lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2, cv2.LINE_AA)

        if twin_img_pil is not None and twin["id"] in self.pro_kps:
            right_bgr = draw_3dsp(twin_img_pil, self.pro_kps[twin["id"]], twin["kick"])
            cv2.putText(right_bgr, f"Pro Twin #{twin['id']} ({twin['kick']}-foot)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
            divider = np.full((420, 4, 3), (30, 41, 59), dtype=np.uint8)
            return Image.fromarray(cv2.cvtColor(np.hstack([left_bgr, divider, right_bgr]), cv2.COLOR_BGR2RGB))

        return Image.fromarray(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB))

    def generate_coaching_report(self, payload, artifacts, twin_img_pil=None, max_new_tokens=800):
        comp_pil = self.render_shot_comparison(payload, artifacts, twin_img_pil=twin_img_pil)
        pcts = payload["percentiles_vs_200_pros"]
        metrics = payload["metrics"]
        in_range = [
            {"metric": k, "label": METRICS[k][0], "value": metrics[k], "unit": METRICS[k][1], "percentile": pcts[k]}
            for k in METRICS
            if 10.0 <= pcts[k] <= 90.0
        ]
        out_of_range = [
            {"metric": k, "label": METRICS[k][0], "value": metrics[k], "unit": METRICS[k][1], "percentile": pcts[k]}
            for k in METRICS
            if pcts[k] < 10.0 or pcts[k] > 90.0
        ]
        clean_payload = {k: v for k, v in payload.items() if v is not None}
        grounded_payload = {
            **clean_payload,
            "in_range_count": len(in_range),
            "out_of_range_count": len(out_of_range),
            "within_pro_10_90_range": in_range,
            "outside_pro_10_90_range": out_of_range,
        }
        drill_rule = (
            "(3) Actionable Drills: expand on the exact drill from `tips`, distinguishing the non-kicking plant foot beside the ball from the kicking foot that strikes it."
            if payload.get("tips")
            else "(3) Actionable Drills: since all measured metrics fall within the 10th-90th pro percentile range (or tracking quality is poor), recommend maintaining consistency on the lowest-percentile metric or re-recording with clearer full-body framing."
        )
        content = [
            {"type": "image", "image": comp_pil},
            {
                "type": "text",
                "text": (
                    "You are an elite football biomechanics coach. "
                    "Analyze the player's strike posture (left) compared with their closest same-foot 3DSP Pro Twin (right), "
                    "grounded strictly in the JSON telemetry below. Use exact counts (`in_range_count` and `out_of_range_count`), do not use emojis, and keep the total response under 320 words:\n"
                    f"{json.dumps(grounded_payload, indent=2)}\n\n"
                    "Structure the response into three concise sections: "
                    "(1) Strike Mechanics: cite exact `in_range_count` and `within_pro_10_90_range` as in-range and `out_of_range_count` and `outside_pro_10_90_range` as outside the 10th-90th percentile, "
                    "(2) Pro Twin Comparison: cite the top match game, date, half/time, kicking foot, and L2 distance vs. median, and "
                    f"{drill_rule}"
                ),
            },
        ]

        inputs = self.vlm_processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.vlm_model.device)

        with torch.inference_mode():
            gen_ids = self.vlm_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        return self.vlm_processor.batch_decode(trimmed, skip_special_tokens=True)[0], comp_pil

    def ensure_pro_frame(self, twin_id):
        twin_str = str(twin_id).zfill(5)
        local_path = self.data_dir / "pro_frames" / f"{twin_str}.jpg"
        if not local_path.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/alasaar/footballer-assistant/main/assistant_data/pro_frames/{twin_str}.jpg"
            resp = requests.get(url, timeout=20)
            if resp.ok:
                local_path.write_bytes(resp.content)
        return local_path

    def pro_quantiles(self):
        return {
            m: [round(float(v), 2) for v in self.pro_db[m].quantile([0.1, 0.5, 0.9]).values]
            for m in METRICS
        }

    def render_pitch_radar(self, frame_data, trail_pitch_pts=None):
        pad, scale = 24, 6
        w_px, h_px = 105 * scale + 2 * pad, 68 * scale + 2 * pad
        canvas = np.full((h_px, w_px, 3), (20, 45, 32), dtype=np.uint8)
        line_col = (210, 225, 215)

        def to_px(xm, ym):
            return int(pad + xm * scale), int(pad + ym * scale)

        cv2.rectangle(canvas, to_px(0, 0), to_px(105, 68), line_col, 2)
        cv2.line(canvas, to_px(52.5, 0), to_px(52.5, 68), line_col, 2)
        cv2.circle(canvas, to_px(52.5, 34), int(9.15 * scale), line_col, 2)
        cv2.rectangle(canvas, to_px(0, 13.84), to_px(16.5, 54.16), line_col, 2)
        cv2.rectangle(canvas, to_px(88.5, 13.84), to_px(105, 54.16), line_col, 2)

        if trail_pitch_pts and len(trail_pitch_pts) > 1:
            for p0, p1 in zip(trail_pitch_pts[:-1], trail_pitch_pts[1:]):
                cv2.line(canvas, to_px(*p0), to_px(*p1), (0, 165, 255), 2)

        nearest_id = frame_data["nearest_player"]["track_id"] if frame_data.get("nearest_player") else -1
        for p in frame_data.get("players", []):
            px, py = to_px(*p["pitch_xy_m"])
            is_carrier = p["track_id"] == nearest_id
            col = (0, 230, 255) if is_carrier else (52, 211, 153)
            cv2.circle(canvas, (px, py), 7 if is_carrier else 5, col, -1)
            cv2.putText(canvas, str(p["track_id"]), (px + 7, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 248, 255), 1)

        if frame_data.get("ball") is not None:
            bx, by = to_px(*frame_data["ball"]["pitch_xy_m"])
            cv2.circle(canvas, (bx, by), 6, (0, 69, 255), -1)

        cv2.putText(canvas, "2D PITCH RADAR (105M X 68M)", (pad, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1)
        return canvas

    def annotate_wide_frame(self, frame_bgr, frame_data, trail_pts=None):
        vis = frame_bgr.copy()
        nearest_id = frame_data["nearest_player"]["track_id"] if frame_data["nearest_player"] else -1

        for p in frame_data["players"]:
            fx, fy = int(p["foot_xy"][0]), int(p["foot_xy"][1])
            is_carrier = p["track_id"] == nearest_id
            color = (0, 230, 255) if is_carrier else (52, 211, 153)
            cv2.circle(vis, (fx, fy), 6 if is_carrier else 4, color, -1)
            cv2.putText(vis, f"ID:{p['track_id']}", (fx - 18, fy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if trail_pts:
            for pt in trail_pts:
                cv2.circle(vis, pt, 3, (0, 140, 255), -1)

        if frame_data["ball"] is not None:
            bx, by = map(int, frame_data["ball"]["center_xy"])
            cv2.circle(vis, (bx, by), 10, (0, 0, 255), 2)

        return vis

    def generate_wide_report(self, payload, keyframes, max_new_tokens=500):
        frames = payload["frames"]
        fps_val = payload["fps"]
        sample_idxs = sorted(keyframes.keys())[:3]
        trail_pts = [tuple(map(int, f["ball"]["center_xy"])) for f in frames if f["ball"] is not None]
        trail_pitch = [f["ball"]["pitch_xy_m"] for f in frames if f["ball"] is not None]

        ball_positions = [np.array(f["ball"]["pitch_xy_m"]) for f in frames if f["ball"] is not None]
        net_ball_disp = round(float(np.linalg.norm(ball_positions[-1] - ball_positions[0])), 2) if len(ball_positions) >= 2 else 0.0
        peak_ball_speed = max((f["ball"]["speed_mps"] for f in frames if f["ball"] is not None), default=0.0)

        pils, summary = [], []
        for fidx in sample_idxs:
            fd = frames[fidx]
            vis = self.annotate_wide_frame(keyframes[fidx], fd, trail_pts)
            pils.append(Image.fromarray(cv2.cvtColor(cv2.resize(vis, (1280, 720)), cv2.COLOR_BGR2RGB)))
            summary.append(
                {
                    "frame_idx": fidx,
                    "time_sec": round(fidx / fps_val, 2),
                    "ball": fd["ball"],
                    "nearest_player": fd["nearest_player"],
                }
            )

        mid_idx = sample_idxs[len(sample_idxs) // 2] if sample_idxs else 0
        mid_vis = cv2.resize(self.annotate_wide_frame(keyframes[mid_idx], frames[mid_idx], trail_pts), (720, 456))
        radar_vis = self.render_pitch_radar(frames[mid_idx], trail_pitch)
        divider = np.full((456, 4, 3), (30, 41, 59), dtype=np.uint8)
        composite_pil = Image.fromarray(cv2.cvtColor(np.hstack([mid_vis, divider, radar_vis]), cv2.COLOR_BGR2RGB))

        context = {
            "clip_summary": {
                "net_ball_displacement_m": net_ball_disp,
                "peak_ball_speed_mps": peak_ball_speed,
            },
            "keyframes": summary,
        }

        content = [{"type": "image", "image": img} for img in pils]
        content.append(
            {
                "type": "text",
                "text": (
                    "You are an elite football tactical analyst. "
                    "Analyze these broadcast keyframes strictly using the metric telemetry JSON below (105m x 68m pitch). "
                    "Do not use emojis and keep the response under 250 words:\n"
                    f"{json.dumps(context, indent=2)}\n\n"
                    "Cover: (1) Ball progression using precomputed displacement and speed, "
                    "(2) Active ball carriers and sprint speeds, and (3) Tactical spacing."
                ),
            }
        )

        inputs = self.vlm_processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.vlm_model.device)

        with torch.inference_mode():
            gen_ids = self.vlm_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        return self.vlm_processor.batch_decode(trimmed, skip_special_tokens=True)[0], composite_pil

    def generate_report(self, payload, visual_context, max_new_tokens=800):
        if payload.get("analysis_mode") == "BIOMECHANICAL_KICK":
            twin_id = payload["pro_twins"][0]["id"]
            twin_path = self.ensure_pro_frame(twin_id)
            twin_pil = Image.open(twin_path).convert("RGB") if twin_path.exists() else None
            return self.generate_coaching_report(
                payload, visual_context, twin_img_pil=twin_pil, max_new_tokens=max_new_tokens
            )
        return self.generate_wide_report(payload, visual_context, max_new_tokens=min(max_new_tokens, 500))


def compute_strike_index(metrics, percentiles):
    core_keys = ["backswing_knee", "strike_knee", "plant_knee", "trunk_lean", "balance_arm", "stance", "foot_speed"]
    devs = [abs(float(percentiles.get(k, 50.0)) - 50.0) / 50.0 for k in core_keys if k in percentiles]
    alignment_score = max(0.0, 100.0 * (1.0 - float(np.mean(devs)))) if devs else 50.0
    knee_whip = float(metrics.get("strike_knee", 120.0)) - float(metrics.get("backswing_knee", 75.0))
    whip_score = float(np.clip((knee_whip / 70.0) * 100.0, 0.0, 100.0))
    plant_stability = float(np.clip(100.0 - abs(float(metrics.get("plant_knee", 155.0)) - 155.0) * 1.8, 0.0, 100.0))
    composite = round(0.50 * alignment_score + 0.30 * whip_score + 0.20 * plant_stability, 1)
    tier = (
        "Elite Pro Alignment"
        if composite >= 80.0
        else ("Match-Ready Mechanics" if composite >= 65.0 else "Developing Technique")
    )
    return {
        "strike_index_100": composite,
        "tier": tier,
        "knee_extension_delta_deg": round(knee_whip, 1),
    }


def classify_jerseys_lab(frame_bgr, boxes_xyxy):
    n = len(boxes_xyxy)
    if n == 0:
        return []
    if n < 3:
        return ["Team A"] * n
    feats = []
    valid_idx = []
    h_img, w_img = frame_bgr.shape[:2]
    for i, b in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = int(max(0, b[0])), int(max(0, b[1])), int(min(w_img, b[2])), int(min(h_img, b[3]))
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 12:
            continue
        tx1 = x1 + int(0.25 * bw)
        tx2 = x2 - int(0.25 * bw)
        ty1 = y1 + int(0.18 * bh)
        ty2 = y1 + int(0.52 * bh)
        patch = frame_bgr[ty1:ty2, tx1:tx2]
        if patch.size == 0:
            continue
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        grass_like = (lab[:, 1] < 122) & (lab[:, 2] > 132)
        fg = lab[~grass_like] if (~grass_like).sum() >= 8 else lab
        feats.append(np.median(fg, axis=0))
        valid_idx.append(i)
    labels = ["Team A"] * n
    if len(feats) < 3:
        return labels
    data = np.asarray(feats, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, clus, centers = cv2.kmeans(data, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    clus = clus.flatten()
    mapping = {0: "Team A", 1: "Team B"} if centers[0][0] < centers[1][0] else {0: "Team B", 1: "Team A"}
    for pos, (idx_orig, c_id) in enumerate(zip(valid_idx, clus)):
        dist_own = float(np.linalg.norm(data[pos] - centers[c_id]))
        labels[idx_orig] = "GK / Ref" if dist_own > 48.0 else mapping[int(c_id)]
    return labels


def finalize_browser_mp4(raw_mp4, out_mp4):
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(raw_mp4),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and Path(out_mp4).exists() and Path(out_mp4).stat().st_size > 0:
            Path(raw_mp4).unlink(missing_ok=True)
            return str(out_mp4)
    shutil.move(str(raw_mp4), str(out_mp4))
    return str(out_mp4)


def _draw_kick_skeleton(pil_im, kpts, kick):
    img = cv2.cvtColor(np.asarray(pil_im.convert('RGB')), cv2.COLOR_RGB2BGR)
    pts = np.asarray(kpts, dtype=float)
    kpts = _stabilize_leg_chirality(kpts, None)
    if pts.ndim != 2 or pts.shape[0] < 17:
        return img
    g = globals()
    c_hip = int(g.get('C_HIP', 0))
    l_hip = int(g.get('L_HIP', 1))
    l_knee = int(g.get('L_KNEE', 2))
    l_ank = int(g.get('L_ANK', 3))
    r_hip = int(g.get('R_HIP', 4))
    r_knee = int(g.get('R_KNEE', 5))
    r_ank = int(g.get('R_ANK', 6))
    c_sh = int(g.get('C_SH', 8))
    head = int(g.get('HEAD', g.get('NOSE', 10)))
    l_sh = int(g.get('L_SH', 11))
    l_elb = int(g.get('L_ELB', 12))
    l_wri = int(g.get('L_WRI', 13))
    r_sh = int(g.get('R_SH', 14))
    r_elb = int(g.get('R_ELB', 15))
    r_wri = int(g.get('R_WRI', 16))
    torso_edges = [
        (c_hip, c_sh),
        (c_sh, head),
        (l_hip, r_hip),
        (l_sh, r_sh),
        (l_sh, l_elb),
        (l_elb, l_wri),
        (r_sh, r_elb),
        (r_elb, r_wri),
    ]
    left_leg = [(l_hip, l_knee), (l_knee, l_ank)]
    right_leg = [(r_hip, r_knee), (r_knee, r_ank)]
    kick_upper = str(kick).upper()
    l_color = (0, 140, 255) if kick_upper == 'L' else (60, 210, 75)
    r_color = (0, 140, 255) if kick_upper == 'R' else (60, 210, 75)
    for edges, color, thick in [(torso_edges, (245, 245, 245), 2), (left_leg, l_color, 3), (right_leg, r_color, 3)]:
        for i, j in edges:
            if i < len(pts) and j < len(pts):
                p1, p2 = pts[i], pts[j]
                if np.all(np.isfinite(p1)) and np.all(np.isfinite(p2)):
                    cv2.line(img, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), color, thick, cv2.LINE_AA)
    for idx in range(min(17, len(pts))):
        pt = pts[idx]
        if np.all(np.isfinite(pt)):
            cv2.circle(img, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 235, 255), -1, cv2.LINE_AA)
    return img


def render_annotated_kick_video(artifacts, payload):
    frames_pil = artifacts.get("frames_pil") or []
    seq = artifacts.get("seq")
    if not frames_pil or seq is None:
        return None
    st = int(artifacts.get("strike_idx", len(frames_pil) // 2))
    kick = payload.get("kick", "R")
    metrics = payload.get("metrics", {})
    eff = payload.get("strike_efficiency", {})
    ball_xy = artifacts.get("ball_xy")
    out_dir = Path(tempfile.gettempdir()) / "pitchvision_replays"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "kick_raw.mp4"
    final_path = out_dir / "kick_slowmo_replay.mp4"
    w_out, h_out = 480, 560
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (w_out, h_out))
    trail = []
    for t, (pil_im, kpts) in enumerate(zip(frames_pil, seq)):
        ow, oh = pil_im.size
        panel = _draw_kick_skeleton(pil_im, kpts, kick)
        canvas = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        canvas[:] = (22, 26, 32)
        resized = cv2.resize(panel, (w_out, 460))
        canvas[0:460, 0:w_out] = resized
        if ball_xy is not None and st <= t <= st + 4 and t < len(ball_xy) and not np.isnan(ball_xy[t][0]):
            bx = int(ball_xy[t][0] * w_out / max(ow, 1))
            by = int(ball_xy[t][1] * 460.0 / max(oh, 1))
            if 0 <= bx < w_out and 0 <= by < 460:
                trail.append((bx, by))
        for p0, p1 in zip(trail[:-1], trail[1:]):
            cv2.line(canvas, p0, p1, (0, 140, 255), 3, cv2.LINE_AA)
        if trail:
            cv2.circle(canvas, trail[-1], 6, (0, 230, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"PitchVision 3DSP | Frame {t + 1}/{len(frames_pil)} | {kick}-Foot",
            (14, 488),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Knee: {metrics.get('strike_knee', 0)} deg | Lean: {metrics.get('trunk_lean', 0)} deg | Index: {eff.get('strike_index_100', 0)}/100",
            (14, 518),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (120, 225, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Tier: {eff.get('tier', 'Analyzed')} | Pro Twin #{payload.get('pro_twins', [{}])[0].get('id', 'N/A')}",
            (14, 544),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (130, 255, 160),
            1,
            cv2.LINE_AA,
        )
        repeats = 12 if t == st else 1
        if t == st:
            cv2.rectangle(canvas, (6, 6), (w_out - 6, 454), (0, 220, 255), 4)
            cv2.putText(canvas, "BALL IMPACT", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
        for _ in range(repeats):
            writer.write(canvas)
    writer.release()
    return finalize_browser_mp4(raw_path, final_path)


_orig_analyse_shot_frames = FootballAnalyticsPipeline.analyse_shot_frames


def _enhanced_analyse_shot_frames(self, *args, **kwargs):
    payload, artifacts = _orig_analyse_shot_frames(self, *args, **kwargs)
    payload["strike_efficiency"] = compute_strike_index(
        payload.get("metrics", {}), payload.get("percentiles_vs_200_pros", {})
    )
    artifacts["replay_video_path"] = render_annotated_kick_video(artifacts, payload)
    return payload, artifacts


FootballAnalyticsPipeline.analyse_shot_frames = _enhanced_analyse_shot_frames
