# PitchVision: Multimodal Computer Vision, Biomechanical Kinematics, and Vision-Language Football Analytics

PitchVision is a modular artificial intelligence system for football technical strike analysis, longitudinal player progression tracking, and tactical pitch control modeling. The architecture integrates multi-object tracking, fine-tuned 17-keypoint sports pose estimation, second-order Viterbi dynamic programming, cross-modal pro-database retrieval, telemetry-grounded vision-language synthesis, and planar pitch homography into a single inference pipeline.

---

## System Architecture

The runtime is decoupled into three layers:

1. **Perception and Kinematic Extraction Engine (`football_pipeline.py`):** Executes detection, tracking, 17-keypoint pose estimation, Viterbi leg-chirality stabilization, pro-twin retrieval, tactical pitch homography, and vision-language synthesis.
2. **Longitudinal Telemetry and Training Engine (`player_tracker.py`):** Manages SQLite session persistence, bilateral left/right symmetry evaluation, progression visualizations, and adaptive 7-day training micro-cycles.
3. **Interactive Diagnostic Studio (`app.py`):** Exposes a four-tab Gradio interface with executive KPI cards, slow-motion skeleton overlays, visual Top-3 pro comparisons, and telemetry-locked VLM diagnostic lenses.

```text
+--------------------------------------------------------------------------------+
|                               VIDEO INPUT STREAM                               |
|        Single-Player Technical Strike Clip  OR  Wide-Angle Match Footage       |
+---------------------------------------+----------------------------------------+
                                        |
                    Frame Subsampling (cv2.grab / cv2.retrieve)
                                        |
          +-----------------------------+-----------------------------+
          |                                                           |
          v                                                           v
+-----------------------------------+                       +-----------------------------------+
|  TECHNICAL BIOMECHANICS PIPELINE  |                       |     TACTICAL MATCH PIPELINE       |
+-----------------------------------+                       +-----------------------------------+
| 1. YOLO26l + BoT-SORT Tracking    |                       | 1. YOLO26l + BoT-SORT Detection   |
|    Player & ball localization;    |                       |    Multi-player bounding boxes    |
|    frame-boundary exit guard      |                       |    and temporal track IDs         |
|                                   |                       |                                   |
| 2. ViTPose-B (Fine-Tuned 3DSP-17) |                       | 2. Jersey RGB K-Means Clustering  |
|    17-keypoint sports skeleton    |                       |    Unsupervised Home vs. Away     |
|    estimation per sampled frame   |                       |    team assignment                |
|                                   |                       |                                   |
| 3. 2nd-Order Viterbi Decoding     |                       | 3. RANSAC Planar Pitch Homography |
|    Temporal leg-chirality lock    |                       |    Image footpoints projected to  |
|    and exact impact detection     |                       |    canonical 105 m x 68 m plane   |
|                                   |                       |                                   |
| 4. Anthropometric Normalization   |                       | 4. Euclidean Voronoi Tessellation |
|    7 torso-scaled metrics ranked  |                       |    7,140 sq.m grid ownership,     |
|    against 200-pro percentiles    |                       |    compactness & sprint telemetry |
|                                   |                       +-----------------+-----------------+
| 5. Cross-Modal Pro-Twin Retrieval |                                         |
|    SigLIP + 3DSP-17 matching to   |                                         |
|    Top-3 professional references  |                                         |
+-----------------+-----------------+                                         |
                  |                                                           |
                  +-----------------------------+-----------------------------+
                                                |
                                                v
                    +-------------------------------------------------------+
                    |       QWEN3-VL-8B-INSTRUCT TELEMETRY TRANSLATOR       |
                    |  Ingests impact pixels + verified 3DSP-17 telemetry   |
                    |  to synthesize grounded coaching & diagnostic lenses  |
                    +---------------------------+---------------------------+
                                                |
                                                v
                    +-------------------------------------------------------+
                    |       SQLITE PROGRESSION STORE & GRADIO STUDIO        |
                    |  Bilateral symmetry, trend curves & 7-day micro-cycle |
                    +-------------------------------------------------------+
```

---

## Architectural Subsystems

### 1. Multi-Object Detection, Tracking, and Ball Kinematics
* **Backbone:** `YOLO26l` coupled with `BoT-SORT` multi-object tracking across subsampled RGB sequences (`max_frames=48` for strike clips; `max_frames=32` for tactical match clips).
* **Frame-Boundary Exit Guard:** Monitors bounding-box proximity to image edges and suppresses skeleton rendering when anatomical joints exit the camera frustum, preventing edge-clamped keypoint artifacts.
* **Post-Impact Ball Velocity:** Tracks ball centroid displacement across post-contact frames and scales pixel velocity via instantaneous torso-length calibration to estimate exit speed in m/s and km/h.

### 2. Pose Estimation and Second-Order Viterbi Chirality Stabilization
* **Pose Backbone:** `ViTPose-B` fine-tuned on the 3DSP 17-keypoint soccer pose dataset (`alasaar/footballer-vitpose`).
* **Chirality Ambiguity Resolution:** Rapid hip rotation and self-occlusion during a football kick frequently induce left/right limb swaps in frame-wise 2D pose estimators. Joint-label assignment across the temporal sequence is formulated as a **second-order Viterbi decoding** problem over anatomical transition costs and velocity continuity, locking kicking-leg and standing-plant-leg identity across all frames.
* **Impact Phase Localization:** Detects the exact ball contact frame (`strike_frame`) via minimum ankle-to-ball distance combined with peak ankle deceleration, rendering a native-aspect-ratio slow-motion replay with distinct color channels for the kicking leg, standing plant leg, post-impact ball trajectory, and impact frame.

### 3. Scale-Invariant Biomechanical Telemetry and Skill Calibration
To eliminate camera distance and focal-length variance, linear displacements and velocities are normalized by instantaneous torso length (Euclidean distance between mid-shoulder and mid-hip keypoints).

| Metric Key | Biomechanical Checkpoint | Unit | Phase Evaluated | Kinematic Role |
| :--- | :--- | :--- | :--- | :--- |
| `strike_knee` | Kicking Knee Extension | deg | Ball Impact | Controls force transfer and foot rigidity through contact |
| `plant_knee` | Standing Plant Knee Flexion | deg | Plant / Impact | Absorbs approach momentum and stabilizes pelvic rotation |
| `trunk_lean` | Upper-Body Trunk Lean | deg | Ball Impact | Governs vertical launch angle and ball trajectory ceiling |
| `backswing_knee` | Backswing Heel Fold | deg | Wind-Up Peak | Quantifies elastic quadriceps loading prior to swing whip |
| `foot_speed` | Peak Kicking Foot Swing Speed | torso/s | Pre-Impact Swing | Scale-invariant angular-to-linear ankle velocity |
| `balance_arm` | Non-Kicking Balance Arm Angle | deg | Ball Impact | Counter-balances rotational torque around the plant hip |
| `stance` | Contact Stride Width | torso units | Ball Impact | Measures ankle-to-ankle spacing for swing clearance |

Extracted measurements are ranked against empirical cumulative distributions computed from a **200-shot professional reference database** (`percentiles_vs_200_pros`) and evaluated against target operating bands across five technical profiles: `Power Shot`, `Curled / Finesse Finish`, `Driven / Long Pass`, `First-Touch Control`, and `Penalty / Set-Piece Strike`.

### 4. Cross-Modal Pro-Twin Retrieval
* **Candidate Matching:** Queries the 200-shot professional database by filtering on kicking-foot chirality and ranking candidates through a composite similarity score combining `SigLIP` visual-perspective embeddings, planar pitch orientation, and normalized 3DSP-17 joint-angle distance.
* **Visual Verification:** Generates side-by-side annotated skeleton overlays (`render_top3_twin_gallery`) pairing the user's impact frame with the Top-3 matched professional reference frames, similarity percentages, fixture metadata, and match timestamps.

### 5. Telemetry-Grounded Vision-Language Synthesis (`Qwen3-VL-8B-Instruct`)
* **Architectural Role:** `Qwen3-VL-8B-Instruct` operates as a multimodal telemetry translator rather than an unconstrained conversational agent. It ingests the side-by-side impact frame alongside structured 3DSP-17 angles and pro percentile rankings to synthesize human-readable coaching feedback.
* **Grounding Constraints:** Interactive follow-up analysis is structured around four deterministic, telemetry-locked diagnostic lenses (`Shot Power & Kinetic Chain`, `Ball Trajectory & Contact`, `Gap vs. Pro Twin #1`, and `Targeted Solo Wall Drill`) restricted strictly to measured telemetry and visible impact posture.

### 6. Longitudinal Progression and Bilateral Symmetry Engine (`player_tracker.py`)
* **Persistence:** Logs per-session biomechanical telemetry, skill mode, kicking foot, and composite score into a local SQLite database (`player_sessions.db`).
* **Bilateral Analytics:** Computes Left vs. Right foot performance averages, bilateral symmetry index (%), longitudinal progression curves against pro median benchmarks, and an adaptive 7-day solo and partner training micro-cycle targeting the player's lowest-percentile kinematic checkpoint.

### 7. Tactical Pitch Homography and Euclidean Voronoi Space Control
* **Pitch Coordinate Mapping:** Projects tracked Home and Away player bounding-box footpoints onto a canonical 105 m x 68 m (7,140 sq.m) pitch plane using RANSAC planar homography and unsupervised jersey RGB clustering.
* **Spatial Partitioning:** Discretizes the pitch into a 105 x 68 uniform grid (1 sq.m per cell) and assigns each grid cell to the nearest tracked player via Euclidean Voronoi tessellation:

$$
R_i = \left\lbrace \mathbf{g} \in [0, 105] \times [0, 68] \quad \middle| \quad \lVert \mathbf{g} - \mathbf{p}_i \rVert_2^2 \le \lVert \mathbf{g} - \mathbf{p}_j \rVert_2^2, \quad \forall j \neq i \right\rbrace
$$

* **Tactical KPIs:** Aggregates team pitch control share (%), team shape compactness (m), peak off-ball sprint velocity (km/h), and projected 90-minute work rate (km).

---

## Inference Optimization Architecture

To minimize end-to-end latency on single-GPU environments without modifying model weights, reasoning depth, or kinematic accuracy, `enable_pipeline_speedups` applies five lossless runtime optimizations:

| Optimization Stage | Mechanism | Accuracy / Reasoning Impact |
| :--- | :--- | :--- |
| Vision Backbone Autocast | `torch.inference_mode()` + FP16 CUDA autocast + `cudnn.benchmark` | `0.0000` metric delta across all 7 biomechanical angles |
| VLM Attention Kernels | Flash SDPA and Memory-Efficient SDPA enabled with KV-cache reuse | Preserves full `Qwen3-VL-8B` thinking chain and token budget |
| 28px-Aligned VLM Prefill | Resizes internal VLM image copy to multiples of 28 px (`max_side=672`) | Aligns with 14x14 ViT patch + 2x2 spatial merger; UI stays full-res |
| Video Frame Grabbing | Two-step `cap.grab()` + `cap.retrieve()` during subsampling | Skips BGR color decoding on un-sampled frames |
| Primary Twin Canvas Reuse | Reuses right-half crop of Primary Twin comparison in Top-3 Gallery | Eliminates redundant full-canvas image composition |

---

## Repository Structure

```text
pitchvision-football-ai/
├── football_pipeline.py   # YOLO26l + BoT-SORT, ViTPose-B, Viterbi decoder, SigLIP retrieval, Qwen3-VL-8B, Voronoi tactics
├── player_tracker.py      # SQLite session store, bilateral symmetry metrics, progression plots, 7-day training plan
├── app.py                 # 4-tab Gradio Studio UI, telemetry-locked VLM lenses, and Top-3 Pro Twins gallery
├── requirements.txt       # Python package dependencies
└── README.md              # System architecture and technical documentation
```

---

## Setup and Execution

```bash
git clone https://github.com/alasaar/pitchvision-football-ai.git
cd pitchvision-football-ai
pip install -r requirements.txt
```

```python
import football_pipeline
import app

pipe = football_pipeline.FootballAnalyticsPipeline()
football_pipeline.enable_pipeline_speedups(pipe)
app.launch_app(pipe, share=True)
```
