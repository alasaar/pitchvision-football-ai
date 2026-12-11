# PitchVision AI: Unified Football Tactical and Biomechanical Analytics

PitchVision AI combines wide-angle match telemetry with close-up kick biomechanics in a single automated video pipeline. An adaptive view-router inspects player bounding-box scale to route wide broadcast footage through multi-player tracking and 2D pitch homography, while routing close-up player shots through a fine-tuned 3DSP ViTPose-B model, a 200-shot professional reference database, and Qwen3-VL-8B-Instruct.

## System Architecture

1. **Automated View Router**
   * Evaluates 75th-percentile player bounding-box height (`>= 180 px` or `>= 22%` of frame height) to select `WIDE_TACTICAL` or `BIOMECHANICAL_KICK` mode automatically.
2. **Wide Tactical Mode**
   * **Detection and Tracking:** YOLO26l with BoT-SORT multi-object tracking for outfield players.
   * **Small-Ball Recovery:** Motion-predicted 512x512 ROI search with 6-tile pitch fallback and linear gap interpolation.
   * **Metric Pitch Calibration:** RANSAC planar homography projecting pixel coordinates onto a standardized `105m x 68m` FIFA pitch to compute player sprint speeds (`m/s`), ball velocity (`m/s`), and carrier spacing (`m`).
3. **Biomechanical Kick and 200-Shot Pro Twin Mode**
   * **Pose Estimation:** Fine-tuned ViTPose-B (`alasaar/footballer-vitpose`) decoded via temperature-scaled soft-argmax with horizontal flip test-time augmentation onto the 17-point 3DSP schema.
   * **Kinematic Extraction:** Savitzky-Golay trajectory smoothing followed by hip-centered, torso-normalized measurement of 7 biomechanical metrics (`backswing_knee`, `strike_knee`, `plant_knee`, `trunk_lean`, `balance_arm`, `stance`, `foot_speed`).
   * **Pro Twin Retrieval:** Ranks the player's 7-frame motion window (`-4..+2` frames around contact, left-footed shots mirrored) by mean L2 distance against 200 professional Premier League shots (`pro_motion.npz` and `pro_db.csv`).
4. **Grounded Vision-Language Reporting**
   * Qwen3-VL-8B-Instruct synthesizes visual overlays and precomputed JSON telemetry into structured tactical or biomechanical coaching reports.

## Repository Structure

```text
pitchvision-football-ai/
├── football_pipeline.py
├── app.py
├── requirements.txt
├── README.md
├── assistant_data/
│   ├── pro_db.csv
│   ├── pro_motion.npz
│   └── pro_frames/
└── examples/
    ├── test_shot_00001/
    ├── test_shot_00002/
    └── test_shot_00003/
```

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```
