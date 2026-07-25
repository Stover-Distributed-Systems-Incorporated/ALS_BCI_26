# v1 instrument diagnostics (17 sessions so far)

**P1 blow-ups (adaptation made it WORSE):** 29 rung-sessions
  - t15.2024.03.15 [dense] recovered -18.1 pts
  - t15.2024.03.17 [rotation] recovered -15.2 pts
  - t15.2024.05.10 [rotation] recovered -8.8 pts
  - t15.2024.07.19 [lowrank8] recovered -4.5 pts
  - t15.2024.07.21 [rotation] recovered -3.7 pts
  - t15.2024.07.28 [rotation] recovered -1.1 pts
  - t15.2025.01.10 [diagonal] recovered -5.5 pts
  - t15.2025.01.10 [lowrank8] recovered -2.8 pts
  - t15.2025.01.10 [rotation] recovered -4.5 pts
  - t15.2025.01.12 [lowrank8] recovered -0.9 pts
  - t15.2025.03.14 [diagonal] recovered -11.1 pts
  - t15.2025.03.14 [lowrank8] recovered -4.4 pts
  - t15.2025.03.14 [dense] recovered -7.1 pts
  - t15.2025.03.16 [diagonal] recovered -0.8 pts
  - t15.2025.03.16 [lowrank8] recovered -3.0 pts
  - t15.2025.03.30 [diagonal] recovered -4.6 pts
  - t15.2025.03.30 [lowrank8] recovered -5.4 pts
  - t15.2025.04.13 [diagonal] recovered -4.0 pts
  - t15.2025.04.13 [lowrank8] recovered -5.7 pts
  - t15.2025.04.13 [rotation] recovered -2.9 pts
  - t15.2025.04.13 [dense] recovered -7.3 pts
  - t15.2023.08.27 [diagonal] recovered -2.7 pts
  - t15.2023.08.27 [lowrank8] recovered -3.5 pts
  - t15.2023.08.27 [rotation] recovered -5.5 pts
  - t15.2023.08.27 [dense] recovered -9.3 pts
  - t15.2023.10.15 [diagonal] recovered -1.5 pts
  - t15.2023.10.15 [lowrank8] recovered -2.0 pts
  - t15.2023.10.15 [rotation] recovered -0.3 pts
  - t15.2023.10.15 [dense] recovered -3.2 pts

**P2 dense-is-not-an-upper-bound (dense recovered < a lower rung):** 11/17 sessions
  - t15.2024.02.25: dense +8.1 < best-lower +17.0
  - t15.2024.03.15: dense -18.1 < best-lower +10.7
  - t15.2024.06.14: dense +18.3 < best-lower +19.6
  - t15.2024.07.28: dense +0.5 < best-lower +8.8
  - t15.2025.01.12: dense +26.6 < best-lower +28.7
  - t15.2025.03.14: dense -7.1 < best-lower +0.1
  - t15.2025.03.16: dense +4.1 < best-lower +7.3
  - t15.2025.03.30: dense +1.6 < best-lower +14.4
  - t15.2025.04.13: dense -7.3 < best-lower -2.9
  - t15.2023.08.27: dense -9.3 < best-lower -2.7
  - t15.2023.10.15: dense -3.2 < best-lower -0.3

**P3 recovery monotone in capacity:** 0/17 sessions (a clean DOF ladder would be most of them)

**P4 rotation rung across sessions:** mean +4.6 SD 11.4 range [-15.2,+28.7], 8 negative — the readout-failure rung is unstable.

**P5 shuffled-label null "helped" (should never):** 0 rung-sessions (0 is good — confirms recovery is label-driven)

## Verdict
v1 as configured (Adam lr=0.02, fixed 150 steps, no early stop, bias in every rung, rotation mislabeled as low-DOF) is an UNSTABLE instrument: it blows up on some sessions and its DOF ordering is not capacity-monotone. Readings cannot be trusted until v2 (monitor-split early stopping + lower LR + grad clip + no-bias rotation + label-free CORAL rung + planted-ground-truth calibration) is validated. This is the motivation for v2, measured.