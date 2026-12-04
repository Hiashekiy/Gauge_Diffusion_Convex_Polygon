# Delayed polygon-conditioned Gauge diffusion - audit

* dataset: `outputs\gauge_polygon_star\data\dataset_20261203_181659` (train sha256 `c0d31afd1cb4053a...`)
* diffusion variable: 20-d = 10 x 2
* feature recovery vs the dataset's own parameters: centre 2.84e-14 px, theta 1.78e-15 rad, scale 1.42e-14 px
* schedule: cosine, T=1000, abar_min=0.001, log-SNR -6.907 -> 10.094
* warm-start compatibility: True

## Candidate trigger timesteps

| t_m | abar | log-SNR | DDIM steps after t_m | post log-SNR share | valid features | residual p50 | vertex RMSE (px) |
|---|---|---|---|---|---|---|---|
| 900 | 0.0236 | -3.722 | 45 | 0.81 | 0.499 | 0.169 | 24.67 |
| 800 | 0.0931 | -2.276 | 40 | 0.73 | 0.881 | 0.045 | 20.50 |
| 750 | 0.1432 | -1.789 | 37 | 0.70 | 0.923 | 0.034 | 18.90 |
| 700 | 0.2019 | -1.375 | 35 | 0.67 | 0.922 | 0.038 | 16.75 |
| 650 | 0.2678 | -1.006 | 32 | 0.65 | 0.883 | 0.046 | 16.73 |
| 600 | 0.3393 | -0.666 | 30 | 0.63 | 0.921 | 0.035 | 14.55 |
| 500 | 0.4923 | -0.031 | 25 | 0.60 | 0.971 | 0.028 | 11.75 |
| 400 | 0.6460 | 0.601 | 20 | 0.56 | 0.986 | 0.026 | 8.74 |
| 300 | 0.7856 | 1.299 | 15 | 0.52 | 0.994 | 0.031 | 6.36 |

Model used for the recovery column: `delayed_checkpoint:outputs/delayed_polygon_gauge_diffusion/training/delayed_s0/best.pt`.

The frozen trigger is `trigger_timestep` in `configs/delayed_polygon_gauge.yaml`; the choice is recorded in `REPORT.md` together with this table.

Environment: {'python': '3.10.19', 'executable': 'E:\\CondaEnvData\\envs\\GGMPC\\python.exe', 'platform': 'win32', 'numpy': '2.2.6', 'scipy': '1.15.3', 'torch': '2.9.1+cu126', 'matplotlib': '3.10.7', 'pandas': '2.3.3', 'cuda_available': True, 'cuda_device': 'NVIDIA GeForce RTX 4070', 'torch_cuda': '12.6'}
