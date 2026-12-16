# GPU vs CPU timing, giantlayers 0.2.1 (2026-12-15)

Tempest node gpu048, NVIDIA A40, 8 CPU threads; model 3600 K, log g 1.0, 1 M☉, solar (the Dec-5 GPU test model),
`--table-cache` on the node. Logs: `gpu_timing_{gpu_cold,gpu_warm,cpu}.log`.

| run | iterations | wall (s) | s/iteration (all) | s/iteration after the first |
|---|---|---|---|---|
| `--gpu`, cold (builds kernels) | 6 | 54.1 | 4.0 | 2.8 |
| `--gpu`, warm | 6 | 36.8 | 3.8 | 2.8 |
| CPU, 8 threads | 6 | 87.5 | 11.5 | 7.8 |

The warm GPU run is 3.0× faster per iteration (2.8× after the first iteration; 2.4× in wall time including start-up).
max |T(GPU) − T(CPU)| = 0.000 K (identical to the printed precision). Cost 0.40 core-hours (8 CPUs × 3 min) + the GPU.
