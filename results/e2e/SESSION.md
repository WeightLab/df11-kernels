# End-to-end session, 2026-09-27 (A40)

- Pod: RunPod Secure Cloud, NVIDIA A40 (46 GB), driver 570.211.01, image
  `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`, 60 GB container disk. Rented
  16:00:19 UTC, deleted 16:28:54 UTC (about 29 minutes, $0.20 of balance; $0.49/h).
  No RTX 3090 was available in Community Cloud. The pod came up without port 22
  published; `runpodctl pod update <id> --ports 22/tcp` fixed it.
- Software (`pip_freeze_A40.txt`): torch 2.9.1+cu128, transformers 4.57.6, dfloat11
  0.5.0, cupy-cuda12x 14.2.0. Models: Qwen3-0.6B (revision `main`), Qwen3-8B (revision
  b968826d9c46dd6066d109eabc6255188de91218), compressed by df11pack 0.1.0, default mode.
- Runs:
  1. commit 24eb7dd: stopped at import, `cannot import name 'no_init_weights' from
     'transformers.modeling_utils'` (dfloat11 0.5.0 with transformers 5.17.0). Its logs
     stayed on the pod and are not kept; the error is quoted here from the console.
     transformers pinned to 4.57.6 (commit 1ef99aa).
  2. commit 1ef99aa: complete (`attempt_1ef99aa/`). The patched run's peak memory was
     read after `check_weights`, which holds two decoded copies of each module, so its
     `gpu_peak_GB` (15.53) is not comparable with the official one (12.55).
  3. commit 2abb3da: the same with the peak read before `check_weights`; the files in
     this directory. Its times agree with run 2 to within 2.0% (0.6B) and 0.2% (8B).
- SM clock while the GPU was busy: 1,620-1,710 MHz (`gpu_monitor_A40.csv`, 2 s samples).
- Command: `W=/root/w X=/root/x bash pod/run_e2e.sh`, detached with `setsid nohup`.
