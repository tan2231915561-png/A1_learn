# ESP32-S3 Deployment

This directory contains the ESP-IDF firmware, generated model artifacts, and
deployment benchmarks for the trained A1 student policy.

The firmware shares the joint order and observation layout from
`configs/a1_interface.toml`:

- Joint order: `FR_hip`, `FR_thigh`, `FR_calf`, `FL_hip`, `FL_thigh`,
  `FL_calf`, `RR_hip`, `RR_thigh`, `RR_calf`, `RL_hip`, `RL_thigh`,
  `RL_calf`.
- Student observation size: 47.
- Action size: 12 joint position residuals.

Realtime control code must not allocate memory or block on logs inside the
policy loop.

## Model

Generated files:

- `models/a1_policy_model.h`
- `models/a1_policy_model.c`
- `models/policy_int8_report.json`

The first implementation uses a project-local INT8 MLP:

- observation size: 47
- action size: 12
- hidden dims: `[128, 128, 128]`
- activation: ReLU
- policy checksum: `0xed5b2dab`
- firmware app version: `a1-int8-ed5b2dab`

Regenerate from the final checkpoint:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/gogo-learn/tools/export_esp32_policy.py \
  --checkpoint /home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21/model_299.pt \
  --out-dir /home/cb/gogo-learn/deployment/esp32s3/models
```

## Build And Flash

Expected ESP-IDF path:

```bash
/home/cb/esp/esp-idf
```

Build and flash:

```bash
. /home/cb/esp/esp-idf/export.sh
cd /home/cb/gogo-learn/deployment/esp32s3
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
```

The attached board has 16 MB flash; `sdkconfig.defaults` sets the ESP-IDF
flash header to 16 MB.

Final USB board benchmark:

- Board: ESP32-S3 QFN56 rev v0.2, USB-Serial/JTAG, 8 MB PSRAM
- Port: `/dev/ttyACM0`
- App version: `a1-int8-ed5b2dab`
- Checksum: `0xed5b2dab`
- Latency: `runs=2000 avg_us=3474 min_us=3466-3467 max_us=3481-3482`

The current firmware runs a synthetic observation benchmark and prints policy
latency. It does not yet send joint targets to A1 motor hardware.
