# Team 28 | Complete smart doorbell

The submission is in this folder. The Assignment 1 server and trained checkpoint live in `../app` and `../model` in the same repository. The original kit instructions are in README.md. Use the local templates in hub/reply.py. There is no Ollama dependency.

## Live demo

With the submitted sketch on the board, connect the ESP32-S3 native USB cable and close any serial monitor. From this folder, replace 7 with the instructor's day number.

```sh
python demo.py 7
```

The launcher checks Team 28 on localhost port 8001, the hub on 8000 and the board's models, placement and kernel. It starts missing servers, generates the scene and plays it once at real time. It closes only servers it starts. To specify a port, add `--port /dev/cu.usbmodem1101` or the native port shown by `python board_link.py ports`. A second USB serial adapter is for flashing. For a short rehearsal, use `python demo.py 1 --seconds 12`.

A successful evaluation ends with VALID. Confirm one battery estimate and template reply for every action. A transport failure requires a rerun. Do not tune on the demo day.

## Fresh setup

Use a full checkout of the repo and Python 3.13. From this directory on macOS:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-team28.txt
python board_link.py ports
```

The project used Arduino ESP32 3.3.13 with USB CDC on boot, 16 MB flash and OPI PSRAM. To reproduce the uploaded firmware, use the committed headers and substitute your USB serial adapter for PORT.

```sh
arduino-cli compile --fqbn esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M --upload -p PORT doorbell_system
```

The sketch selects SRAM and ESP-NN SIMD at startup. The local player paces USB writes in 64-byte pieces. Both networks use QAT8, with five inferences per second each. The chip accepts two consecutive matching windows and uses a six-second command window. The hub counts visitor actions, holds rings and message requests during DND and lets urgent actions through. No audio is sent to the hub.

## Evidence

- [Report](Team28_Smart_Doorbell.pdf) and [executed notebook](project_models.ipynb)
- [Benchmarks](board_check.json), [hardware scores](board_scores.json) and [twin scores](twin_scores.json)
- Four full run files plus the scene truth files. Recompute the scores with `python verify.py` and rebuild the PDF with `python report.py`.
- The notebook uses the five functions from Team 28's earlier gesture notebook. Run training only in a separate copy. New models require both exports, upload and new board measurements.
- The local training and evaluation versions differ from the starter environment. See requirements-team28.txt.

To repeat the experiment with both local services already running, use these commands for each day. Baseline uses gesture threshold 0.80. Final uses 0.88. The last SET persists until reset.

```sh
python board_check.py --port PORT
for day in 1 2; do
  python door_scene.py --team 28 --day "$day"
  python play_scene.py --team 28 --day "$day" --port PORT --hub http://127.0.0.1:8000 --tag baseline --set gest_thr=0.80
  python play_scene.py --team 28 --day "$day" --port PORT --hub http://127.0.0.1:8000 --tag final --set gest_thr=0.88
done
```

Repeat captures receive a timestamp. The verifier reads the four original names. Benchmarks are overwritten by board_check.py, so repeat in a fresh working copy.

## Viva walkthrough

Follow the first visitor on day one. A wave triggers visitor. The word on inside six seconds requests a message. The hub uses one visitor as rings_per_day and appends a battery estimate. Explain how a missed knock also loses the following command, why the 2-bit model still takes one byte per weight, and why SIMD may round differently from the twin. The battery model cannot see CPU time. The energy estimate adds incremental busy power to a single waiting baseline.

For an isolated DND regression test with the battery server running, use `python check_hub.py`. This uses a separate copy of the hub state, so it cannot clear the live visitor log.
