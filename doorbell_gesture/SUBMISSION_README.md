# Team 28 — Assignments 3 & 4 submission

Course kit instructions are in README.md. This submission uses the supplied synthetic windows, not a physical IMU. The four top-level results JSONs are exact copies of run 1; all three runs are preserved in measurements/. The notebook's training outputs are retained; post-training analysis was executed against the saved NPZ files without retraining. Do not rerun model training or overwrite the NPZ files unless remeasuring the board.

Arduino CLI settings: esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M, ESP32 core 3.3.13. Upload on COM UART; benchmark over native USB CDC. board_link.py includes the tested 64-byte paced transfer patch. board_link.py.original is the pre-patch copy. The last uploaded model was PTQ2; doorbell_gesture/model.h matches exported_headers/ptq2/model.h byte-for-byte. Other model headers are also preserved under exported_headers/. Export the desired model before compiling and uploading.

Report uses run 1 notebook plots and three-run mean tables. The predicted cold-cache behavior was not observed; full cache eviction was not independently verified. Team members must review the collective contribution statement and complete the required video before submitting. No old assignment files are to be changed.
