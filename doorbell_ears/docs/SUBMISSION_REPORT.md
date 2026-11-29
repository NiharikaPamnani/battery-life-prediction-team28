# The Doorbell's Ears

We streamed 144 one-second synthetic audio clips to an ESP32-S3 and checked whether it could store the recording, extract audio features in real time, and return them without loss.

## Mission 1. The pipe

### Aim
Find a link that can carry audio in real time without dropping packets.
### Background
The UART bridge uses ten wire bits per byte. A native USB write can finish on the laptop before the board reads the data.
### Prediction
At 115,200 baud, only 8 kHz int8 should fit among the tested formats. At 2 Mbaud, the UART ceiling is 200 kB/s. Claude estimated 0.3–1 MB/s for native USB.
### Method
We timed transfers on the board and compared the received sample count, packet sequence numbers and CRCs.
### Observations
The UART bridge carried about 11.4, 90.4 and 194 kB/s at 115,200, 921,600 and 2 Mbaud. Native USB was lossless at 4× speed with features off and 2× with features on. Unpaced USB lost about 97% of the samples.
### Analysis
USB writes on the laptop hid losses at the receiver. The 2 Mbaud UART had room for the selected stream's 32.65 kB/s, including headers.
### What we learnt
Measure throughput at the receiver and check the counts before calling a transfer successful.
### LLM log
Claude estimated USB throughput and explained the UART limit. We checked both against board timings and packet counts.

## Mission 2. Audio format and storage

### Aim
Choose an audio format and verify that a full recording survives a power cycle.
### Background
Downsampling without a filter can fold high-frequency noise into the speech band. PSRAM holds data while powered. Flash keeps it after power-off.
### Prediction
At 8 kHz, the 7,320 Hz whine should appear at 680 Hz without filtering. The 16 kHz int16 recording should take 4.61 MB, which fits in PSRAM.
### Method
We compared spectra and quantisation error, streamed the recording into PSRAM, saved it to LittleFS and read it back after unplugging the board.
### Observations
The unfiltered 8 kHz signal showed a 680 Hz peak. Int16 at full scale gave 82.7 dB signal-to-quantisation-noise ratio on the speech clip. The 4.61 MB recording took about 34 s to save and its CRC still matched after power-up.
### Analysis
The anti-alias filter prevents the false tone. The custom flash partition leaves room for the full recording.
### What we learnt
Check the largest free memory block and verify the file after a restart.
### LLM log
Claude helped diagnose the partition settings and draft the save code. We checked the partition and verified the file with a CRC after power cycling.

---

## Mission 3. Features on the board

### Aim
Compute 40 log-mel features per frame while the audio is still arriving.
### Background
A 30 ms window advances every 20 ms, so the board has 20 ms to process each frame.
### Prediction
We expected an FFT to be about 50× faster than the starter's direct DFT and within 0.01 dB of NumPy.
### Method
We reused FFT lookup tables and skipped zero mel weights. We compared both implementations with NumPy on the same input and timed them on the board.
### Observations
The starter took 1.87 s per frame. The new version took 0.70 ms on UART and 1.31 ms on native USB. The largest difference from NumPy was about 0.0001 dB.
### Analysis
The FFT brought compute well within the 20 ms budget. A fast feature calculation still needs a link that can carry the replies.
### What we learnt
We checked numerical agreement first, then tested whether the full pipeline could keep up.
### LLM log
Claude helped write the FFT and suggested a host comparison. Its estimate for the starter DFT was too optimistic, so we used measured timings.

## Mission 4. Packet loss and labelling

### Aim
Account for every packet and feature frame, and keep labels aligned after a gap.
### Background
Sequence numbers reveal missing packets. CRCs detect corrupted data. The packet sequence also identifies where its samples belong.
### Prediction
We expected 2,304,000 samples in 7,200 data packets plus an end packet, producing 7,199 feature frames. Skipping packets 10, 11 and 200 should remove 960 samples and five feature frames.
### Method
We ran the full stream on native USB and UART, injected three packet losses, and labelled returned frames using their sample positions.
### Observations
Both full runs matched the expected counts with zero gaps or CRC errors. The skip test found all three gaps and five missing frames. The dataset flags 143 frames that cross clip boundaries.
### Analysis
Computing positions from packet sequence numbers kept later frames on the 320-sample hop grid after a loss.
### What we learnt
A deliberate loss showed that the counter could detect missing packets and that the labels stayed aligned.
### LLM log
Claude helped draft the sequence-based resync and frame accounting. We checked both with the skip test and the two complete runs.

---

## Mission 5. Laptop vs board

### Aim
Check whether features returned by the board change a classifier's predictions.
### Background
Feature differences can come from sampling and quantisation before the board, or from the board's own calculation.
### Prediction
From our simulation, we expected 16-bit audio to preserve accuracy, full-scale int8 to cut it to about 60%, and unfiltered 8 kHz to distort the bands near 680 Hz.
### Method
We aligned frames by sample position and excluded boundary frames. We trained a nearest-centroid classifier on 96 clips and tested laptop and board features on the same 48 clips.
### Observations
At 16 kHz, int16 gave 87.5% on both laptop and board. Full-scale int8 gave 60.4% on the board. Unfiltered 8 kHz gave 18.8% on the board, compared with 75.0% for the filtered laptop reference at 8 kHz.
### Analysis
With identical quantised inputs, the board and NumPy agreed to about 0.0001 dB. Quantisation and aliasing explain the accuracy drops in these runs.
### What we learnt
Keep 16-bit audio at the tested rate. The classifier result applies to synthetic speech in one simulated room.
### LLM log
Claude helped draft the feature comparison and classifier. We ran the simulation first and checked it against real board output.

## Commitment memo

### To the doorbell team
We would use filtered 16 kHz int16 audio at full scale and stream in real time over the UART bridge at 2 Mbaud, using 320 samples per packet. The measured link capacity was about 194 kB/s, almost six times the 32.65 kB/s input requirement.

On the board, we would use a 30 ms Hann window, a 20 ms hop and a 512-point FFT to return 40 log-mel bands at about 9.05 kB/s. The full UART rehearsal matched all packet and frame counts. The recording fits in PSRAM and the flash copy passed a checksum check after power cycling.

The current save routine deletes the previous file before writing the new one. Before using it outside the lab, we would write to a temporary file, verify its CRC and then replace the old recording.

---

## LLM log

We used Claude in Claude Code to help set up the ESP32 tools, draft much of the experiment code and firmware changes, interpret results and draft the original write-up. Codex helped condense and format this submission from the recorded experiments.

### Mission 1
We asked for a USB throughput estimate and an explanation of UART framing. Board timings and packet counts showed how much data actually arrived.
### Mission 2
We asked about OPI PSRAM, the LittleFS partition and how to verify a save. We checked the built partition and compared recording CRCs before and after power cycling.
### Mission 3
We asked about FFT timing and ways to speed up feature extraction. The host comparison checked numerical agreement and the board runs checked timing.
### Mission 4
We asked how to detect gaps and keep labels aligned. The deliberate skip test verified the missing packet and frame positions.
### Mission 5
We asked for help comparing feature distributions and testing a simple classifier. We checked the simulation against features captured from the board.

## Team reflection

The biggest surprise was that native USB could accept writes quickly while the board lost samples. Counting packets at the receiver made the problem clear. The skip test then showed why it matters to check whether the counters can actually detect the failure they are meant to catch.

The FFT brought feature extraction within the timing budget, but audio format had the clearest effect on the classifier. Using identical quantised samples for the NumPy and board comparisons helped us trace the accuracy drop back to the input settings.

If we repeated the project, we would test packet loss and power failure earlier. We would also collect real speech in several rooms and at different levels before choosing a lower-bit-depth format.
