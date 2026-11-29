# The Doorbell's Ears

We sent 144 one-second synthetic clips to an ESP32-S3. The board saved the recording and sent audio features back to the laptop.

## Mission 1. The pipe

### Aim
Find a link that can carry the audio in real time without dropping packets.
### Background
UART uses ten wire bits to send one byte. At 2 Mbaud that gives a limit of 200 kB/s before packet overhead.
### Prediction
We expected only 8 kHz int8 to fit at 115,200 baud. At 2 Mbaud, we expected every format we tried to fit.
### Method
We timed UART and native USB transfers on the board and checked sample counts, sequence numbers and CRCs.
### Observations
UART reached about 11.4, 90.4 and 194 kB/s at 115,200, 921,600 and 2 Mbaud. Native USB kept up at twice real time with features on. Sending as fast as possible over USB lost about 97% of the samples.
### Analysis
The laptop's USB writes hid the loss. The selected stream needed 32.65 kB/s with headers, well within the UART rate.
### What we learnt
Use the board's clock and check what arrived.
### LLM log
Claude estimated 0.3–1 MB/s for native USB. We checked what the board received.

## Mission 2. Audio format and storage

### Aim
Pick an audio format and check that the recording survives a power cycle.
### Background
Without a filter, downsampling can make high-frequency noise show up as a lower tone. PSRAM loses its contents when the board turns off.
### Prediction
The 7,320 Hz whine should appear at 680 Hz in unfiltered 8 kHz audio. The full 16 kHz int16 recording should take 4.61 MB and fit in PSRAM.
### Method
We compared the spectra, saved the recording from PSRAM to LittleFS and read it back after unplugging the board.
### Observations
The unfiltered 8 kHz audio had a peak at 680 Hz. Int16 at full scale gave 82.7 dB signal-to-quantisation-noise ratio on the speech clip. Saving took about 34 s, and the CRC still matched after restarting.
### Analysis
Filtering removed the false tone. The custom LittleFS partition had enough room for the full recording.
### What we learnt
Check the available memory before streaming, then read the saved file back after a restart.
### LLM log
Claude helped diagnose the partition issue and draft the save code.

---

## Mission 3. Features on the board

### Aim
Calculate 40 log-mel features per frame while the audio is coming in.
### Background
A 30 ms window moves forward every 20 ms, so the board has 20 ms to process each frame.
### Prediction
We expected a 50-fold speedup and agreement with NumPy within 0.01 dB.
### Method
We replaced the DFT with an FFT, reused lookup tables and skipped zero mel weights. The board and NumPy used the same samples.
### Observations
The starter took 1.87 s per frame. The FFT version took 0.70 ms over UART and 1.31 ms over native USB. The board and NumPy differed by at most about 0.0001 dB.
### Analysis
The FFT fit the time budget. The link still had to carry the feature replies.
### What we learnt
Compare the feature values first. Then time the full stream with features turned on.
### LLM log
Claude helped with the FFT and host test. It underestimated the starter's runtime.

## Mission 4. Packet loss and labelling

### Aim
Count missing packets and keep the feature labels aligned after a gap.
### Background
Sequence numbers show which packets are missing. CRCs tell us whether received data is corrupt.
### Prediction
We expected 2,304,000 samples in 7,200 data packets, giving 7,199 feature frames. Skipping three selected packets should remove 960 samples and five feature frames.
### Method
We ran the full stream over both links, then skipped packets 10, 11 and 200 and checked which frames came back.
### Observations
Both full runs matched the expected counts with zero gaps or CRC errors. The skip test found all three gaps and five missing frames. We flagged 143 frames that crossed clip boundaries.
### Analysis
Using packet numbers for sample positions kept later frames on the same 320-sample grid after a loss.
### What we learnt
The skip test showed that the counters caught loss and the labels stayed aligned.
### LLM log
Claude helped write the gap handling and the frame counter.

---

## Mission 5. Laptop vs board

### Aim
Check whether using the board's features changes classifier accuracy.
### Background
Sampling and quantisation can change the input before the board calculates any features.
### Prediction
We expected 16-bit audio to keep the same accuracy, full-scale int8 to drop to about 60%, and unfiltered 8 kHz audio to affect the bands near 680 Hz.
### Method
We trained a nearest-centroid classifier on 96 clips and tested both sets of features on the same 48 clips. We left out frames that crossed clip boundaries.
### Observations
At 16 kHz, int16 gave 87.5% on both laptop and board. Full-scale int8 dropped the board result to 60.4%. At 8 kHz, the unfiltered board result was 18.8%, compared with 75.0% for filtered laptop audio.
### Analysis
The board and NumPy agreed within about 0.0001 dB on identical quantised samples. The accuracy drops came from the audio settings.
### What we learnt
We would keep 16-bit audio for this setup. We would need real speech and different rooms to say how well it works outside the lab.
### LLM log
Claude helped write the comparison and classifier. We checked the simulation against board output.

## Commitment memo

### To the doorbell team
Send filtered 16 kHz int16 audio at full scale over UART at 2 Mbaud, with 320 samples per packet. The link carried about 194 kB/s and the stream needs 32.65 kB/s.

Use a 30 ms Hann window, 20 ms hop and 512-point FFT. The 40 log-mel bands come back at 9.05 kB/s. Buffer audio in PSRAM, then save it to LittleFS. The full UART run had no missing packets, and the flash CRC matched after power cycling.

The current save deletes the old file first. A power cut during the write can lose both recordings. We would write to a temporary file and check its CRC before replacing the old one.

---

## LLM log

We used Claude in Claude Code for setup, experiment scripts, firmware and the first draft. Codex helped edit and format the report.

### Mission 1
We asked how fast USB could send audio. The board's sample count showed how much it could actually receive.
### Mission 2
We asked why LittleFS reported so little space. We checked the partition layout and tested the new save code by power cycling the board.
### Mission 3
We asked how to speed up the feature code. NumPy checked the values, and the board gave us the timing.
### Mission 4
We asked how to keep frame positions after a gap. We forced three packets to go missing and checked which frames were lost.
### Mission 5
We asked for a simple classifier and ran it with simulated and recorded board features.

## Team reflection

The USB run made us rethink our setup. The laptop had finished sending, but the board's count was short. If we started again, we would put the packet counter in place before testing link speed.

The feature comparison also changed how we looked at the accuracy drop. Once both sides used the same samples, the values nearly matched. Next time we'd test real voices at different levels and cut power during a save.
