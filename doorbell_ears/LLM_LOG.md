# LLM log — Team 28, Module 2

The README (section 6) asks for an LLM log for every mission. This file records what an
LLM (Claude, in Claude Code) did on 28 Nov 2026, so the team can declare it honestly and
check that every member can explain each piece. **The board is the judge:** every claim
below that can be tested is still to be tested on our board.

## Session 1 — 28 Nov 2026: set-up, offline analysis, sketch changes

| What we asked / what it did | What it produced | How we checked it |
|---|---|---|
| Read the README and starter code, find our team | Team 28 (from Assignment 1); not in `TEAMS.csv` (1–27) | **To confirm with the instructor** |
| Set up the tools | Python 3.12 venv, `arduino-cli`, esp32 core 4.0.0 (README says 3.x) | Both sketches compile |
| Quantise / pack / features in NumPy (`dsp.py`) | Code following README section 5 exactly | Pack/unpack round-trip; DCT vs `scipy.fft.dct`; starter `features.h` agrees to 0.007 dB |
| Aliasing and SQNR (`mission2_offline.py`) | Spectra, SQNR vs S, clipping fractions | Predicted alias \|7320−8000\| = 680 Hz; measured peak at 680 Hz |
| Why `fs_total` is too small, and why the 16 MB FATFS schemes don't help | Read `LittleFS.h`: default partition label is `"spiffs"`; wrote `partitions.csv` | Partition table read back from the build with `gen_esp32part.py` |
| Make `features.h` fast | Radix-2 FFT, twiddle table, bit-reversal table, sparse mel ranges | `host_test/compare_host.py`: within 0.0001 dB on 6 settings |
| `cmdSave()` | LittleFS write in 4 KB chunks, read-back CRC | Compiles; **not yet run on the board** |
| Lost packet shifting labels (Mission 4) | Position from `seq × samples_per_packet`; zero-fill the stored gap; restart the window on the hop grid | Compiles; to test with `skip=(10, 11, 200)` |
| `board_link.py` crashed with "Bad file descriptor" when a stream ended without a summary | Reader thread now exits when the port closes, and `stream()` waits for it | Seen in the starter keep-up run; fixed |
| Scripts for Missions 1–5 | `mission*.py`, `board_runs.py`, `common.py` | Missions 2 (offline), 3 (plot), 4 (predict) and 5 (sim) run |

## Questions the README asks us to put to an LLM

**Before Mission 1: how many bytes per second can you send to an ESP32-S3 over USB?**
LLM answer: the native port is USB 1.1 Full Speed, 12 Mbit/s on the wire. CDC moves data in
64-byte bulk packets, so the ceiling is about 1.0–1.2 MB/s, and real Arduino sketches usually
reach about 0.3–1 MB/s, depending on how fast the sketch reads. The "baud rate" means nothing
to native USB CDC. The COM port goes through a USB-to-UART bridge, so it is capped at baud/10
bytes per second (115,200 → 11.5 kB/s; 2,000,000 → 200 kB/s).
*Our measurement:* fill in from `mission1_pipe.py`.

**Before Mission 3: how long does a 512-point FFT take on an ESP32-S3?**
LLM answer: ESP-DSP's optimised radix-2 float FFT takes roughly 0.1–0.2 ms at 240 MHz.
Plain C radix-2 takes perhaps 0.5–1 ms. The starter's direct DFT (123k `cosf` + 123k `sinf`
per frame) should take tens of milliseconds, more than the 20 ms hop.
*Our measurement:* fill in from `mission3_features.py keepup` (starter vs fast).

## Make sure each of us can explain
- Why `write()` returning is not the same as the bytes arriving (use the board's `ms`)
- Why the filter has to come before sampling (after folding, a 680 Hz alias looks like a real 680 Hz sound)
- Why int8 with S=1 hurts silence most (quantisation noise floor vs a quiet signal) and why S=0.5 clips words
- What a twiddle factor is, and why the FFT needs (N/2)·log2 N butterflies
- Why a sequence number and a CRC catch different failures
- Why `first_sample` must come from the sequence number, not from counting the samples that arrived

## Session 2: board runs and write-up (28 Nov 2026)

| What we asked / what it did | How we checked it |
|---|---|
| Flash and run Missions 1–5 on the board (COM via micro-USB, native USB via USB-C) | Every number is in `outputs/`; the two Mission 1 runs agree within 0.3% |
| Push COM until data goes missing | Zero loss up to 4 Mbaud; 5–6 Mbaud killed the link (reset via RTS) |
| Rehearse the live run with the memo's settings (`rehearsal.py`, COM 2 Mbaud) | All counts OK; CRC `45c9c660` sent = PSRAM = flash |
| Draft the mission records, memo, data card and figures (`docs/MISSION_RECORDS.md` → PDF) | **Team to review and rewrite in our own words; fill in roles and reflections** |
