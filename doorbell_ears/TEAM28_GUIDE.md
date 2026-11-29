# Team 28 — Module 2 run guide

Team number **28** (the number used for Assignment 1's `team_28_train.csv`; note that
`TEAMS.csv` only lists teams 1–27, so confirm 28 with the instructor). Our room:
regulator whine **7,320 Hz**, mains hum **100 Hz**, room noise 0.0045 rms.

The README rule: *write a prediction with a number → measure → explain the gap.* Write each
prediction in the mission record **before** you run the command.

## 0. Set up (done on this Mac)

```bash
cd ~/projects/doorbell-ears-team28
source .venv/bin/activate          # Python 3.12 with numpy, pyserial, matplotlib, scipy
```

`arduino-cli` is installed with the esp32 core **4.0.0** (the README asks for 3.x; 4.0.0 compiles
both sketches cleanly. If anything misbehaves at run time, try `arduino-cli core install esp32:esp32@3.3.13`).

### Tools settings (= the FQBN options)

| Tools menu | Starter baseline (README defaults) | Our sketch `doorbell_board/` |
|---|---|---|
| Board | ESP32S3 Dev Module | ESP32S3 Dev Module |
| USB CDC On Boot | Enabled (`CDCOnBoot=cdc`) | Enabled |
| PSRAM | Disabled (default) → `ERR no psram` | **OPI PSRAM** (`PSRAM=opi`): N16R8 = 16 MB flash, 8 MB *octal* PSRAM |
| Flash Size | 4MB (default) | **16MB** (`FlashSize=16M`) |
| Partition Scheme | Default 4MB, 1.5 MB SPIFFS | **Custom** → `doorbell_board/partitions.csv` (12.9 MB LittleFS) |

Why custom partitions: `LittleFS.begin()` mounts the partition **labelled `spiffs`**. The menu's
"16M Flash … FATFS" schemes call their data partition `ffat`, so LittleFS would find nothing.
The custom table keeps the `spiffs` label and makes it 12.9 MB (all 144 clips at 16 kHz int16 = 4.6 MB).

### Flash the board

Plug in **both** USB-C ports, then:

```bash
python board_link.py ports
```

Native USB shows as `/dev/cu.usbmodem…`; the COM/UART bridge usually as `/dev/cu.usbserial-…` or
`/dev/cu.wchusbserial…`. Upload through either port (hold **BOOT** if it says "Failed to connect"):

```bash
# baseline for Mission 3's "before" numbers
arduino-cli upload -b esp32:esp32:esp32s3:CDCOnBoot=cdc -p <PORT> --input-dir build/doorbell_board_starter
# our sketch (fast features, SAVE, loss fix)
arduino-cli upload -b esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M,PartitionScheme=custom -p <PORT> --input-dir build/doorbell_board
```

To rebuild after editing:

```bash
arduino-cli compile -b esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M,PartitionScheme=custom --output-dir build/doorbell_board doorbell_board
```

Then check each port with `python board_link.py --port <PORT> info`.

## What is already done (no board needed)

| File | What it does | Result so far |
|---|---|---|
| `dsp.py` | quantise / dequantise / pack / unpack, SQNR, spectrum, mel filterbank, `features()` | int16 SQNR 82.7 dB, int8 34.4 dB (word clip, S=1) |
| `mission2_offline.py` | aliasing spectra, SQNR vs S, clipping | whine 7,320 Hz → **680 Hz** at 8 kHz unfiltered (−25 dB); filtered: −77 dB. Peak of all clips 0.72 → S=0.75 never clips |
| `host_test/compare_host.py` | compiles `features.h` on the laptop and checks it against NumPy | starter 0.007 dB worst, ours **0.0001 dB**; ours ~200× faster on the laptop |
| `doorbell_board/features.h` | radix-2 FFT + twiddle table + sparse mel sums | 2,304 butterflies vs 123k `cosf` + 123k `sinf` per frame |
| `doorbell_board/doorbell_board.ino` | `cmdSave()` (LittleFS, read-back CRC); a lost packet no longer shifts `first_sample` | compiled, **not yet run on the board** |
| `mission3_features.py plot` | log-mel of one clip per class | hum shows in bands 0–2, whine in bands 38–39 of every class |
| `mission4_dataset.py predict` | expected counts | 7,200 D packets + 1 END, 2,304,000 samples, 7,199 frames, 143 straddle |
| `mission5_shift.py analyse --source sim` | Mission 5 preview, "board" = NumPy on the board's quantised samples | see table below |

Mission 5 preview (simulated board, nearest centroid, 96 train / 48 test clips):

| setting | mean / worst diff vs laptop | accuracy laptop → board |
|---|---|---|
| 16k int16 S=1 | 0.01 / 0.15 dB | 88% → 88% |
| 16k int8 S=1 | 1.9 / 21 dB | 88% → 60% |
| 16k int8 S=0.75 | 1.4 / 19 dB | 88% → 88% |
| 16k int8 S=0.5 (clips) | 0.9 / 28 dB | 88% → 79% |
| 8k int16 no filter | 8.1 / 58 dB (bands 13–14 = 680 Hz alias) | 75% → 19% |

## Measured on the board (28 Nov 2026)

Our board has a **micro-USB** port (WCH CH343 bridge, 0x1a86:0x55d3, the **COM** port, shows as
`/dev/cu.usbmodem5C830013321`) and a **USB-C** port (native, Espressif 0x303a:0x1001
"USB JTAG/serial debug unit", the **USB** port, shows as `/dev/cu.usbmodem1101`). Out of the box it
ran an ESP-IDF demo at 115,200 baud.

**Mission 1, COM (`outputs/mission1/results_com.json`):** payload bytes/s on the board's clock

| baud | theory (baud/10) | measured | 16k i16 in real time? |
|---|---|---|---|
| 115,200 | 11,520 | 11,388 | no (only 8k i8 keeps up) |
| 921,600 | 92,160 | 90,353 | yes, all formats incl. 16k f32 |
| 2,000,000 | 200,000 | 194,175 | yes |

Samples per packet at 2 Mbaud: 8 → 110 kB/s (55%), 64 → 182 kB/s, 320 → 195 kB/s, 1024 → 195 kB/s.

**Mission 1, USB (`results_usb.json`, `outputs/mission3/maxspeed_usb.json`):** at `speed=0` the Mac
writes about 620 kB/s and the board **loses almost everything**: about 34 KB (the 32 KB receive
buffer) arrives, then bad CRCs, and the END frame is lost. Native USB has no flow control in this
design. Fastest zero-loss speed: **4× real time with features off, 2× with features on.** All five
formats work at `speed=1`. A dump of the flash (board → laptop) runs at about **670 kB/s**.

**Mission 2 (`outputs/mission2/`):**
- Starter with default Tools: `psram_size=0`, `fs_total=1.44 MB` (on a 16 MB chip)
- Ours: PSRAM 8 MB (largest block 8.26 MB), `fs_total` 13.5 MB
- SRAM holds 233 kB = **7.3 s** of 16k i16. PSRAM held all **144 s** (4.6 MB); 16k f32 (9.2 MB) would not fit in PSRAM
- SAVE of 4.6 MB took **33.9 s** (about 136 kB/s); CRCs of PSRAM, flash and what we sent all `0x45C9C660`
- After unplugging: the board's CRC of flash is `0x45C9C660` and the dump matches; **PSRAM is empty (n=0)**
- The first dump after power-up over USB came up 3,726 bytes short (timeout); the board-side CRC was fine and every later dump was complete, so this was transfer loss, not storage loss

**Mission 3 (`outputs/mission3/`):**

| | starter (COM) | ours (COM) | ours (USB) |
|---|---|---|---|
| compute per frame | **1,868,264 µs** | **703 µs** | 1,307 µs |
| budget (hop 20 ms) | 9,300% | 3.5% | 6.5% |
| frames back (of 499) | 16 | 499 | 499 |
| lag | grew to 29.6 s | flat ~21 ms | flat ~18 ms |
| worst vs NumPy | 0.0003 dB | 0.00007 dB | 0.00007 dB |

Compute is slower on USB than on COM, probably because native-USB interrupts on the same CPU steal time (to investigate).
Variants: 25/10 ms needs 1.29 ms of a 10 ms budget and sends back 18,100 B/s; 13 MFCC take +60 µs and send 3,650 B/s (30/20 ms).
**Bottleneck = the pipe** (USB receive with no flow control), not the compute.

**Mission 4 (USB, speed 1):** all predictions matched: 7,200 D packets + END, 2,304,000 samples,
7,199 frames, 0 gaps, 0 bad CRCs, 0 lost. Dataset: `outputs/mission4/dataset_16k_i16_S1.npz`
(1,176 clean frames per class, 143 straddling). Skip test `(10, 11, 200)`: `seq_gaps=3`,
`gap_samples=960`, missing frames 9–11 and 199–200 exactly; `first_sample` stays on the hop grid.

**Mission 5 (real board, `outputs/mission5/results_board.json`):** board vs NumPy on the same
quantised samples: worst 0.0001 dB in every setting, so the whole shift comes from quantisation or
aliasing. Accuracy, laptop → board: i16 S=1 88→88%, i8 S=1 88→60%, i8 S=0.75 88→88%,
i8 S=0.5 88→79%, 8k no filter 75→19%.

### Both ports together (second session, 28 Nov)

**Mission 1 rerun with both ports** (`outputs/mission1/results.json`, `speed_vs_baud.png`): COM
results repeat within 0.3% (11,380 / 90,388 / 193,986 B/s). USB at `speed=0` lost data again in the same way.
The plot shows USB's fastest **zero-loss** rate (4× real time = 128 kB/s, features off), not its lossy `speed=0` "rate".

**COM never loses data** (`outputs/mission3/maxspeed_com_*.json`, `outputs/mission4/losshunt_*`):

| COM baud | ceiling (features on) | loss at any speed? |
|---|---|---|
| 921,600 | 2.8× real time | none; the lag grows to 4 s instead |
| 2,000,000 | 6.1× | none |
| 3,000,000 | 8.9× | none |
| 4,000,000 | **11.7×** (about 373 kB/s) | none |
| 5,000,000 / 6,000,000 | link dead | the board switches, but nothing gets through afterwards; needs a reset (RTS → EN) |

Why COM is lossless and USB is not: the CH343 bridge has real **back-pressure**. When its buffer
is full, the laptop's `write()` blocks, so a too-fast stream turns into lag, not loss. On native USB
the board's driver accepts every USB packet into a 32 KB ring buffer and drops data once that is full.
So the fastest zero-loss setting is **COM at 4 Mbaud (11.7×)**, against **USB at 2× with features (4× without)**.
At 5 Mbaud and above, the probable cause (not checked against either chip's datasheet) is that the CH343 or ESP32
cannot hit that baud exactly, so every byte is garbled. Treat 4 Mbaud as the tested maximum.

**Starter on USB:** 3,551,669 µs per frame, against 1,868,264 µs on COM (1.90×); only 8 of 499 frames came back, and the lag hit 28 s.
Our version: 1,307 µs on USB against 703 µs on COM (1.86×). **The same ~1.9× slowdown for both codes
whenever the stream comes in over native USB.** Hypothesis: native-USB interrupt handling shares the
CPU with the feature loop. Not yet tested.

Board state at the end: our sketch, flash recording intact (`CRC 0x45C9C660`, survived two reflashes),
because the starter was rebuilt with our `partitions.csv` for the USB test.

## The full command list

```bash
# Mission 1 — the pipe (both ports)
python mission1_pipe.py --com <COM_PORT> --usb <USB_PORT>

# Mission 2 — storage
python mission2_board.py --port <USB_PORT> limits     # SRAM vs PSRAM: longest recording
python mission2_board.py --port <USB_PORT> record     # all 144 clips -> PSRAM -> SAVE
#   unplug BOTH cables, wait 10 s, plug back in
python mission2_board.py --port <USB_PORT> verify     # dump flash, CRC match? PSRAM gone?

# Mission 3 — features: flash the STARTER first, then ours
python mission3_features.py --port <PORT> keepup --tag starter_usb     # with starter flashed
python mission3_features.py --port <PORT> keepup --tag fast_usb        # with our sketch flashed
#   repeat both keepup runs on the COM port (tags *_com)
python mission3_features.py --port <PORT> maxspeed
python mission3_features.py --port <PORT> variants

# Mission 4 — nothing lost
python mission4_dataset.py --port <USB_PORT> full
python mission4_dataset.py --port <USB_PORT> skip
python mission4_dataset.py --port <COM_PORT> losshunt --set-baud 921600
python mission4_dataset.py --port <COM_PORT> losshunt --set-baud 2000000
python mission4_dataset.py --port <USB_PORT> losshunt

# Mission 5 — laptop vs board, with real board features
python mission5_shift.py --port <USB_PORT> collect --speed 4
python mission5_shift.py analyse --source board
```

Each run writes JSON and plots under `outputs/missionN/`; board feature runs are cached in `outputs/board_runs/`.

## Still to write (team work)
- Mission records 1–5 under the eight headings (Aim, Background, Prediction, Method, Observations, Analysis, What we learnt, LLM log)
- `data_card.md` (after `mission4 full`), the one-page commitment memo, team reflection with roles per mission
- Final PDF and `team_28_module2/` zip folder
