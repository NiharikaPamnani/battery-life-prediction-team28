# The Doorbell's Ears — Team 28 mission records

AI255TBD Edge AI · Module 2 · ESP32-S3-DevKitC-1 N16R8

## Summary

Our laptop played the doorbell's microphone and an ESP32-S3 N16R8 played the doorbell. We streamed
our team's 144 one-second clips (24 each of `on`, `off`, `stop`, `go`, `_unknown`, `_silence`) into
the board and kept the whole recording in PSRAM, then in flash, where it survived a power cut. The
board computed 40-band log-mel features as the sound arrived and sent them back. We counted every
packet and frame, and built a labelled dataset. Finally we measured how far the board's features are
from a laptop's, and whether that changes a classifier's answers.

| Question | Answer, from our own measurements |
|---|---|
| How fast is the pipe? | COM (CH343 UART bridge): 11,388 / 90,388 / 193,986 B/s at 115,200 / 921,600 / 2,000,000 baud, about 98–99% of baud/10. Native USB: lossless only up to 4× real time (128 kB/s) with features off, 2× with features on. |
| What to send? | 16 kHz, anti-alias filter on, int16, S = 1.0 (82.7 dB SQNR on a word). At 8 kHz without the filter, our 7,320 Hz regulator whine aliases to 680 Hz. |
| Where to keep it? | PSRAM during the stream (4.6 MB of an 8.26 MB block), then LittleFS in flash (`/rec.bin`). Needs Tools: OPI PSRAM, 16 MB flash, our `partitions.csv` (12.9 MB file system). CRC `0x45C9C660` before and after unplugging. |
| Is the board fast enough? | Starter: 1,868,264 µs per frame against a 20,000 µs budget. Our FFT version: 703 µs (COM) / 1,307 µs (USB), within 0.0001 dB of NumPy. |
| Was anything lost? | 144 clips on USB and again on COM at 2 Mbaud: 7,200 data packets + END, 2,304,000 samples, 7,199 feature frames, 0 gaps, 0 bad CRCs, 0 lost. A deliberate `skip=(10, 11, 200)` was found exactly. |
| Laptop vs board? | Board arithmetic adds at most 0.0001 dB. Quantisation and aliasing are the whole shift: int16 0.01 dB mean (accuracy 88% → 88%), int8 S = 1 1.9 dB (88% → 60%), 8 kHz without the filter 8.1 dB (75% → 19%). |

![The whole data path, from team_audio.py to the labelled dataset](../outputs/report/overview_data_path.png)

## Set-up, and what broke

The brief says things will break, and that this *is* the assignment. This is everything that broke,
in the order it happened, and how we found the cause.

| # | What happened | Cause | Fix |
|---|---|---|---|
| 1 | `TEAMS.csv` lists teams 1–27; our team number 28 is missing | Roster not updated (Assignment 1 also used team 28) | Used 28 throughout; to confirm with the instructor |
| 2 | `python3` was 3.9; README needs 3.10+; no numpy | macOS system Python | Homebrew Python 3.12 + a project venv (`requirements.txt`) |
| 3 | `arduino-cli core install esp32:esp32` failed: "context deadline exceeded" | GitHub download of the 300 MB compiler timed out | Raised `network.connection_timeout` to 600 s and retried |
| 4 | The core installed as 4.0.0; README says 3.x | 4.0.0 is the newest | Both sketches compile and run on 4.0.0; noted in case behaviour differs |
| 5 | Only one serial port appeared | Our board has a **micro-USB** (CH343 bridge, USB ID `1a86:55d3`, the COM port) and a **USB-C** (native, `303a:1001` "USB JTAG/serial debug unit", the USB port), not two USB-C ports | Identified each port by USB vendor ID; plugged both in |
| 6 | No `PONG` at first | The board shipped with an ESP-IDF demo printing "log -> UART" at 115,200 baud | Flashed the starter sketch |
| 7 | A port-probe script hung with no output | Toggling DTR/RTS plus a blocking read | Rewrote probes with a hard `signal.alarm` timeout |
| 8 | After the starter's keep-up test the board ignored `PING` | The starter was still computing a backlog of about 500 frames at 1.87 s each (about 15 min) in binary mode | Reset by re-flashing; avoid long starter runs |
| 9 | `SerialException: Bad file descriptor` in `board_link.py` | The reader thread was still inside `read()` when the port closed (stream with no summary) | Reader now exits cleanly; `stream()` waits for it |
| 10 | Starter INFO: `psram_size=0`, `fs_total=1,441,792` on a 16 MB chip | Tools defaults: PSRAM disabled; Flash Size 4 MB with a 1.5 MB SPIFFS partition | PSRAM = **OPI**, Flash Size = **16 MB**, Partition Scheme = **Custom** (`partitions.csv`) |
| 11 | The menu's "16M Flash (… FATFS)" schemes would not help | `LittleFS.begin()` mounts the partition **labelled `spiffs`**; those schemes call theirs `ffat` | Own partition table keeping the `spiffs` label, 12.9 MB |
| 12 | Starter build error: `can't open …/partitions.csv` | Scheme "Custom" needs a `partitions.csv` in the sketch folder | Built the starter with default Tools (or with a copy of our csv) |
| 13 | First flash dump after power-up over USB: 4,604,274 of 4,608,000 bytes | Transfer loss on native USB right after boot | The board's own CRC of flash was correct and every later dump was complete: transfer loss, not storage loss |
| 14 | USB at `speed=0`: 17,280 of 500,000 samples arrived, hundreds of bad CRCs | Native USB has no flow control in this design; the 32 KB receive buffer overflows | Not a bug but a finding (Mission 1/4). Use COM, or stay at ≤ 2× on USB |
| 15 | COM at 5 and 6 Mbaud: the link went silent | The board switched baud, then nothing could be decoded (most likely the CH343 cannot make exactly that rate) | Reset via RTS → EN; 4 Mbaud is our tested maximum |
| 16 | Flashing the starter (4 MB partition table) would wipe our saved recording | A different partition table moves the file system | Built the starter with our `partitions.csv` for the USB test; the recording survived two re-flashes |
| 17 | Our own loss fix had an edge case | After a gap, the window restarted at the packet start, which is off the hop grid when samples-per-packet is not a multiple of hop | Restart at the next multiple of hop (`resync`) |

### Tools settings we used

| Tools menu | Value |
|---|---|
| Board | ESP32S3 Dev Module (esp32 core 4.0.0, CPU 240 MHz) |
| USB CDC On Boot | Enabled |
| PSRAM | OPI PSRAM |
| Flash Size | 16MB (128Mb) |
| Partition Scheme | Custom, from `doorbell_board/partitions.csv`: app 3 MB, `spiffs` (LittleFS) 12.9 MB |
| FQBN | `esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M,PartitionScheme=custom` |

## Mission 1: The pipe

### 1. Aim
Find how many bytes per second really reach the board on each of its two ports, what the data type
costs, which formats each port can carry in real time, what the packet size costs, and how many bytes
per second come back as features.

### 2. Background
- **UART framing.** A UART sends each byte as 10 bits: a start bit, 8 data bits and a stop bit. So a
  link at B baud carries at most B/10 bytes per second: 11,520 B/s at 115,200 baud, 92,160 at 921,600,
  200,000 at 2,000,000.
- **The two ports.** The micro-USB port goes through a CH343 USB-to-UART bridge: the laptop talks USB
  to the bridge, and the bridge talks UART to the ESP32-S3 at the baud rate we set. The USB-C port is
  the ESP32-S3's own USB peripheral, a **USB CDC** (Communications Device Class) serial device. USB
  Full Speed signals at 12 Mbit/s and moves data in 64-byte packets; it has no "baud". Setting a baud
  rate on CDC changes nothing on the wire.
- **Audio data rate** = sampling rate × bytes per sample: 16 kHz float32 = 64,000 B/s, int16 =
  32,000 B/s, int8 = 16,000 B/s; 8 kHz int16 = 16,000 B/s, int8 = 8,000 B/s.
- **Framing overhead.** Every packet carries 13 extra bytes: magic `A5 5A` (2), type (1), sequence
  number (4), length (2), CRC32 (4). Efficiency = payload / (payload + 13).
- **Measuring honestly.** `pyserial`'s `write()` returns when the bytes are in the operating system's
  buffer, not when they have arrived. We therefore time on the **board's clock** (`ms` in its summary:
  first byte to last frame) and divide the bytes the board actually counted by that time.

### 3. Prediction
Written before measuring (from the formulas above, and the LLM's answer in the log):
- 16 kHz f32 / i16 / i8: 64,000 / 32,000 / 16,000 B/s. 8 kHz i16 / i8: 16,000 / 8,000 B/s.
- 115,200 baud carries at most 11,520 B/s, so only 8 kHz int8 (8,325 B/s with headers) fits in real time.
- 921,600 → about 92 kB/s and 2,000,000 → about 200 kB/s, both enough for all five formats.
- USB: the LLM predicted 0.3–1 MB/s, independent of "baud".
- Packet size at 2 Mbaud: 8 samples → 55% efficiency (110 kB/s); 320 → 98% (196 kB/s).
- Features back: one `F` frame = 9 + 8 + 4 × 40 + 4 = 181 bytes, 50 frames/s → **9,050 B/s**.

### 4. Method
`mission1_pipe.py --com <COM> --usb <USB>`: with `feat=False, store="none"` the board only receives.
On COM, at each of 115,200 / 921,600 / 2,000,000 baud (switched with `BAUD`), we stream at `speed=0`
twice (the first run of anything can be slower). Then we stream 4 s of each of the five formats at
`speed=1` and check that every sample arrived in under 4.4 s. On USB we do the same without a baud.
Then 500 kB at samples-per-packet 8, 64, 320 and 1,024. Every run checks `samples` against what was
sent, `seq_gaps`, `bad_crc` and `uart_errors`. The whole set was run twice on different days; the two
runs agree within 0.3%.

### 5. Observations

| Port, baud | Theory B/s | Measured payload B/s (board clock) | Laptop's own figure | Loss |
|---|---|---|---|---|
| COM 115,200 | 11,520 | 11,384 / 11,380 | 11,836 | none |
| COM 921,600 | 92,160 | 90,388 / 90,388 | 90,623 | none |
| COM 2,000,000 | 200,000 | 193,836 / 193,986 | 194,084 | none |
| USB, `speed=0` | 0.3–1 MB/s | **lost 97% of the data**: 17,280 of 500,000 samples, about 385 bad CRCs | laptop wrote 625,000 | heavy |
| USB, fastest zero-loss | | 4× real time = 128,000 (features off); 2× = 64,000 (features on) | | none |

![Speed against baud on both ports (log axes). Dotted lines are the five audio formats' data rates.](../outputs/mission1/speed_vs_baud.png)

![Real-time table: can the port carry each format at speed=1? (seconds to receive 4 s of audio)](../outputs/report/m1_realtime.png)

![Packet size against throughput. COM matches the 13-byte-header theory; USB at speed=0 loses data at every size.](../outputs/report/m1_spp.png)

| Samples per packet | Wire efficiency | COM @ 2 Mbaud measured | Theory (200,000 × efficiency) |
|---|---|---|---|
| 8 | 55.2% | 109,938 B/s | 110,390 |
| 64 | 90.8% | 181,686 B/s | 181,600 |
| 320 | 98.0% | 194,175 B/s | 196,000 |
| 1,024 | 99.4% | 194,704 B/s | 198,700 |

### 6. Analysis
- **COM is exactly a UART.** At every baud we got about 98–99% of baud/10. The rest is the 2% framing
  overhead (13 bytes per 653) and small gaps between bytes. The laptop's own figure is about 4% too
  high at 115,200: `write()` returned before the bytes had left, as the clue warned.
- **USB is not limited by baud at all.** The laptop pushed about 625 kB/s, 3× more than COM at
  2 Mbaud, in line with the LLM's 0.3–1 MB/s. But the board could not take it in: its 32 KB receive
  ring buffer overflowed, and because nothing tells the laptop to wait, bytes were dropped mid-frame.
  That is why the losses show up as **bad CRCs** (a frame with a hole in it) rather than sequence gaps.
  So on USB the useful number is the fastest *zero-loss* rate, 128 kB/s, not the raw rate.
- **Real-time table:** 115,200 baud carries only 8 kHz int8. 921,600 and above carry everything,
  including 16 kHz float32 (64,650 B/s with headers). USB carries everything at `speed=1`.
- **Packet size:** small packets waste the wire (8 samples spend 13 bytes of header on every 16 bytes
  of audio). Above about 320 samples there is little to gain, and a bigger packet means more audio
  lost when one packet is lost. 320 samples = 20 ms = one hop is a good size.
- **Features back** are 9,050 B/s (40 mel, 20 ms hop), only 28% of the int16 audio going in. The
  return direction has its own wire on a UART, so it does not slow the upload.
- **"The first run is slower":** we saw no difference (runs agree within 0.1%); on our setup the cold
  start cost was smaller than our resolution.

### 7. What we learnt
A link's headline speed is not what arrives. On a UART the baud rate is the ceiling and the CH343
makes the laptop wait (back-pressure), so too much data turns into delay, never loss. Native USB is
faster, but with no flow control to the sketch it turns too much data into **silent loss**. Always time
on the receiver's clock and count what arrived.

### 8. LLM log
Before the mission we asked how many bytes per second reach an ESP32-S3 over USB. It answered
0.3–1 MB/s, limited by how fast the sketch reads, and said baud is meaningless on CDC. Our
measurement: the laptop really does push about 625 kB/s, but the sketch can only *keep* 128 kB/s.
The LLM was right about the wire and did not warn us about loss. It also explained the 10-bits-per-byte
rule, and why `write()` returns early.

## Mission 2: What to send, and where to keep it

### 1. Aim
Choose the sampling rate, number format and scale; see what goes wrong when they are chosen badly
(aliasing, quantisation noise, clipping); and keep the whole recording on the board so that it
survives being unplugged.

### 2. Background
- **Sampling and aliasing.** Sampling at fs can only represent frequencies up to fs/2 (the Nyquist
  frequency). A tone at f > fs/2 does not disappear: it shows up at its distance from the nearest
  whole multiple of fs, |f − n·fs|. Our room has a switching-regulator whine at **7,320.2 Hz** (and
  100 Hz mains hum). At 8 kHz the whine must appear at |7,320.2 − 8,000| = **679.8 Hz**, in the
  middle of the speech band.
- **Anti-alias filter.** A low-pass filter *before* sampling removes everything above fs/2. Ours
  (`team_audio.py`) is a 255-tap windowed-sinc with its edge at 0.45·fs, then keeps every q-th sample.
  Afterwards, an alias at 680 Hz is a real 680 Hz signal in the samples, so no later filter can tell
  it from speech.
- **Quantisation** maps a float in [−S, S] to an integer:
  q = clip(round(x/S · (2^(b−1)−1)), −2^(b−1), 2^(b−1)−1), and back x' = q·S/(2^(b−1)−1).
  The step is Δ = S/32,767 (int16) or S/127 (int8). Rounding adds an error uniform in ±Δ/2, of power
  Δ²/12.
- **SQNR** = 10·log10(signal power / error power). For a full-scale sine, about 6.02·b + 1.76 dB:
  98 dB for 16 bits, 50 dB for 8. Real speech is far below full scale, so it gets less.
- **The scale S** trades noise against clipping. A smaller S gives smaller steps (more SQNR for quiet
  sounds), but anything louder than S is clipped, a much worse error.
- **Where to keep the recording.** SRAM is on-chip and fast but small (about 320 KB in total). PSRAM
  is an external RAM chip; both lose their contents without power. Flash keeps them, but is slow to write.
- **N16R8** = 16 MB of flash (N16) and 8 MB of PSRAM (R8). The R8 PSRAM is **octal SPI (OPI)**, 8 data
  lines, so Tools → PSRAM must be "OPI PSRAM"; "QSPI" or "Disabled" leaves it unused.
- **LittleFS** is a small, power-safe file system for flash. It lives in a flash partition; the
  partition table (and Tools → Flash Size) decide how big it is. The Arduino default assumes a 4 MB chip.

### 3. Prediction
Written before measuring:
- 8 kHz unfiltered: an extra peak at 679.8 Hz, at about the whine's level. Filtered: gone.
- SQNR from Δ²/12 and each clip's power: word clip (rms 0.1199) int16 82.7 dB, int8 34.4 dB; silence
  clip (rms 0.0124) int16 63.0 dB, int8 14.7 dB.
- Our loudest clip peaks at 0.72, so S = 0.75 should add 20·log10(1/0.75) = 2.5 dB with no clipping;
  S = 0.5 should clip.
- Whole recording at 16 kHz: f32 9.22 MB, i16 4.61 MB, i8 2.30 MB. From INFO, SRAM's largest block of
  245,748 B ÷ 32,000 B/s ≈ 7.7 s of int16.

### 4. Method
`mission2_offline.py` (no board): spectra (`np.fft.rfft`, Hann window, in dB) of silence clip 120 at
48 kHz, at 8 kHz without the filter and at 8 kHz with it. SQNR for int16 and int8 at
S = 1, 0.75, 0.5, 0.25, 0.1 and 0.05 on word clip 0 and silence clip 120, plus clipping over all
144 clips.

`mission2_board.py`:
- `limits`: stream with `store="sram"` and then `"psram"`, asking for 95% of the largest free block, and read `stored` and `store_full`.
- `record`: all 144 clips into PSRAM, then `SAVE`, then the CRCs.
- Then **unplug, wait, replug**.
- `verify`: `dump("flash")`, the CRC compared with what we sent, and the PSRAM CRC.

**Code we wrote in the sketch, `cmdSave()`:** check that the file system is mounted and a recording is
stored. Delete the old `/rec.bin` first, so its blocks count as free space. Refuse if the recording does
not fit, leaving room for LittleFS's own metadata. Write in 4 KB chunks, checking every `write()`.
Close the file, then **read the file back and CRC it**, and reply `OK SAVE n= us= crc=` only if that
CRC equals the CRC of the RAM copy.

### 5. Observations
![Silence clip 120 at 48 kHz (whine at 7,320 Hz), at 8 kHz without the filter (extra peak at 680 Hz) and with the filter](../outputs/mission2/aliasing_spectra.png)

| Spectrum of silence clip | Biggest peak above 300 Hz |
|---|---|
| 48 kHz | 7,320 Hz at −25.4 dB (the whine itself) |
| 8 kHz, no filter | **680 Hz at −25.4 dB** (the whine, aliased) |
| 8 kHz, filter on | 1,886 Hz at −76.6 dB (just noise; the whine is gone) |

| SQNR (dB) | S = 1 | S = 0.75 | S = 0.5 | S = 0.25 | S = 0.1 |
|---|---|---|---|---|---|
| word, int16 | 82.7 | 85.3 | 88.7 | 11.9 (clips) | 4.1 |
| word, int8 | 34.4 | 36.9 | 40.4 | 12.0 (clips) | 4.1 |
| silence, int16 | 63.0 | 65.5 | 69.0 | 75.0 | 83.0 |
| silence, int8 | 14.7 | 17.2 | 20.7 | 26.8 | 34.8 |
| all 144 clips, int16 | 77.1 | 79.6 | 28.5 | 11.6 | 4.6 |
| all 144 clips, int8 | 28.9 | 31.4 | 27.7 | 11.6 | 4.6 |
| samples clipped (all clips) | 0% | 0% | 0.11% | 1.7% | 6.9% |

![SQNR against scale S. Making S smaller helps until loud clips start to clip.](../outputs/mission2/sqnr_vs_scale.png)

| Storage | Measured |
|---|---|
| Starter, default Tools (`info_starter_default_tools.json`) | `psram_size=0` → `ERR no psram`; `flash_chip=16,777,216` but `fs_total=1,441,792` |
| Our Tools (`info_team28_tools.json`) | PSRAM 8,388,608 (largest block 8,257,524); `fs_total=13,500,416` |
| SRAM, asked 233,460 B | stored 233,460 B = **7.3 s** of 16 kHz int16; `store_full`=101 packets that did not fit |
| PSRAM, all 144 clips | stored 4,608,000 B, `store_full`=0, no loss (7,201 frames, 0 gaps, 0 bad CRCs) |
| SAVE | `n=4,608,000`, **33.9 s** (about 136 kB/s), CRC `45c9c660` |
| CRCs before the power cut | sent `45c9c660` = PSRAM `45c9c660` = flash `45c9c660` |
| After unplug and replug | flash dump 4,608,000 B, CRC `45c9c660` **MATCH** (dump at about 674 kB/s over USB); **PSRAM n=0: gone** |
| After two re-flashes | flash CRC still `45c9c660` |

![Where the recording can live, against what each format needs](../outputs/report/m2_storage.png)

### 6. Analysis
- **Aliasing** came out exactly as predicted: the whine reappears at 680 Hz at the same −25.4 dB,
  because sampling does not weaken a tone, it only moves it. With the filter in front, the band is clean
  to −77 dB. The filter must come *before* sampling: afterwards the 680 Hz alias is part of the data.
- **SQNR** matched the Δ²/12 model to 0.1 dB in all four cases. Speech gets 82.7 dB with int16, not
  98, because our word's rms is −18 dBFS. Silence gets only 14.7 dB in int8: the room noise is about
  one int8 step, so the "signal" is mostly quantisation noise. That is why int8 hurts quiet bands most
  (Mission 5).
- **Scale:** S = 0.75 gains 2.5 dB with no clipping, because our peak is 0.72. At S = 0.5 the word clip
  improves, but over all clips SQNR collapses to 28 dB, because 0.11% of samples clip and clipping errors
  are huge. A smaller S helps only the quiet clips.
- **Storage:** SRAM holds just 7.3 s, nowhere near 144 s. PSRAM "refused" with the starter because
  Tools → PSRAM was Disabled; an N16R8 needs **OPI**. Flash showed only 1.44 MB because the default
  partition table assumes a 4 MB chip. With Flash Size 16 MB and our partition table, LittleFS has
  13.5 MB.
- **Power cut:** the flash copy survived (the CRC matched three ways, plus the board's own CRC after
  replug), and the PSRAM copy did not (n=0). PSRAM is RAM.

**Our choice: 16 kHz, filter on, int16, S = 1.0.**
- 16 kHz keeps speech up to 7.2 kHz (fricatives in "stop", "off"), and with the filter the whine is
  removed instead of folded.
- int16 gives 77 dB over all clips with no clipping and no need to know the loudness in advance.
- It costs 32 kB/s, which every port above 115,200 baud carries with room to spare.
- 4.6 MB fits in PSRAM and in flash.

### 7. What we learnt
Sampling and quantisation choices are made *before* the board sees anything, and their damage cannot
be undone later: an alias looks like real sound, and a clipped sample has lost its true value. Memory
type is about lifetime as well as size. RAM is for while the device is powered; flash is for after.
The Tools menu is part of the design, not a formality.

### 8. LLM log
We asked an LLM what N16R8 and "OPI" mean (16 MB flash, 8 MB octal PSRAM), and why `fs_total` was
small. The LLM read `LittleFS.h` in the installed core and found that `begin()` mounts the partition
labelled `spiffs`, which explains why the "16M … FATFS" schemes (`ffat`) do not work. It then drafted
`partitions.csv` and `cmdSave()`. We checked the partition table by decoding the built `.bin`, and
`SAVE` by CRC before and after the power cut.

## Mission 3: Features on the board

### 1. Aim
Compute log-mel features on the board as the audio arrives; make them match our NumPy version within
0.05 dB; make the board fast enough to keep up; find whether the pipe or the compute is the
bottleneck; and try other feature settings.

### 2. Background
The recipe (identical on laptop and board):
1. **Frame:** frame k covers samples k·hop … k·hop + win − 1 (win = 480 = 30 ms, hop = 320 = 20 ms at 16 kHz). Whole frames only: K = 1 + ⌊(N − win)/hop⌋.
2. **Window:** multiply by a Hann window (`np.hanning(win)`, symmetric), so the frame's edges do not create false high frequencies (spectral leakage).
3. **Spectrum:** zero-pad to nfft = 512, FFT, power P[k] = |X[k]|²/nfft for k = 0 … 256 (bin spacing 31.25 Hz).
4. **Mel bands:** 40 triangles with edges evenly spaced on the mel scale, mel = 2595·log10(1 + f/700), from 20 Hz to fs/2. The mel scale is roughly linear below 1 kHz and logarithmic above, like hearing, so low frequencies get narrow bands.
5. **Log:** 10·log10(max(band, 10⁻¹⁰)), in dB, because loudness is perceived on a log scale and log compresses the range.
6. **MFCC (optional):** an orthonormal DCT-II of the 40 log-mel values, keeping the first 13. The DCT decorrelates neighbouring bands and packs the spectral shape into a few numbers.

- **DFT vs FFT.** The starter evaluates the DFT formula directly: for each of the 257 outputs it loops
  over 480 samples and calls `cosf` and `sinf`. That is 123,360 calls of each per frame. A **radix-2 FFT**
  splits an N-point DFT into two N/2-point DFTs, recursively, so it needs (N/2)·log2 N = 256 × 9 =
  **2,304 butterflies**.
- **Twiddle factors** are the constants e^(−j2πk/N) that each butterfly multiplies by. There are only
  N/2 different ones, so they can be computed once into a table instead of calling `sinf`/`cosf` at run
  time. The FFT also needs its inputs in **bit-reversed** order; that order is a fixed table too.
- **The budget:** a new frame is due every hop (20 ms). If compute takes longer than a hop, frames queue
  up, the lag grows without limit and the receive buffer eventually overflows.

### 3. Prediction
Written before measuring:
- The LLM said a 512-point FFT takes 0.1–0.2 ms with ESP-DSP and 0.5–1 ms in plain C, and that the
  starter's direct DFT would take "tens of milliseconds", already over the 20 ms budget.
- We expected our FFT version to be ~50× faster, and to match NumPy to better than 0.01 dB in float32.
- Bytes back: 40 mel at a 20 ms hop is 9,050 B/s. A 10 ms hop doubles it to 18,100. 13 MFCCs at 20 ms
  is 3,650.

### 4. Method
- `dsp.features()`: the recipe in NumPy, float64. Mirroring the board exactly mattered in three places:
  the triangle edges (lo < f ≤ centre on the way up), the symmetric Hann window, and dequantising in
  float32 like the board.
- **On the laptop first:** `host_test/feat_host.cpp` compiles a `features.h` with clang and feeds it
  frames exactly as the sketch does (same sliding buffer). `host_test/compare_host.py` then compares
  starter and ours with NumPy on the **same quantised** samples, for 6 settings (i16/i8, two scales,
  30/20 and 25/10 ms, MFCC, 8 kHz).
- **Our `features.h`:**
  - an in-place iterative radix-2 decimation-in-time FFT;
  - twiddle and bit-reversal tables built once in `begin()`, in double precision;
  - each mel triangle's first and last non-zero bin stored, so the mel sum touches 493 weights
    instead of 10,280.
- **On the board:** `mission3_features.py keepup` streams 10 s at `speed=1` with features on, and
  reads `compute_us`, `lag_s` and the frame count. We did this for the starter and for ours, on COM
  and on USB. `maxspeed` sweeps speed 1 → 64 and 0 with features off and on. `variants` tries
  25/10 ms and 13 MFCCs.

### 5. Observations
![Log-mel features (NumPy) of one clip of each class. The constant stripes are the room: 100 Hz hum in bands 0–2, the 7.3 kHz whine in bands 38–39.](../outputs/mission3/logmel_per_class.png)

| Keep-up, 10 s at speed=1 | Starter, COM | Starter, USB | Ours, COM | Ours, USB |
|---|---|---|---|---|
| compute per frame (mean) | **1,868,264 µs** | **3,551,669 µs** | **703 µs** | **1,307 µs** |
| compute, max | 1,882,759 µs | 3,573,238 µs | 756 µs | 1,446 µs |
| share of the 20 ms budget | 9,341% | 17,758% | 3.5% | 6.5% |
| frames back (of 499) | 16 | 8 | 499 | 499 |
| lag, median / max | 15.8 s / 29.6 s | 15.9 s / 28.3 s | 0.021 s / 0.028 s | 0.018 s / 0.027 s |
| worst \|board − NumPy\| | 0.0003 dB | 0.0003 dB | **0.00007 dB** | 0.00007 dB |

![Lag and compute time: the starter falls further behind with every frame; ours stays flat at about 20 ms](../outputs/report/m3_lag_compare.png)

| Laptop check (`compare_host.py`), worst \|diff\| vs NumPy | Starter | Ours |
|---|---|---|
| 16 kHz i16, 30/20 ms, 40 mel | 0.0042 dB | 0.00006 dB |
| 16 kHz i8, S = 1 / S = 0.75 | 0.0031 / 0.0041 dB | 0.00003 / 0.00004 dB |
| 16 kHz i16, 25/10 ms, 40 mel / 13 MFCC | 0.0047 / 0.0019 dB | 0.00008 / 0.00009 dB |
| 8 kHz i16, 15/20 ms (win 240, hop 160, nfft 256) | 0.0069 dB | 0.00006 dB |

| Fastest speed (USB) | Features off | Features on |
|---|---|---|
| zero loss | **4×** real time | **2×** real time |
| first loss | 8× | 4× |

| Fastest speed (COM) | Features off | Features on |
|---|---|---|
| 921,600 baud | no loss at any speed; tops out at 2.8× | no loss; tops out at 2.8× (lag grows to 4 s instead) |
| 2,000,000 baud | no loss; tops out at 6.1× | no loss; tops out at 6.1× |

| Variant (board, USB) | Compute | Budget (= hop) | Bytes back/s | Worst vs NumPy |
|---|---|---|---|---|
| 30/20 ms, 40 mel | 1,302 µs | 20,000 µs | 9,050 | 0.00007 dB |
| 25/10 ms, 40 mel | 1,286 µs | 10,000 µs | 18,100 | 0.00005 dB |
| 30/20 ms, 13 MFCC | 1,360 µs | 20,000 µs | 3,650 | 0.00009 dB |
| 25/10 ms, 13 MFCC | 1,338 µs | 10,000 µs | 7,300 | 0.00010 dB |

![Feature variants: compute against budget, and bytes sent back](../outputs/report/m3_variants.png)

### 6. Analysis
- **The starter cannot keep up, by a factor of about 93.** Each frame needs 246,720 trig calls at about
  7.6 µs each on this chip: 1.87 s, against 20 ms. The lag grows by 1.85 s per frame; only 16 frames
  came back before the stream gave up. The LLM's "tens of milliseconds" was 50–100× too optimistic,
  exactly why the board is the judge.
- **Ours is 2,660× faster** (703 µs on COM) and uses 3.5% of the budget. The FFT replaced 246,720 trig
  calls with 2,304 table-driven butterflies, and the sparse mel sum cut 10,280 multiply-adds to 493.
- **Ours is also *more* accurate** (0.00007 dB against 0.0003 dB). The starter builds angles like
  2π·256·479/512 ≈ 1,505 rad in float32, which loses about 10⁻⁴ rad of phase; our twiddles are
  computed in double. Both are well inside 0.05 dB, so the board's arithmetic is not a source of
  laptop-vs-board difference.
- **USB makes both codes about 1.9× slower** (starter 3.55 s vs 1.87 s; ours 1,307 vs 703 µs). Since
  the ratio is the same for very different code, the cause is outside `features.h`. Our hypothesis is
  that the native-USB driver's interrupts share the CPU with the feature loop. Not yet tested.
- **Bottleneck = the pipe, not the compute.** Even on USB, compute is 6.5% of the budget at 1×, so it
  would allow about 15× real time. On USB, though, data is lost from 4× with features on (8× without):
  the receive buffer overflows while the board is busy, and turning features on halves the safe speed.
  On COM, the wire caps the speed (2.8× at 921,600, 6.1× at 2 Mbaud) and back-pressure stops any loss.
- **Variants:** a 10 ms hop doubles the frames and the bytes back, but compute per frame stays the same
  (budget 10 ms, still 13% used). 13 MFCCs cost +60 µs (the DCT) and send 60% fewer bytes; useful if
  the return link were tight, but our classifier uses the 40 log-mel values.

### 7. What we learnt
Algorithm choice beats everything else: the same maths went from 1.87 s to 0.7 ms. Always check the
fast version against a trusted reference before trusting its speed (our host harness did this before
the board was even plugged in). "Keeping up" is about the whole system: the CPU had 95% to spare, yet
the link still lost data.

### 8. LLM log
We asked how long a 512-point FFT takes on an ESP32-S3: 0.1–0.2 ms with ESP-DSP, 0.5–1 ms in plain C,
and "tens of ms" for the starter's DFT. Measured: our whole pipeline, FFT plus mel plus log, takes
0.70 ms, and the starter 1,868 ms. The LLM also explained twiddle tables and bit reversal, wrote the
FFT version and the host test harness, and suggested the sparse mel ranges. We checked every output
with `compare_host.py` and then on the board. We did not use ESP-DSP; the plain-C FFT was fast enough.

## Mission 4: Nothing lost

### 1. Aim
Account for every packet, sample and feature frame; prove that the accounting catches deliberate loss;
make sure a lost packet cannot shift the labels of everything after it; find the fastest zero-loss
setting on each port; and build a labelled dataset with a data card.

### 2. Background
- **Sequence numbers** (u32, one per packet) catch packets that **never arrived**: if packet 12
  follows packet 9, then 10 and 11 are missing. They cannot tell whether a packet's contents are right.
- **CRC32** (the same polynomial as `zlib.crc32`) over type, seq, len and payload catches packets that
  **arrived damaged**. It cannot tell you that a packet never came. The two catch different failures,
  so we need both.
- **Why loss happens:** the board's receive buffer is a fixed-size queue (32 KB). If bytes arrive faster
  than the sketch reads them, the queue fills. On a UART bridge the sender is made to wait
  (back-pressure); with no back-pressure, new bytes are thrown away.
- **Why labels can shift:** the starter computed each frame's `first_sample` by counting samples that
  *arrived*. After a lost packet of 320 samples, every later frame would say it started 320 samples
  earlier than it really did, so its label would come from the wrong place near every clip boundary.

### 3. Prediction
Written before the run (`mission4_dataset.py predict`):
- 144 clips × 16,000 = **2,304,000 samples**, sent as 2,304,000/320 = **7,200 `D` packets + 1 `E`**.
- **7,199 feature frames** = 1 + (2,304,000 − 480)/320.
- 49 whole frames per clip (1 + (16,000 − 480)/320), so 144 × 49 = 7,056 frames sit inside one clip.
  Because 16,000 is a multiple of 320, exactly **one frame straddles each of the 143 boundaries**.
- With `skip=(10, 11, 200)`: 3 sequence gaps, 960 samples missing. Frames needing samples from packets
  10–11 (frames 9, 10, 11) and 200 (frames 199, 200) should be missing: 5 frames.

### 4. Method
- **Code we wrote (sketch):**
  - `alignToSeq()` learns samples-per-packet from the first packet and places each packet at sample
    `seq × spp`.
  - If that is ahead of where we are, packets were lost. It moves the position forward, fills the hole
    in the stored recording with zeros (so the recording stays time-aligned), and drops the half-filled
    feature window, so no frame mixes audio from both sides of the hole.
  - The next window restarts on the same k·hop grid (`resync`).
  - `first_sample` now comes from this position, and the summary reports `pos`, `gap_samples` and
    `windows_dropped`. Packets lost at the very start (seq 0) are now counted too.
- **Accounting (laptop):** `account()` compares `packets_sent`, `frames_ok`, `seq_gaps`, `bad_crc`,
  `samples`, features sent, features received and `bad_crc_back` with the prediction. It also lists the
  missing frame positions (from `first_sample/hop`) and the packets those frames needed.
- **Runs:**
  - all 144 clips at `speed=1` on USB with `store="psram"`;
  - the same on COM at 2 Mbaud (the rehearsal);
  - `skip=(10, 11, 200)` on 12 s of audio;
  - a loss hunt (speed 1 → 32 → 0) on USB, and on COM at 2, 3, 4, 5 and 6 Mbaud.
- **Labelling:** clip i occupies samples i·16,000 … (i+1)·16,000 − 1 of the stream (clips in
  `clip_list()` order). A frame straddles when its first and last samples fall in different clips.
  Straddling frames are **kept but flagged** (`straddle=True`), with the label of the clip holding
  their middle sample. Training code should drop them, because they mix two clips' audio.

### 5. Observations

| Count, all 144 clips | Predicted | USB, speed 1 | COM 2 Mbaud, speed 1 (rehearsal) |
|---|---|---|---|
| `D` packets sent (laptop) | 7,200 | 7,200 | 7,200 |
| `frames_ok` (board, incl. END) | 7,201 | 7,201 | 7,201 |
| `seq_gaps` / `bad_crc` / `dup` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `uart_errors` | 0 | 0 | 0 |
| `samples` | 2,304,000 | 2,304,000 | 2,304,000 |
| feature frames sent / received | 7,199 / 7,199 | 7,199 / 7,199 | 7,199 / 7,199 |
| `lost_features`, `bad_crc_back` | 0, 0 | 0, 0 | 0, 0 |
| frames per class (clean / total) | 1,176 / 1,200 | 1,176 / 1,200 (silence 1,199) | same |
| straddling frames | 143 | 143 | 143 |

| Skip test `(10, 11, 200)` | Expected | Measured |
|---|---|---|
| `seq_gaps` | 3 | **3** |
| `gap_samples` (board) | 960 | **960** |
| `samples` received | 191,040 | 191,040 |
| feature frames | 599 − 5 = 594 | 594 (`lost_features=5`) |
| missing frame positions | 9, 10, 11, 199, 200 | **9, 10, 11, 199, 200** |
| packets those frames needed | ⊇ {10, 11, 200} | {9, 10, 11, 12, 199, 200, 201} |
| frames off the k·hop grid | 0 | **0** |
| `first_sample` after packet 200 | 64,320, 64,640, … | 64,320, 64,640, 64,960 |

![Left: each frame's position error after the lost packets; ours stays at 0, the starter's counting would be 640 and then 960 samples early. Right: skipped packets and the frames that went missing.](../outputs/report/m4_skip_test.png)

| Loss hunt | Fastest zero-loss setting |
|---|---|
| USB, features on | **2×** real time (4× loses 54% of samples: 310 gaps, 162 bad CRCs) |
| COM 2,000,000 | no loss at any requested speed; tops out at 6.1× (the wire's limit) |
| COM 3,000,000 / 4,000,000 | no loss; 8.9× / **11.7×** (about 373 kB/s) |
| COM 5,000,000 / 6,000,000 | the link dies after `BAUD` (nothing decodes); needed a reset |

### 6. Analysis
- **Every count matched the prediction exactly, on both ports.** Nothing was lost, and we know it
  because seven independent counts agree: packets, sequence, CRC, samples, features sent, features
  received and the CRC of the stored recording.
- **The accounting finds exactly the three skipped packets.** The sequence check counts them (3, and
  960 samples), and the missing feature frames point back to exactly those packets. Frames 9 and 199
  are missing because their 480-sample window reaches into the next packet.
- **`first_sample` after the gap:** with the starter's counting, every frame after packet 11 would be
  640 samples early, and after packet 200, 960 early. Near each clip boundary that is up to 3 frames
  labelled with the wrong clip. With our fix, positions stay exact (0 frames off the grid), so
  **labels cannot shift**.
- **The fastest zero-loss setting** is COM at 4 Mbaud (11.7× real time). On COM, loss never happened
  up to 4 Mbaud: the CH343 makes `write()` wait, so too much data becomes lag, not loss. At 5 Mbaud the
  link broke completely rather than dropping a few packets. Native USB is the opposite: fast, but it
  silently drops data above 2× (with features). Our accounting would catch that, but the data would be gone.
- **Straddling frames:** 143 out of 7,199 (2%). Dropping them costs little and removes frames whose
  audio belongs to two clips. Within one class most boundaries are between two clips of the same word,
  but the label is per clip, so we flag rather than guess.

### 7. What we learnt
"Nothing lost" is a claim you have to prove with independent counts, and the proof only means something
if you have also shown that the counts *can* catch a loss (the skip test). Never compute a position by
counting what arrived; compute it from what was sent (the sequence number).

### 8. LLM log
We asked the LLM to explain what sequence numbers and CRCs each catch, and how to stop a lost packet
shifting labels. It wrote `alignToSeq()` and later found its own edge case: windows restarting off the
hop grid when samples-per-packet is not a multiple of hop. It also wrote the accounting and labelling
code. We checked these with the skip test and two full 144-clip runs. Its explanation of why COM never
loses data (back-pressure in the CH343) is consistent with everything we measured, but we have not
proved it directly.

## Mission 5: Laptop vs board

### 1. Aim
Measure how different the board's features are from the laptop's, separate the causes, and find
whether the difference matters to a simple classifier. Then choose the setting we would ship.

### 2. Background
- **Domain shift:** a model trained on data from one source (laptop features from clean float32 audio)
  is used on data from another (board features from quantised, maybe aliased audio). If the
  distributions differ, accuracy can drop even though the model is unchanged.
- **Separating causes:** board − laptop(original) contains everything. Board − NumPy(the *same
  quantised* samples) contains only the board's arithmetic. The gap between the two is what the
  number format (and aliasing) costs.
- **Quantisation noise sets a floor** under quiet bands: when a band's true power is below the noise
  power Δ²/12 spread over the band, the board reads the noise floor instead, *louder* than the truth.
  **Clipping** changes the loudest parts and spreads energy into other bands.
- **Nearest-centroid classifier:** describe each clip by the mean and standard deviation of each of the
  40 bands over its frames (80 numbers). Standardise each dimension with the training set's mean and
  spread. Average the training vectors of each class (6 centroids), and label a test clip by the
  closest centroid.

### 3. Prediction
Written before collecting the board features. Our host test had shown the board's arithmetic matches
NumPy to 10⁻⁴ dB, so we predicted the board would equal NumPy on the same quantised samples, and ran
the whole analysis with that "simulated board" first (`--source sim`):
- int16 S = 1: 0.01 dB mean, accuracy unchanged.
- int8 S = 1: 1.9 dB mean, silence worst, accuracy down to about 60%.
- int8 S = 0.75: better; S = 0.5: clipping.
- 8 kHz without the filter: a strong difference in the bands holding 680 Hz.

### 4. Method
`mission5_shift.py collect` streams all 144 clips at `speed=2` on USB (proven zero-loss) for five
settings: 16 kHz i16 S = 1, i8 S = 1, i8 S = 0.75, i8 S = 0.5, and 8 kHz i16 *without* the filter
(compared against 8 kHz laptop features from *filtered* clips). `analyse --source board` then:
- aligns every frame by `first_sample/hop`;
- computes board − laptop(original float32, filter on) and board − NumPy(same quantised samples);
- reports the mean and worst |diff| per band and per class, with straddling frames excluded;
- draws a class × band heat map and an example frame × band map of a silence clip.

**Classifier:** a deterministic, class-balanced split (in each class, every third clip is test): 96
training clips and 48 test clips. Train on laptop features; test on laptop features, then on board
features of the same test clips.

### 5. Observations

| Setting | Frames compared | Mean \|diff\| vs original | Worst | Mean signed | Worst vs same-quantised | Accuracy laptop → board |
|---|---|---|---|---|---|---|
| 16k i16 S = 1 | 7,056 | **0.01 dB** | 0.15 dB | 0.00 | 0.0001 dB | 87.5% → **87.5%** |
| 16k i8 S = 1 | 7,056 | 1.92 dB | 21.4 dB | +1.65 | 0.0001 dB | 87.5% → **60.4%** |
| 16k i8 S = 0.75 | 7,056 | 1.36 dB | 18.6 dB | +1.02 | 0.0000 dB | 87.5% → **87.5%** |
| 16k i8 S = 0.5 | 7,056 | 0.94 dB | 28.1 dB | +0.56 | 0.0001 dB | 87.5% → 79.2% |
| 8k i16, no filter | 7,056 | 8.10 dB | 57.9 dB | +7.93 | 0.0001 dB | 75.0% → **18.8%** |

| Mean \|diff\| by class (dB) | on | off | stop | go | _unknown | _silence |
|---|---|---|---|---|---|---|
| 16k i16 S = 1 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| 16k i8 S = 1 | 1.84 | 1.95 | 1.84 | 1.83 | 1.61 | **2.48** |
| 16k i8 S = 0.75 | 1.30 | 1.39 | 1.29 | 1.29 | 1.15 | 1.76 |
| 16k i8 S = 0.5 | 0.94 | 1.00 | 0.87 | 0.94 | 0.77 | 1.10 |
| 8k no filter | 7.51 | 8.05 | 8.26 | 7.44 | 7.25 | **10.11** |

| Mean \|diff\| by band group (dB) | bands 0–2 (hum) | 3–12 | 13–14 | 15–37 | 38–39 (whine at 16k) |
|---|---|---|---|---|---|
| 16k i8 S = 1 | 0.16 | 2.22 | 2.15 | 2.17 | 0.11 |
| 16k i8 S = 0.75 | 0.12 | 1.67 | 1.61 | 1.48 | 0.08 |
| 8k no filter | 0.52 | 7.36 | **32.9 (680 Hz alias)** | 6.55 | 16.3 |

![Real board features. Left: mean |board − laptop| per class and band. Right: board − laptop on silence clip 120, frame by frame (red = board louder).](../outputs/mission5/heatmaps_board.png)

![Nearest-centroid accuracy: trained on laptop features, tested on laptop vs board features](../outputs/report/m5_accuracy.png)

### 6. Analysis
- **The board's own arithmetic contributes nothing measurable**: at most 0.0001 dB against NumPy on
  the same samples, in every setting. All of the shift comes from **what we chose to send**: format,
  scale and filter.
- **int16 is invisible** (0.01 dB) and the classifier does not notice (87.5% both ways).
- **int8 raises a noise floor:** the signed mean is positive (+1.65 dB), so the board reads *louder*,
  most in quiet bands and in silence (2.48 dB). Bands 0–2 and 38–39 barely move (0.1–0.2 dB), because
  the hum and the whine are far louder than the noise floor there. The classifier, trained on clean
  features, sees every int8 silence clip as "noisier than silence" and accuracy falls to 60%.
- **A smaller S for int8** lowers the floor. S = 0.75 brings accuracy back to 87.5%, because our peak
  (0.72) still fits. S = 0.5 has the smallest mean difference but the largest worst-case (28 dB):
  clipped loud frames spread energy into high bands. That costs 8 points (79%). Mean difference is not
  the whole story; the worst cases matter.
- **8 kHz without the filter is a disaster** (19%, near chance at 16.7%). Bands 13–14 are 33 dB too
  loud in *every* frame: that is the 680 Hz alias of the whine. Every other band is about 7 dB too loud,
  because all the room noise from 4 to 24 kHz has folded into 0–4 kHz.
- **Does it matter?** The heat maps show *where* the shift is, and the classifier shows *whether* it
  matters. int16, or int8 with S = 0.75: no. int8 S = 1, or unfiltered 8 kHz: yes, badly.

**The setting we would ship: 16 kHz, filter on, int16, S = 1.0.** It is the only one with no
accuracy loss that needs no knowledge of how loud the visitor will be. int8 with S = 0.75 is just as
accurate and half the bytes, but only because S was tuned to *this* recording's peak (0.72, 4% headroom):
a louder visitor clips, and a quieter one sinks into the noise floor. Our link and memory have room for
int16 several times over, so there is nothing to gain from int8.

### 7. What we learnt
"The board's features are different" has to be split into causes before you can fix it. Here the board
was perfect; the choices made before the board (format, scale, filter) were everything. A difference in
dB only matters if it moves a decision, so test it with a model.

### 8. LLM log
The LLM wrote the comparison, the heat maps and the nearest-centroid code, and suggested running the
analysis on a simulated board first. The real board's numbers then matched the simulation to the last
digit: the prediction was confirmed. We asked it to explain why int8 makes the board read *louder*
(quantisation noise adds power), and why S = 0.5 has a smaller mean but a worse accuracy (clipping is rare but large).

## Commitment memo to the client

**To:** the doorbell team · **From:** Team 28 · **Re:** how the doorbell hears

**Sampling, filter, format, scale.** 16 kHz with the anti-alias filter (edge 0.45·fs = 7.2 kHz)
*before* sampling, int16, S = 1.0. 82.7 dB SQNR on speech, 77 dB over all clips, no clipping (peak
0.72). **Choosing the scale before hearing anything:** S is fixed at the ADC's full scale (1.0), set by
the hardware, not by the audio. int16 keeps 63 dB SQNR even on a silence clip (room noise alone, rms 0.012),
so no gain adjustment is required. (If bandwidth ever forced int8, the scale would have to come from an
install-time calibration: S ≈ 1.05 × the loudest sample seen; our clips would give S = 0.75.)

**Port, speed and margin.** COM port (CH343 UART bridge) at **2,000,000 baud**, `speed=1`. Capacity
193,986 B/s against 32,650 B/s needed: **5.9× margin**. Measured with features on, it reaches 6.1×
real time with zero loss. The bridge gives back-pressure, so overload becomes delay, never silent loss.
We tested up to 4 Mbaud (11.7×); 5 Mbaud fails, so we stay well below. Native USB is lossless only to
2× with features on, and costs 1.9× more CPU per frame, so we do not use it for streaming.

**Where the recording lives.** In **PSRAM** while streaming: 4,608,000 B of an 8,257,524 B block,
leaving 3.6 MB (≈ 114 s more). Then `SAVE` to **LittleFS in flash** as `/rec.bin`: 4.63 MB used of
13.5 MB, leaving **8.87 MB (≈ 277 s more)**. SAVE takes 34 s. Tools: ESP32S3 Dev Module, USB CDC On
Boot Enabled, **PSRAM OPI**, **Flash Size 16 MB**, **Partition Scheme Custom** (`partitions.csv`,
12.9 MB `spiffs` partition), core 4.0.0.

**Features.** 30 ms window, 20 ms hop, nfft 512, Hann, 40 HTK mel bands (20 Hz–8 kHz), log dB.
**703 µs per frame against a 20,000 µs budget (3.5%)** on the COM port (1,307 µs if streaming over
USB). Within 0.0001 dB of NumPy. **9,050 B/s sent back** (4.7% of the link).

**What was lost and how we know.** Nothing, in two full runs (USB, and COM at 2 Mbaud):
- 7,200 data packets + END, 2,304,000 samples and 7,199 feature frames, all equal to the prediction;
- 0 sequence gaps, 0 bad CRCs either way, 0 UART errors;
- recording CRC `45c9c660` identical on the laptop, in PSRAM and in flash, before and after a power cut.

The accounting is proven able to catch loss: a deliberate `skip=(10, 11, 200)` was found exactly
(3 gaps, 960 samples, frames 9–11 and 199–200), and frame positions do not shift after a gap.

**Laptop vs board.** The board's arithmetic differs from the laptop's by at most 0.0001 dB; with our
settings the whole difference is 0.01 dB mean (0.15 dB worst). A classifier trained on laptop features
gets the same 87.5% on board features. **It does not matter.** (It would with int8 at S = 1: 60%; or
with 8 kHz and no filter: 19%.)

**Most likely to break the design: a power cut during SAVE.** `SAVE` deletes the old `/rec.bin` and
then spends 34 s writing the new one. A power cut in that window loses *both* copies. There is room to
fix it (8.87 MB free > 4.6 MB): write `/rec.tmp`, verify its CRC, then rename it over `/rec.bin`.

## Data card

**Dataset:** `outputs/mission4/dataset_16k_i16_S1.npz` (USB run) and
`outputs/rehearsal/dataset_16k_i16_S1_com2000000.npz` (COM rehearsal, same settings).
7,199 feature frames × 40 float32 log-mel values.

**Source.** `team_audio.py` with team number 28: 144 one-second clips, 24 per class (`on`, `off`,
`stop`, `go`, `_unknown`, `_silence`). Words come from `speech_pool.npz`, recordings from a speech
synthesiser in many voices and accents, speed-shifted ±7% and placed at a random time in the clip. Every
clip has the same "room": white noise (rms 0.0045), 100 Hz mains hum (0.01), and a 7,320 Hz regulator
whine (amplitude 0.056, 3 Hz wobble). `_silence` clips are the room alone.

**Stream settings.** Clips concatenated in `clip_list(28)` order (class by class). 16 kHz with the
anti-alias filter, int16, S = 1.0, 320 samples per packet, `speed=1`. Features computed **on the
board** (our `features.h`): window 480, hop 320, nfft 512, Hann, 40 HTK mel bands 20–8,000 Hz,
10·log10, no MFCC.

**Fields per frame.** `features` (40 × float32, dB), `label` (string), `label_idx` (0–5 in
`classes` order), `clip_id` (0–143), `first_sample` (in the 2,304,000-sample stream), `straddle`
(True if the frame covers two clips). The settings are stored alongside.

**Frames per class.**

| Class | Total frames | Clean (not straddling) |
|---|---|---|
| on | 1,200 | 1,176 |
| off | 1,200 | 1,176 |
| stop | 1,200 | 1,176 |
| go | 1,200 | 1,176 |
| _unknown | 1,200 | 1,176 |
| _silence | 1,199 | 1,176 |
| **total** | **7,199** | **7,056** (+143 straddling) |

**What was lost, and how we know.** Nothing. Prediction = measurement for every count: 7,200 packets +
END, 0 sequence gaps, 0 bad CRCs (both directions), 0 UART errors, 2,304,000 samples, 7,199/7,199
feature frames. The recording's CRC matched across laptop, PSRAM and flash. The same accounting found
a deliberate loss of 3 packets exactly.

**Known problems.**
- Labels are **per clip, not per frame**. A word occupies only part of its second, so many frames
  labelled `go` are actually room noise before or after the word.
- The voices are **synthetic** (robotic), not real people, and some clips are hard to understand even by ear.
- The **room is constant**: the hum (bands 0–2) and the whine (band 39, at the filter's edge) appear in
  every frame of every class. A model could learn the room instead of the words, and would fail in a
  different room.
- The stream is **class-ordered**, so frames are not shuffled, and neighbouring frames overlap by 10 ms.
  Split by **clip**, never by frame, or the same audio ends up in train and test.
- 143 straddling frames mix two clips; drop them for training.
- One room, one board, one microphone path (simulated); 24 clips per class is small.

**What it should not be used for.** Deploying a real doorbell keyword spotter, or claiming accuracy on
human speech. Speaker or accent identification. Any other room, device, sampling rate (not 8 kHz) or
number format (not int8) without re-collecting. Anything about real people: there are none in it.

## Live run checklist (rehearsed)

The live run with the memo's settings was rehearsed on the COM port at 2 Mbaud (`rehearsal.py`):
all counts OK (7,201 frames, 0 gaps, 0 bad CRCs, 0 UART errors, 7,199/7,199 feature frames); compute 704 µs mean / 759 µs max per frame; lag 16 ms median, 46 ms worst; CRC sent `45c9c660` = PSRAM `45c9c660` = flash `45c9c660`; SAVE 33.8 s.

1. Flash `doorbell_board/` with the Tools settings above; `python board_link.py ports`; `info` on both ports.
2. `python rehearsal.py --port <COM> --baud 2000000`: 144 clips, features on, PSRAM, counts, SAVE, CRCs.
3. Unplug both cables, wait 10 s, replug.
4. `python mission2_board.py --port <USB> verify`: dump the flash, CRC `45c9c660`, PSRAM gone.
5. Show `outputs/rehearsal/rehearsal_com2000000.json` (loss counts) and the dataset `.npz`.

**One number changes: how the design changes** (practice questions):
- *Hop becomes 10 ms:* the frames and bytes back double (18,100 B/s); compute is still 13% of a 10 ms budget.
- *fs becomes 8 kHz:* the filter must stay on (the whine at 7,320 Hz would alias to 680 Hz); the data
  rate halves; use nfft 256; we lose speech above 3.6 kHz.
- *int8 instead of int16:* the bytes halve, but S must be chosen from the loudest expected sound;
  S = 1 costs 27 points of accuracy.
- *Baud drops to 115,200:* only 8 kHz int8 fits in real time.
- *Recording grows to 10 minutes:* 19.2 MB of int16 fits neither PSRAM (8 MB) nor flash (13.5 MB). Use
  int8 at 8 kHz with the filter, or save to flash in chunks as the audio arrives.
- *The whine moves to 9 kHz:* at 16 kHz with the filter, it is removed; without the filter it would
  alias to 7 kHz.

## LLM log (all missions)

We used Claude (Anthropic) inside Claude Code throughout, and we declare it fully. It read the README,
set up the tools, wrote most of the Python and the sketch changes listed below, ran the board
experiments with us, and drafted this report. Every member must still be able to explain every line.

| Mission | What we asked | What it gave | How we checked it |
|---|---|---|---|
| Set-up | Install tools; why only one port? | venv, arduino-cli; identified the ports by USB ID | `board_link.py ports`, PING on each |
| 1 | Bytes/s over USB to an ESP32-S3? | "0.3–1 MB/s; baud is meaningless on CDC" | Measured: the laptop sends 625 kB/s, but only 128 kB/s is lossless |
| 1 | Why does the laptop report more than the board? | `write()` returns before the bytes leave | Board clock vs laptop clock: 11,388 vs 11,836 B/s |
| 2 | What do N16R8 and OPI mean? Why is `fs_total` small? | 16 MB flash / 8 MB octal PSRAM; LittleFS mounts `spiffs` | INFO before and after; the decoded partition table |
| 2 | Write `cmdSave()` | LittleFS chunked write with read-back CRC | CRC three ways, power-cut test |
| 2 | Quantise, pack, SQNR, spectra | `dsp.py`, `mission2_offline.py` | Pack/unpack round trip; SQNR = Δ²/12 theory to 0.1 dB |
| 3 | FFT time on an ESP32-S3? | 0.1–0.2 ms (ESP-DSP), 0.5–1 ms (C); starter "tens of ms" | Starter measured 1,868 ms (LLM 50–100× too optimistic) |
| 3 | Make `features.h` fast | Radix-2 FFT, twiddle and bit-reversal tables, sparse mel | Host harness (6 settings) and the board: ≤ 0.0001 dB |
| 4 | Stop a lost packet shifting labels | `alignToSeq()` + `resync` | Skip test: 0 frames off the grid |
| 4 | Accounting, labelling, dataset | `mission4_dataset.py`, `common.label_frames` | Prediction = measurement on two full runs |
| 5 | Compare, heat maps, nearest centroid | `mission5_shift.py` | Simulated prediction confirmed by the real board |
| All | Draft the mission records, memo and data card | This document | **Team to review, edit into our own words, and add our own reflections** |

## Team reflection and roles

*To be completed by the team. The README asks us to rotate Builder, Measurer, Skeptic and Scribe
through the missions, and for everyone to be able to answer without a laptop.*

| Mission | Builder | Measurer | Skeptic | Scribe |
|---|---|---|---|---|
| 1 The pipe | [name] | [name] | [name] | [name] |
| 2 What to send / where to keep it | [name] | [name] | [name] | [name] |
| 3 Features on the board | [name] | [name] | [name] | [name] |
| 4 Nothing lost | [name] | [name] | [name] | [name] |
| 5 Laptop vs board | [name] | [name] | [name] | [name] |

**Reflection** (each member, a few sentences): what surprised you most (for us, candidates: the starter
being 93× too slow; native USB *losing* data while the slower COM never did; the board's maths being
perfect while the format choice decided everything), what you would do differently, and which part you
can now explain best.

## Appendix: files and how to reproduce

| File | Purpose |
|---|---|
| `dsp.py` | quantise / dequantise / pack / unpack, SQNR, spectrum, mel filterbank, `features()` |
| `common.py`, `board_runs.py` | helpers: all clips, payloads, frame labelling, cached board runs |
| `mission1_pipe.py` … `mission5_shift.py` | one script per mission (see `TEAM28_GUIDE.md` for commands) |
| `mission2_offline.py` | aliasing spectra, SQNR, clipping (no board) |
| `host_test/feat_host.cpp`, `compare_host.py` | run `features.h` on the laptop and compare with NumPy |
| `rehearsal.py` | the live run with the memo's settings |
| `make_report_figures.py`, `docs/build_report.py` | the extra figures and this PDF |
| `doorbell_board/` | our sketch: `doorbell_board.ino`, `features.h`, `partitions.csv` |
| `outputs/` | every measurement as JSON, every plot, the cached board runs and the dataset |
