# Data card — Team 28, Module 2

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
