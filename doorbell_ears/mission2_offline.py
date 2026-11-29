"""
mission2_offline.py -- Mission 2, the parts that need no board.

  1. Spectra of a silence clip at 48 kHz, and at 8 kHz with and without the anti-alias filter.
     Find the extra peak and work out where it really comes from.
  2. SQNR for int16 and int8, on a word clip and a silence clip, for several scales S.
  3. Clipping: how many samples of all 144 clips exceed each S.
  4. Payload sizes for the storage part (how many bytes is the whole recording?).

Writes plots and a summary to outputs/mission2/.
    python mission2_offline.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp import alias_frequency, dequantise, quantise, spectrum_db, sqnr_db, FMT_BYTES
from team_audio import CLASSES, _team, clip_list, get_clip

TEAM = 28
OUT = "outputs/mission2"
os.makedirs(OUT, exist_ok=True)
room = _team(TEAM)
SIL = 120          # first _silence clip
WORD = 0           # first "on" clip
summary = {"room": room}

# ------------------------------------------------------------------ 1. aliasing
fig, ax = plt.subplots(3, 1, figsize=(9, 9))
cases = [(48000, False, "48 kHz (the microphone's own rate)"),
         (8000, False, "8 kHz, NO anti-alias filter (every 6th sample)"),
         (8000, True, "8 kHz WITH anti-alias filter")]
peaks = {}
for a, (fs, aa, title) in zip(ax, cases):
    x = get_clip(TEAM, SIL, fs, antialias=aa)
    f, db = spectrum_db(x, fs)
    a.plot(f, db, lw=0.7)
    lo = f > 300                                   # ignore the hum; find the biggest peak above it
    k = np.argmax(np.where(lo, db, -999))
    peaks[f"{fs}_{'aa' if aa else 'raw'}"] = dict(freq_hz=float(f[k]), level_db=float(db[k]))
    a.annotate(f"{f[k]:.0f} Hz, {db[k]:.1f} dB", (f[k], db[k]), xytext=(10, -5),
               textcoords="offset points", color="C3")
    a.set_title(title); a.set_xlabel("Hz"); a.set_ylabel("dB"); a.set_ylim(-140, 0); a.grid(alpha=.3)
fig.suptitle(f"Team {TEAM} silence clip {SIL}: hum {room['hum']:.0f} Hz, "
             f"regulator whine {room['whine']:.0f} Hz")
fig.tight_layout(); fig.savefig(f"{OUT}/aliasing_spectra.png", dpi=130); plt.close(fig)

pred = alias_frequency(room["whine"], 8000)
summary["aliasing"] = dict(
    peaks=peaks, whine_true_hz=room["whine"], predicted_alias_at_8k_hz=pred,
    explanation=(f"The whine at {room['whine']:.1f} Hz is above the 4 kHz Nyquist limit of 8 kHz "
                 f"sampling, so it folds to |{room['whine']:.1f} - 8000| = {pred:.1f} Hz, right inside "
                 "the speech band. The filter removes it BEFORE sampling; once folded, a 680 Hz alias is "
                 "indistinguishable from a real 680 Hz sound, so no filter afterwards can remove it."))

# ------------------------------------------------------------------ 2. SQNR
scales = [1.0, 0.75, 0.5, 0.25, 0.1, 0.05]
sq = {}
for name, cid in [("word", WORD), ("silence", SIL)]:
    x = get_clip(TEAM, cid, 16000, antialias=True)
    for fmt in ("i16", "i8"):
        for S in scales:
            xh = dequantise(quantise(x, fmt, S), fmt, S)
            sq[f"{name}_{fmt}_S{S}"] = round(sqnr_db(x, xh), 2)
summary["sqnr_db"] = sq

fig, ax = plt.subplots(figsize=(7, 4))
for name, ls in [("word", "-"), ("silence", "--")]:
    for fmt in ("i16", "i8"):
        ax.plot(scales, [sq[f"{name}_{fmt}_S{S}"] for S in scales], ls, marker="o", label=f"{fmt} {name}")
ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xticks(scales, [str(S) for S in scales]); ax.minorticks_off()
ax.set_xlabel("scale S (smaller = more gain; loud clips start clipping below S = 0.72)")
ax.set_ylabel("SQNR (dB)"); ax.grid(alpha=.3); ax.legend(); ax.set_title("SQNR vs scale (16 kHz, filtered)")
fig.tight_layout(); fig.savefig(f"{OUT}/sqnr_vs_scale.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ 3. clipping over all 144 clips
allx = np.concatenate([get_clip(TEAM, c, 16000, antialias=True) for c, _ in clip_list(TEAM)])
peak_per_class = {}
for i, lab in enumerate(CLASSES):
    seg = allx[i * 24 * 16000:(i + 1) * 24 * 16000]
    peak_per_class[lab] = float(np.abs(seg).max())
summary["peak_abs"] = float(np.abs(allx).max())
summary["peak_per_class"] = peak_per_class
summary["clipped_fraction"] = {str(S): float(np.mean(np.abs(allx) > S)) for S in scales}
summary["all_clips_sqnr_db"] = {
    f"{fmt}_S{S}": round(sqnr_db(allx, dequantise(quantise(allx, fmt, S), fmt, S)), 2)
    for fmt in ("i16", "i8") for S in scales}

# ------------------------------------------------------------------ 4. storage sizes
summary["recording_bytes"] = {f"{fs // 1000}k_{fmt}": 144 * fs * FMT_BYTES[fmt]
                              for fs in (16000, 8000) for fmt in ("f32", "i16", "i8")}

with open(f"{OUT}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
