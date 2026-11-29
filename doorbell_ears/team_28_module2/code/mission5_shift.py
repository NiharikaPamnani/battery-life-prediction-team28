"""
mission5_shift.py -- Mission 5: laptop vs board (domain shift), and does it matter to a model?

  python mission5_shift.py --port P collect [--speed 1] [--only 16k_i16_S1,16k_i8_S1]
        streams all 144 clips once per setting and caches the board features (outputs/board_runs/)
  python mission5_shift.py analyse --source board      # uses the cached board runs
  python mission5_shift.py analyse --source sim        # no board: "board" = NumPy on the board's
                                                       # quantised samples (our features.h matches it
                                                       # to 1e-4 dB on the laptop) -- a preview only

For each setting:
  diff vs ORIGINAL   board - NumPy(original float32 clips, filter on, same fs)   = everything together
  diff vs SAME-Q     board - NumPy(the same quantised samples)                   = the board's arithmetic only
  -> their difference is what quantisation (and, at 8 kHz without filter, aliasing) costs.
Reports mean and worst |diff| in dB, per band and per class (straddling frames excluded),
draws a class x band heat map, and runs a nearest-centroid classifier:
  train on LAPTOP features of 2/3 of the clips, test on the other 1/3 with laptop, then board features.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from board_runs import SETTINGS, load_run, run_setting
from common import CLIPS, all_clips, label_frames, make_payload, open_board, save_json
from dsp import features
from team_audio import CLASSES

OUT = "outputs/mission5"
DEFAULT = ["16k_i16_S1", "16k_i8_S1", "16k_i8_S075", "16k_i8_S05", "8k_i16_nofilter"]


# ------------------------------------------------------------------ features of every kind, frame-aligned
def laptop_reference(s):
    """NumPy features of the ORIGINAL float32 stream. For an unfiltered setting, the laptop reference
    is the FILTERED clip at the same fs (that is what the laptop would have trained on)."""
    x = all_clips(s.fs, antialias=True)
    return features(x, s.fs, s.win, s.hop, s.nfft, s.mels, s.mfcc, return_first=True)


def same_quantised(s):
    x = all_clips(s.fs, antialias=s.antialias)
    _, xq = make_payload(x, s.fmt, s.scale)
    return features(xq, s.fs, s.win, s.hop, s.nfft, s.mels, s.mfcc, return_first=True)


def board_features(s, source):
    if source == "sim":
        return same_quantised(s)
    d = load_run(s.name)
    return d["features"], d["first_sample"]


def align(F, first, hop, n):
    """Put frames at their position k = first/hop; rows that never arrived stay NaN."""
    out = np.full((n, F.shape[1]), np.nan)
    k = np.asarray(first) // hop
    ok = (k >= 0) & (k < n)
    out[k[ok]] = F[ok]
    return out


# ------------------------------------------------------------------ classifier
def clip_vectors(F, first, s):
    """Per-clip mean and std of every band (straddling / missing frames dropped)."""
    clip_id, _, _, straddle = label_frames(first, s.fs, s.win)
    V, ids = [], []
    for c, _ in CLIPS:
        m = (clip_id == c) & ~straddle & ~np.isnan(F).any(1)
        if m.sum() < 5:
            continue
        V.append(np.r_[F[m].mean(0), F[m].std(0)]); ids.append(c)
    return np.array(V), np.array(ids)


def split():
    """Deterministic 2/3 train, 1/3 test, balanced: within each class, every 3rd clip is test."""
    test = {c for c, _ in CLIPS if (c % 24) % 3 == 2}
    return test


def nearest_centroid(Vtr, ytr, Vte):
    mu, sd = Vtr.mean(0), Vtr.std(0) + 1e-9                    # standardise with the TRAINING set only
    Z = (Vtr - mu) / sd
    cent = np.array([Z[ytr == k].mean(0) for k in range(len(CLASSES))])
    Zt = (Vte - mu) / sd
    return np.argmin(((Zt[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)


# ------------------------------------------------------------------ main analysis
def analyse(source, names):
    os.makedirs(OUT, exist_ok=True)
    lab = dict(CLIPS)
    test = split()
    res = {"source": source}
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 2.6 * len(names)), squeeze=False, layout="constrained")
    for row, name in enumerate(names):
        s = SETTINGS[name]
        Fl, fl = laptop_reference(s)
        Fq, fq = same_quantised(s)
        Fb, fb = board_features(s, source)
        n = len(Fl)
        L, Q, B = align(Fl, fl, s.hop, n), align(Fq, fq, s.hop, n), align(Fb, fb, s.hop, n)
        first = np.arange(n) * s.hop
        _, label, label_idx, straddle = label_frames(first, s.fs, s.win)
        keep = ~straddle & ~np.isnan(B).any(1)
        d_orig, d_same = (B - L)[keep], (B - Q)[keep]
        per_band = np.abs(d_orig).mean(0)
        per_class = {c: float(np.abs(d_orig[label[keep] == c]).mean()) for c in CLASSES}
        heat = np.array([np.abs(d_orig[label[keep] == c]).mean(0) for c in CLASSES])
        r = dict(frames_compared=int(keep.sum()), frames_missing=int(np.isnan(B).any(1).sum()),
                 vs_original=dict(mean_abs_db=float(np.abs(d_orig).mean()), worst_abs_db=float(np.abs(d_orig).max()),
                                  mean_signed_db=float(d_orig.mean()),
                                  worst_band=int(per_band.argmax()), per_band_mean_abs_db=per_band.round(3),
                                  per_class_mean_abs_db=per_class),
                 vs_same_quantised=dict(mean_abs_db=float(np.abs(d_same).mean()), worst_abs_db=float(np.abs(d_same).max())))
        # heat maps: class x band, and one example clip frame x band
        a = axes[row, 0]
        im = a.imshow(heat, aspect="auto", cmap="viridis", vmin=0)
        a.set_yticks(range(len(CLASSES)), CLASSES); a.set_xlabel("mel band")
        a.set_title(f"{name}: mean |board - laptop(original)| dB"); fig.colorbar(im, ax=a)
        a = axes[row, 1]
        seg = slice(120 * 50, 121 * 50)                       # silence clip 120 (quietest: where noise shows)
        im = a.imshow((B - L)[seg].T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-15, vmax=15)
        a.set_xlabel("frame (silence clip 120)"); a.set_ylabel("band"); a.set_title(f"{name}: board - laptop (dB)")
        fig.colorbar(im, ax=a)

        # nearest centroid: train on laptop features (original), test on laptop and on board
        Vl, idl = clip_vectors(L, first, s)
        Vb, idb = clip_vectors(B, first, s)
        y = lambda ids: np.array([CLASSES.index(lab[c]) for c in ids])
        tr = np.array([c not in test for c in idl])
        te_l = np.array([c in test for c in idl])
        te_b = np.array([c in test for c in idb])
        acc_l = float((nearest_centroid(Vl[tr], y(idl[tr]), Vl[te_l]) == y(idl[te_l])).mean())
        acc_b = float((nearest_centroid(Vl[tr], y(idl[tr]), Vb[te_b]) == y(idb[te_b])).mean())
        r["classifier"] = dict(train_clips=int(tr.sum()), test_clips=int(te_l.sum()),
                               acc_test_laptop=acc_l, acc_test_board=acc_b)
        res[name] = r
        print(f"{name:16s} vs original: mean {r['vs_original']['mean_abs_db']:6.2f} dB, worst {r['vs_original']['worst_abs_db']:6.2f} dB "
              f"(band {r['vs_original']['worst_band']}) | vs same-quantised: worst {r['vs_same_quantised']['worst_abs_db']:.4f} dB | "
              f"acc laptop {acc_l:.0%} -> board {acc_b:.0%}")
    fig.savefig(f"{OUT}/heatmaps_{source}.png", dpi=110); plt.close(fig)
    save_json(f"{OUT}/results_{source}.json", res)
    print(f"wrote {OUT}/results_{source}.json and heatmaps_{source}.png")


def collect(port, baud, speed, names):
    b = open_board(port, baud)
    for name in names:
        r, meta = run_setting(b, SETTINGS[name], speed=speed)
        print(f"{name:16s} frames {len(r['features'])}/{r['expected_features']} lost {r['lost_features']} "
              f"board {r['board']}")
    b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "analyse"])
    ap.add_argument("--port"); ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--source", choices=["board", "sim"], default="board")
    ap.add_argument("--only", default=",".join(DEFAULT))
    a = ap.parse_args()
    names = a.only.split(",")
    if a.what == "collect":
        collect(a.port, a.baud, a.speed, names)
    else:
        analyse(a.source, names)


if __name__ == "__main__":
    main()
