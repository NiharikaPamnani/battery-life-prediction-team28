"""
mission3_features.py -- Mission 3: features on the board, and is the board fast enough?

  python mission3_features.py plot                         # (no board) log-mel of one clip per class
  python mission3_features.py --port P keepup --tag starter  # 10 s at speed=1 with the STARTER sketch
  python mission3_features.py --port P keepup --tag fast     # ... and again with our fast features.h
  python mission3_features.py --port P maxspeed            # fastest speed, features off and on
  python mission3_features.py --port P variants            # win 25/hop 10 ms, and 13 MFCC

Every board result is checked against dsp.features() run on the SAME quantised samples.
Budget: one frame must be computed in less than one hop (20 ms at hop=320, 16 kHz).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from board_runs import Setting, run_setting
from common import all_clips, make_payload, open_board, save_json, summary_of
from dsp import board_frame_bytes, features
from team_audio import CLASSES, get_clip

OUT = "outputs/mission3"


def plot_classes():
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True, layout="constrained")
    for a, (i, lab) in zip(ax.flat, enumerate(CLASSES)):
        cid = i * 24
        F = features(get_clip(28, cid, 16000, antialias=True))
        im = a.imshow(F.T, origin="lower", aspect="auto", vmin=-90, vmax=0, cmap="magma",
                      extent=[0, F.shape[0] * 0.02, 0, 40])
        a.set_title(f"{lab} (clip {cid})"); a.set_xlabel("time (s)"); a.set_ylabel("mel band")
    fig.colorbar(im, ax=ax, label="dB"); fig.suptitle("Team 28 log-mel features (NumPy), 40 bands, 30/20 ms")
    fig.savefig(f"{OUT}/logmel_per_class.png", dpi=130); plt.close(fig)
    print(f"wrote {OUT}/logmel_per_class.png")


def check(r, xq, s: Setting):
    ref = features(xq, s.fs, s.win, s.hop, s.nfft, s.mels, s.mfcc)
    got = r["features"]
    k = r["first_sample"] // s.hop                           # match frames by position, not order
    ok = (k >= 0) & (k < len(ref))
    d = np.abs(got[ok] - ref[k[ok]])
    return dict(max_abs_diff_db=float(d.max()) if d.size else None, mean_abs_diff_db=float(d.mean()) if d.size else None,
                frames_compared=int(ok.sum()))


def keepup(b, tag):
    res = {}
    s = Setting("keepup")
    ids = list(range(0, 144, 15))[:10]                        # 10 s, a mix of classes
    x = all_clips(16000, True, ids=ids)
    _, xq = make_payload(x, "i16", 1.0)
    r, meta = run_setting(b, s, speed=1.0, ids=ids, tag=tag)
    meta["vs_numpy"] = check(r, xq, s)
    budget_us = s.hop / s.fs * 1e6
    meta["budget_us"] = budget_us
    res[tag] = meta
    print(f"[{tag}] compute_us mean {meta.get('compute_us_mean', 0):,.0f}  max {meta.get('compute_us_max', 0):,}  "
          f"budget {budget_us:,.0f} us/frame")
    print(f"[{tag}] lag median {meta.get('lag_s_median', float('nan')):.3f} s, last {meta.get('lag_s_last', float('nan')):.3f} s "
          f"(growing lag = not keeping up)")
    print(f"[{tag}] frames {len(r['features'])}/{r['expected_features']}  vs NumPy {meta['vs_numpy']}")
    print(f"[{tag}] board summary {r['board']}")
    if len(r["lag_s"]):
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(r["first_sample"] / 16000, r["lag_s"], ".-")
        ax.set_xlabel("audio time (s)"); ax.set_ylabel("lag (s)"); ax.set_title(f"lag, {tag}"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(f"{OUT}/lag_{tag}.png", dpi=130); plt.close(fig)
    save_json(f"{OUT}/keepup_{tag}.json", res)


def maxspeed(b):
    res = {}
    s = Setting("speed")
    ids = list(range(0, 144, 12))                             # 12 s
    x = all_clips(16000, True, ids=ids)
    pl, _ = make_payload(x, "i16", 1.0)
    for feat in (False, True):
        for speed in (1, 2, 4, 8, 16, 32, 64, 0):
            r = b.stream(pl, fs=16000, fmt="i16", feat=feat, speed=speed)
            sm = r["board"] or {}
            lost = (len(pl) // 2 - sm.get("samples", 0)) + (r["lost_features"] if feat else 0)
            real = (len(pl) / 2 / 16000) / max(sm.get("ms", 1) / 1000, 1e-9)
            key = f"feat{int(feat)}_speed{speed}"
            res[key] = dict(lost=lost, achieved_x_realtime=real, **summary_of(r))
            print(f"{key:18s} lost={lost:6d}  achieved {real:6.1f}x real time  gaps={sm.get('seq_gaps')} "
                  f"uart_err={sm.get('uart_errors')} lag_last={res[key].get('lag_s_last', float('nan')):.3f}")
    save_json(f"{OUT}/maxspeed.json", res)


def variants(b):
    res = {}
    ids = list(range(0, 144, 15))[:10]
    for s in [Setting("v_30_20_mel40"), Setting("v_25_10_mel40", win=400, hop=160),
              Setting("v_30_20_mfcc13", mfcc=13), Setting("v_25_10_mfcc13", win=400, hop=160, mfcc=13)]:
        x = all_clips(16000, True, ids=ids)
        _, xq = make_payload(x, "i16", 1.0)
        r, meta = run_setting(b, s, speed=1.0, ids=ids)
        dim = s.mfcc or s.mels
        fps = s.fs / s.hop
        meta.update(vs_numpy=check(r, xq, s), frames_per_s=fps, bytes_back_per_s=board_frame_bytes(dim) * fps,
                    budget_us=1e6 / fps)
        res[s.name] = meta
        print(f"{s.name:16s} compute {meta.get('compute_us_mean', 0):7.0f} us (budget {1e6 / fps:6.0f})  "
              f"back {meta['bytes_back_per_s']:7,.0f} B/s  vs NumPy max {meta['vs_numpy']['max_abs_diff_db']}")
    save_json(f"{OUT}/variants.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["plot", "keepup", "maxspeed", "variants"])
    ap.add_argument("--port"); ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--tag", default="fast")
    a = ap.parse_args()
    import os
    os.makedirs(OUT, exist_ok=True)
    if a.what == "plot":
        return plot_classes()
    b = open_board(a.port, a.baud)
    {"keepup": lambda: keepup(b, a.tag), "maxspeed": lambda: maxspeed(b), "variants": lambda: variants(b)}[a.what]()
    b.close()


if __name__ == "__main__":
    main()
