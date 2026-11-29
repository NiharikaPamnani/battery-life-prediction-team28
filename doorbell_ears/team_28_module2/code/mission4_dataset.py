"""
mission4_dataset.py -- Mission 4: nothing lost. Loss accounting, labelled dataset, data card numbers.

  python mission4_dataset.py predict                       # (no board) what the counts SHOULD be
  python mission4_dataset.py --port P full [--setting 16k_i16_S1 --speed 1]
        all 144 clips, every count checked, dataset saved to outputs/mission4/dataset_<setting>.npz
  python mission4_dataset.py --port P skip                 # skip=(10, 11, 200): does accounting find exactly them?
  python mission4_dataset.py --port P losshunt [--set-baud 2000000]   (COM)   # raise speed until data goes missing

The dataset has, for every feature frame: features, label, label index, clip id, first_sample and
a 'straddle' flag (frame covers two clips -> do not train on it).
"""
import argparse
import os

import numpy as np

from board_runs import SETTINGS, run_setting
from common import CLIPS, label_frames, open_board, save_json
from dsp import n_frames
from team_audio import CLASSES

OUT = "outputs/mission4"


def predict(s, spp=320, n_clips=144):
    n = n_clips * s.fs
    p = dict(samples=n, packets_D=int(np.ceil(n / spp)), packets_total_with_END=int(np.ceil(n / spp)) + 1,
             feature_frames=n_frames(n, s.win, s.hop), frames_per_clip_clean=n_frames(s.fs, s.win, s.hop),
             straddling_frames=n_frames(n, s.win, s.hop) - n_clips * n_frames(s.fs, s.win, s.hop))
    return p


def account(r, s, skip=(), spp=320, n_clips=144):
    """Check every count against what we sent. Returns (report, all_ok)."""
    bd = r["board"] or {}
    p = predict(s, spp, n_clips)
    n_lost_samples = sum(min(spp, p["samples"] - k * spp) for k in skip)
    rep = dict(
        packets_sent_by_laptop=r["packets_sent"], board_frames_ok=bd.get("frames_ok"),
        expected_frames_ok=p["packets_total_with_END"] - len(skip),
        seq_gaps=bd.get("seq_gaps"), expected_seq_gaps=len(skip), bad_crc=bd.get("bad_crc"), dup=bd.get("dup"),
        uart_errors=bd.get("uart_errors"), samples_board=bd.get("samples"),
        expected_samples=p["samples"] - n_lost_samples, gap_samples=bd.get("gap_samples"),
        features_board_sent=bd.get("features"), features_received=len(r["features"]),
        expected_features=r["expected_features"], lost_features=r["lost_features"], bad_crc_back=r["bad_crc_back"])
    # which feature frames are missing, by position? (first_sample is a multiple of hop)
    have = set((r["first_sample"] // s.hop).tolist())
    missing = sorted(set(range(r["expected_features"])) - have)
    rep["missing_frame_positions"] = missing[:50]
    rep["missing_frame_count"] = len(missing)
    # which packets did those frames need? frame k needs samples k*hop .. k*hop+win-1
    pk = sorted({q for k in missing for q in range((k * s.hop) // spp, (k * s.hop + s.win - 1) // spp + 1)})
    rep["packets_implicated_by_missing_frames"] = pk[:50]
    ok = (rep["board_frames_ok"] == rep["expected_frames_ok"] and rep["seq_gaps"] == len(skip)
          and rep["bad_crc"] == 0 and rep["samples_board"] == rep["expected_samples"]
          and rep["bad_crc_back"] == 0 and (len(skip) > 0 or rep["lost_features"] == 0))
    return rep, ok


def build_dataset(r, s, path):
    first = r["first_sample"]
    clip_id, label, label_idx, straddle = label_frames(first, s.fs, s.win)
    np.savez_compressed(path, features=r["features"].astype(np.float32), label=label, label_idx=label_idx,
                        clip_id=clip_id, first_sample=first, straddle=straddle, classes=np.array(CLASSES),
                        fs=s.fs, win=s.win, hop=s.hop, nfft=s.nfft, mels=s.mels, mfcc=s.mfcc, fmt=s.fmt,
                        scale=s.scale, antialias=s.antialias, team=28)
    counts = {c: dict(total=int((label == c).sum()), clean=int(((label == c) & ~straddle).sum())) for c in CLASSES}
    return counts, int(straddle.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["predict", "full", "skip", "losshunt"])
    ap.add_argument("--port"); ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--set-baud", type=int, default=0, help="COM only: switch the UART to this baud first")
    ap.add_argument("--setting", default="16k_i16_S1"); ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    s = SETTINGS[a.setting]
    if a.what == "predict":
        p = predict(s); print(p); save_json(f"{OUT}/prediction_{s.name}.json", p); return
    b = open_board(a.port, a.baud)

    if a.what == "full":
        r, meta = run_setting(b, s, speed=a.speed, store="psram", tag="full")
        rep, ok = account(r, s)
        counts, nstr = build_dataset(r, s, f"{OUT}/dataset_{s.name}.npz")
        rep.update(prediction=predict(s), frames_per_class=counts, straddling=nstr, all_counts_ok=ok,
                   speed=a.speed, port=a.port)
        save_json(f"{OUT}/accounting_{s.name}.json", rep)
        for k, v in rep.items():
            print(f"{k:38s} {v}")
        print("ALL COUNTS OK" if ok else "SOMETHING WAS LOST -- see above")

    elif a.what == "skip":
        skip = (10, 11, 200)
        ids = list(range(0, 144, 12))                           # 12 s = 600 packets, so packet 200 is inside
        r, meta = run_setting(b, s, speed=a.speed, skip=skip, ids=ids, tag="skip")
        rep, _ = account(r, s, skip=skip, n_clips=len(ids))
        exact = rep["seq_gaps"] == 3 and set(rep["packets_implicated_by_missing_frames"]) >= set(skip)
        # first_sample after the gap: with our fix it stays on the k*hop grid (no shift)
        fs_ = r["first_sample"]
        off_grid = int(np.sum(fs_ % s.hop != 0))
        after = fs_[fs_ > 200 * 320][:3].tolist()
        rep.update(skip=skip, accounting_finds_exactly_these=exact, frames_off_hop_grid=off_grid,
                   first_samples_after_packet_200=after, board=r["board"])
        save_json(f"{OUT}/skip_test.json", rep)
        for k, v in rep.items():
            print(f"{k:38s} {v}")
        print("first_sample stays on the hop grid after gaps (labels cannot shift)" if off_grid == 0
              else "first_sample SHIFTED after a gap: labels after it would be wrong")

    elif a.what == "losshunt":
        if a.set_baud:                                          # COM port only; USB ignores baud
            b.set_baud(a.set_baud)
        res = {}
        ids = list(range(0, 144, 12))
        for speed in (1, 2, 4, 8, 16, 32, 0):
            r, meta = run_setting(b, s, speed=speed, ids=ids, tag=f"hunt{speed}")
            rep, ok = account(r, s, n_clips=len(ids))
            res[str(speed)] = dict(ok=ok, seq_gaps=rep["seq_gaps"], bad_crc=rep["bad_crc"], uart_errors=rep["uart_errors"],
                                   samples=rep["samples_board"], expected=rep["expected_samples"],
                                   lost_features=rep["lost_features"], ms=(r["board"] or {}).get("ms"))
            print(f"speed {speed:>3}: {'zero loss' if ok else 'LOSS'}  {res[str(speed)]}")
        save_json(f"{OUT}/losshunt_{os.path.basename(a.port)}_{a.set_baud or 'default'}.json", res)
        if a.set_baud:
            b.set_baud(921600)
    b.close()


if __name__ == "__main__":
    main()
