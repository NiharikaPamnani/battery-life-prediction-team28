"""
rehearsal.py -- the live run with our memo's settings, end to end.

    python rehearsal.py --port <COM_PORT> [--baud 2000000]

16 kHz, filter on, int16, S=1.0, 30/20 ms, 40 log-mel, speed=1, on the COM port at --baud.
Streams all 144 clips with features ON and store="psram", checks every count, SAVEs to flash,
checks the CRC of PSRAM and flash against what we sent, and writes the labelled dataset.
Unplug / replug / `python mission2_board.py --port P verify` is the last step (by hand).
"""
import argparse
import time
import zlib

from board_runs import SETTINGS, run_setting
from common import all_clips, make_payload, open_board, save_json
from mission4_dataset import account, build_dataset

OUT = "outputs/rehearsal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=2000000)
    a = ap.parse_args()
    s = SETTINGS["16k_i16_S1"]
    pl, _ = make_payload(all_clips(s.fs, s.antialias), s.fmt, s.scale)
    sent = f"{zlib.crc32(pl):08x}"
    b = open_board(a.port, 921600, timeout=10)
    if a.baud != 921600:
        b.set_baud(a.baud)
    t = time.time()
    r, meta = run_setting(b, s, speed=1.0, store="psram", tag=f"rehearsal_{a.baud}")
    rep, ok = account(r, s)
    counts, nstr = build_dataset(r, s, f"{OUT}/dataset_16k_i16_S1_com{a.baud}.npz")
    ps = b.crc("psram")
    t2 = time.time()
    sv = b.save()
    fl = b.crc("flash")
    rep.update(port=a.port, baud=a.baud, stream_wall_s=t2 - t, sent_crc=sent, psram_crc=f"{ps['crc']:08x}",
               flash_crc=f"{fl['crc']:08x}", save=sv, frames_per_class=counts, straddling=nstr,
               crc_all_match=f"{ps['crc']:08x}" == sent == f"{fl['crc']:08x}", all_counts_ok=ok,
               compute_us_mean=meta.get("compute_us_mean"), compute_us_max=meta.get("compute_us_max"),
               lag_s_median=meta.get("lag_s_median"), lag_s_max=meta.get("lag_s_max"), info=b.info())
    if a.baud != 921600:
        b.set_baud(921600)
    b.close()
    save_json(f"{OUT}/rehearsal_com{a.baud}.json", rep)
    for k in ("all_counts_ok", "crc_all_match", "seq_gaps", "bad_crc", "uart_errors", "lost_features",
              "features_received", "expected_features", "samples_board", "compute_us_mean", "compute_us_max",
              "lag_s_median", "lag_s_max", "sent_crc", "psram_crc", "flash_crc", "save"):
        print(f"{k:20s} {rep[k]}")


if __name__ == "__main__":
    main()
