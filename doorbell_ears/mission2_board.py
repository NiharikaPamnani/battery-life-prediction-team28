"""
mission2_board.py -- Mission 2, the parts on the board: where to keep the recording.

  python mission2_board.py --port P limits             # longest recording in SRAM, then PSRAM
  python mission2_board.py --port P record [--fmt i16 --scale 1.0 --fs 16000]
        streams all 144 clips into PSRAM, SAVEs to flash, writes the CRC we expect to
        outputs/mission2/expected.json
  (now unplug the board, wait, plug it back in)
  python mission2_board.py --port P verify              # dump("flash"), CRC check, did PSRAM survive?

Use the USB port for record/verify: dumping megabytes over a 921,600-baud UART takes a minute.
"""
import argparse
import json
import time
import zlib

import numpy as np

from common import all_clips, make_payload, open_board, save_json
from dsp import FMT_BYTES

OUT = "outputs/mission2"


def limits(b):
    info = b.info()
    print("INFO", info)
    res = {"info": info}
    x = all_clips(16000, True)
    pl, _ = make_payload(x, "i16", 1.0)
    # SRAM: ask for the largest free internal block, then confirm it fills
    for where in ("sram", "psram"):
        largest = info["heap_largest"] if where == "sram" else info.get("psram_largest", 0)
        if not largest:
            print(f"{where}: none available (psram_size={info.get('psram_size')})")
            res[where] = {"largest_block": 0}
            continue
        want = int(largest * 0.95) & ~1                        # leave a little for the stream itself
        n = min(len(pl), want + 64_000)                        # send a bit more than fits, to see store_full
        try:
            r = b.stream(pl[:n], fs=16000, fmt="i16", feat=False, store=where, max_bytes=want, speed=0)
            s = r["board"]
            secs = s["stored"] / (16000 * 2)
            print(f"{where}: asked {want:,} B, stored {s['stored']:,} B = {secs:.1f} s of 16 kHz i16 "
                  f"({s['stored'] / 16000:.1f} s of i8), store_full={s['store_full']}")
            res[where] = dict(largest_block=largest, asked=want, stored=s["stored"], store_full=s["store_full"],
                              seconds_16k_i16=secs, seconds_16k_i8=s["stored"] / 16000, seconds_8k_i8=s["stored"] / 8000)
        except RuntimeError as e:
            print(f"{where}: board refused -> {e}")
            res[where] = {"error": str(e), "largest_block": largest}
    # does the whole recording (all 144 clips) fit in PSRAM?
    for fmt in ("f32", "i16", "i8"):
        need = 144 * 16000 * FMT_BYTES[fmt]
        print(f"all 144 clips at 16 kHz {fmt}: {need:,} B -> PSRAM largest block {info.get('psram_largest', 0):,} B"
              f" -> {'fits' if need <= info.get('psram_largest', 0) else 'does NOT fit'};"
              f" flash fs_total {info.get('fs_total', 0):,} B -> {'fits' if need + 16384 <= info.get('fs_total', 0) else 'does NOT fit'}")
    save_json(f"{OUT}/limits.json", res)


def record(b, fs, fmt, scale, antialias):
    x = all_clips(fs, antialias)
    pl, _ = make_payload(x, fmt, scale)
    sent_crc = zlib.crc32(pl)
    print(f"streaming {len(pl):,} B ({fs} Hz {fmt} S={scale}) into PSRAM ...")
    r = b.stream(pl, fs=fs, fmt=fmt, scale=scale, feat=False, store="psram", speed=0)
    print("board:", r["board"])
    print("CRC psram:", b.crc("psram"), f" sent crc={sent_crc:08x}")
    t = time.time()
    sv = b.save()
    print(f"SAVE -> {sv}  ({time.time() - t:.1f} s on the laptop clock)")
    print("CRC flash:", b.crc("flash"))
    print("INFO after save:", b.info())
    exp = dict(n=len(pl), crc=f"{sent_crc:08x}", fs=fs, fmt=fmt, scale=scale, antialias=antialias,
               save=sv, board=r["board"], when=time.ctime())
    save_json(f"{OUT}/expected.json", exp)
    print("now UNPLUG the board (both cables), wait 10 s, plug back in, then run: verify")


def verify(b):
    exp = json.load(open(f"{OUT}/expected.json"))
    print("INFO after replug:", b.info())
    t = time.time()
    data = b.dump("flash")
    dt = time.time() - t
    got = zlib.crc32(data)
    ok = len(data) == exp["n"] and f"{got:08x}" == exp["crc"]
    print(f"dump(flash): {len(data):,} B in {dt:.1f} s ({len(data) / max(dt, 1e-9):,.0f} B/s)  "
          f"crc {got:08x} vs sent {exp['crc']} -> {'MATCH' if ok else 'MISMATCH'}")
    print("board's own CRC of flash:", b.crc("flash"))
    ps = b.crc("psram")
    print("CRC psram after replug:", ps, "-> the PSRAM copy", "survived?!" if ps.get("n") else "is gone (RAM loses power)")
    save_json(f"{OUT}/verify.json", dict(flash_bytes=len(data), flash_crc=f"{got:08x}", expected=exp["crc"],
                                         match=ok, dump_seconds=dt, psram_after=ps))
    np.save(f"{OUT}/flash_dump.npy", np.frombuffer(data, np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True); ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("what", choices=["limits", "record", "verify"])
    ap.add_argument("--fs", type=int, default=16000); ap.add_argument("--fmt", default="i16")
    ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--no-filter", action="store_true")
    a = ap.parse_args()
    b = open_board(a.port, a.baud, timeout=10)
    {"limits": lambda: limits(b),
     "record": lambda: record(b, a.fs, a.fmt, a.scale, not a.no_filter),
     "verify": lambda: verify(b)}[a.what]()
    b.close()


if __name__ == "__main__":
    main()
