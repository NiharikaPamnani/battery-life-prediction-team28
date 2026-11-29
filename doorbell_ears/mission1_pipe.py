"""
mission1_pipe.py -- Mission 1: how many bytes per second really reach the board?

    python mission1_pipe.py --com /dev/cu.usbserial-XXXX --usb /dev/cu.usbmodemXXXX
    (either port alone works too)

Measures, with feat=False and store="none" (the board only receives):
  A. speed=0 throughput on COM at 115,200 / 921,600 / 2,000,000 baud, and on USB (each run twice:
     the first run of anything is often slower)
  B. the real-time table: 16 kHz f32/i16/i8 and 8 kHz i16/i8 at speed=1 on each port
  C. samples_per_packet = 8, 64, 320, 1024
  D. the bytes per second the board sends back as features (calculated, then checked in Mission 3)

Throughput uses the BOARD's clock (summary 'ms' = first byte to last frame), not the laptop's
send time, because pyserial's write() can return before the bytes have left the laptop.
Writes outputs/mission1/results.json and speed_vs_baud.png.
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import all_clips, make_payload, open_board, save_json, summary_of
from dsp import FMT_BYTES, board_frame_bytes

OUT = "outputs/mission1"
COM_BAUDS = [115200, 921600, 2000000]
HDR = 13   # bytes of header + CRC per frame


def theory():
    t = {"audio_Bps": {f"{fs // 1000}k_{fmt}": fs * FMT_BYTES[fmt]
                       for fs in (16000, 8000) for fmt in ("f32", "i16", "i8")},
         "uart_Bps": {str(b): b / 10 for b in COM_BAUDS},     # 10 bits on the wire per byte
         "feature_back_Bps_40mel_hop20ms": board_frame_bytes(40) * 50,
         "feature_back_Bps_13mfcc_hop10ms": board_frame_bytes(13) * 100}
    return t


def measure(b, payload, fmt="i16", fs=16000, speed=0.0, spp=320):
    r = b.stream(payload, fs=fs, fmt=fmt, feat=False, store="none", speed=speed, samples_per_packet=spp)
    s = r["board"] or {}
    ms = max(s.get("ms", 0), 1)
    wire = r["bytes_sent"] + HDR * (r["packets_sent"] + 1)          # what actually crossed the cable
    out = summary_of(r)
    out.update(payload_Bps_board=r["bytes_sent"] / (ms / 1000), wire_Bps_board=wire / (ms / 1000),
               payload_Bps_laptop=r["bytes_sent"] / r["send_seconds"],
               samples_per_s_board=s.get("samples", 0) / (ms / 1000),
               loss=dict(seq_gaps=s.get("seq_gaps"), bad_crc=s.get("bad_crc"), uart_errors=s.get("uart_errors"),
                         samples_expected=len(payload) // FMT_BYTES[fmt], samples_got=s.get("samples")))
    return out


def payload_for(nbytes, fmt="i16", fs=16000):
    secs = int(np.ceil(nbytes / (fs * FMT_BYTES[fmt])))
    x = all_clips(fs, True, ids=list(range(min(secs, 144))))
    return make_payload(x, fmt, 1.0)[0][:nbytes - nbytes % FMT_BYTES[fmt]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--com"); ap.add_argument("--usb")
    ap.add_argument("--quick", action="store_true", help="smaller payloads")
    ap.add_argument("--plot-only", action="store_true", help="redraw the plot from results.json")
    a = ap.parse_args()
    if a.plot_only:
        return plot(json.load(open(f"{OUT}/results.json")))
    res = {"theory": theory(), "speed0": {}, "realtime": {}, "spp": {}}
    big = 200_000 if a.quick else 1_000_000

    ports = []
    if a.com: ports.append(("COM", a.com))
    if a.usb: ports.append(("USB", a.usb))
    for name, port in ports:
        b = open_board(port, 921600)
        print(name, b.info())
        settings = COM_BAUDS if name == "COM" else [None]
        for baud in settings:
            if baud:
                b.set_baud(baud)
            # ~5 s worth at the expected rate (theory), at least 32 kB
            n = 32_000 if baud == 115200 else (big if name == "USB" else min(big, int(baud / 10 * 5)))
            pl = payload_for(n)
            for run in (1, 2):
                m = measure(b, pl)
                key = f"{name}_{baud or 'native'}_run{run}"
                res["speed0"][key] = m
                print(f"{key:22s} payload {m['payload_Bps_board']:>11,.0f} B/s (board clock)  "
                      f"laptop says {m['payload_Bps_laptop']:>11,.0f} B/s  loss={m['loss']}")
            # B. real-time table at this baud
            for fs, fmt in [(16000, "f32"), (16000, "i16"), (16000, "i8"), (8000, "i16"), (8000, "i8")]:
                x = all_clips(fs, True, ids=list(range(4)))         # 4 s of audio
                pl, _ = make_payload(x, fmt, 1.0)
                m = measure(b, pl, fmt=fmt, fs=fs, speed=1.0)
                need = fs * FMT_BYTES[fmt] * (1 + HDR / (320 * FMT_BYTES[fmt]))
                ok = m["loss"]["samples_got"] == m["loss"]["samples_expected"] and m["board"]["ms"] < 4000 * 1.10
                key = f"{name}_{baud or 'native'}_{fs // 1000}k_{fmt}"
                res["realtime"][key] = dict(needed_wire_Bps=need, board_ms_for_4s=m["board"]["ms"], keeps_up=bool(ok),
                                            loss=m["loss"])
                print(f"  real time {key:24s} needs {need:>9,.0f} B/s  board took {m['board']['ms']} ms "
                      f"for 4000 ms of audio -> {'OK' if ok else 'NO'}")
        # C. samples per packet (COM at its fastest baud, or USB)
        for spp in (8, 64, 320, 1024):
            m = measure(b, payload_for(big // 2), spp=spp)
            res["spp"][f"{name}_{spp}"] = m
            eff = spp * 2 / (spp * 2 + HDR)
            print(f"  spp={spp:5d} payload {m['payload_Bps_board']:>11,.0f} B/s  wire efficiency {eff:.1%}")
        if name == "COM":
            b.set_baud(921600)                                       # leave it at the sketch default
        b.close()
        time.sleep(0.3)

    save_json(f"{OUT}/results.json", res)
    plot(res)


def plot(res):
    """Speed vs baud for both ports (python mission1_pipe.py --plot-only redraws from results.json)."""
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    com = [(bd, res["speed0"].get(f"COM_{bd}_run2", {}).get("payload_Bps_board")) for bd in COM_BAUDS]
    com = [(bd, v) for bd, v in com if v]
    if com:
        ax.plot([c[0] for c in com], [c[1] for c in com], "o-", label="COM (USB-UART bridge), measured")
        ax.plot(COM_BAUDS, [bd / 10 for bd in COM_BAUDS], "k--", lw=0.8, label="UART limit = baud/10")
    # USB at speed=0 LOSES data (no flow control), so its 'rate' is not a capacity. Plot the fastest
    # zero-loss rate from the speed sweep (mission3 maxspeed, features off) instead, and the lossy
    # goodput separately.
    u0 = res["speed0"].get("USB_native_run2")
    if u0:
        good = u0["loss"]["samples_got"] * 2 / max(u0["board"]["ms"] / 1000, 1e-9)
        ax.axhline(good, color="C3", ls="--", label=f"USB speed=0 goodput (with heavy loss): {good:,.0f} B/s")
    try:
        ms = json.load(open("outputs/mission3/maxspeed_usb.json"))
        ok = [int(k.split("speed")[1]) for k, v in ms.items() if k.startswith("feat0_") and v["lost"] == 0
              and not k.endswith("speed0")]
        if ok:
            safe = max(ok) * 16000 * 2
            ax.axhline(safe, color="C1", label=f"USB (native CDC) fastest zero-loss: {max(ok)}x real time = {safe:,.0f} B/s")
    except FileNotFoundError:
        pass
    same = {}
    for k, v in res["theory"]["audio_Bps"].items():     # 16k_i16 and 8k_f32 are both 32 kB/s, etc.
        same.setdefault(v, []).append(k)
    for v, ks in same.items():
        ax.axhline(v, color="grey", lw=0.5, ls=":"); ax.text(COM_BAUDS[0], v, " = ".join(ks), fontsize=7, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("COM baud rate"); ax.set_ylabel("payload bytes/s (board clock)")
    ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title("Mission 1: speed vs baud, both ports")
    fig.savefig(f"{OUT}/speed_vs_baud.png", dpi=130)
    print(f"wrote {OUT}/results.json and speed_vs_baud.png")


if __name__ == "__main__":
    main()
