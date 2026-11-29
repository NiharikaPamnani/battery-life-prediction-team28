"""
make_report_figures.py -- extra figures for the mission records (from saved runs; no board needed).

    python make_report_figures.py
writes outputs/report/m3_lag_compare.png and outputs/report/m4_skip_test.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from board_runs import load_run

OUT = "outputs/report"
os.makedirs(OUT, exist_ok=True)

# Mission 3: lag of the starter vs our features.h, both ports
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for tag, c in [("starter_com", "C3"), ("starter_usb", "C1"), ("fast_com", "C0"), ("fast_usb", "C2")]:
    d = load_run(f"keepup_{tag}")
    us = d["meta"].get("compute_us_mean", 0)
    lab = f"{tag.replace('_', ' ')}: {us / 1000:,.1f} ms/frame, {len(d['features'])}/499 frames"
    ax[0].plot(d["first_sample"] / 16000, d["lag_s"], ".-", color=c, label=lab)
    ax[1].bar(tag.replace("_", "\n"), us / 1000, color=c)
ax[0].set_xlabel("audio time of frame (s)"); ax[0].set_ylabel("lag (s)"); ax[0].set_yscale("symlog", linthresh=0.05)
ax[0].set_title("Lag: features arriving after their audio was due"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
ax[1].axhline(20, color="k", ls="--", lw=1); ax[1].text(-0.4, 24, "budget: one hop = 20 ms", fontsize=8)
ax[1].set_yscale("log"); ax[1].set_ylabel("compute per frame (ms, log)"); ax[1].set_title("Compute time per frame")
fig.savefig(f"{OUT}/m3_lag_compare.png", dpi=130); plt.close(fig)

# Mission 4: the skip test -- with our fix vs the starter's way of counting
d = load_run("16k_i16_S1_skip")
fs = d["first_sample"]
k = fs // 320
# the starter computed first_sample from samples that ARRIVED, so after each lost packet it
# would read 320 samples too early. Rebuild what it would have reported from the same frames:
lost_before = np.array([320 * sum(1 for p in (10, 11, 200) if (p + 1) * 320 <= f) for f in fs])
naive = fs - lost_before
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
ax[0].plot(k, fs - k * 320, ".", ms=3, label="ours: position from seq x samples_per_packet")
ax[0].plot(k, naive - k * 320, ".", ms=3, color="C3", label="starter: counting samples that arrived")
ax[0].set_xlabel("frame position k"); ax[0].set_ylabel("first_sample - k*hop (samples)")
ax[0].set_title("Error in each frame's position after lost packets"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
miss = sorted(set(range(599)) - set(k.tolist()))
ax[1].bar([10, 11, 200], 1, bottom=1.2, width=0.9, color="C1")
ax[1].bar(miss, 1, bottom=0, width=0.9, color="C3")
ax[1].set_xlim(0, 215); ax[1].set_ylim(0, 2.3)
ax[1].set_yticks([0.5, 1.7], ["missing\nframes", "skipped\npackets"])
ax[1].set_xlabel("packet number / frame position (1 packet = 1 hop = 320 samples here)")
ax[1].set_title(f"missing frames {miss}")
fig.savefig(f"{OUT}/m4_skip_test.png", dpi=130); plt.close(fig)
print("wrote", os.listdir(OUT))


# ------------------------------------------------------------------ more figures for the full write-up
import json  # noqa: E402

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

J = lambda p: json.load(open(p))  # noqa: E731

# Mission 1: samples per packet, both ports (COM at 2 Mbaud; USB at speed=0 is lossy -> goodput)
r = J("outputs/mission1/results.json")
fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
spps = [8, 64, 320, 1024]
com = [r["spp"][f"COM_{s}"]["payload_Bps_board"] for s in spps]
usb_good = [r["spp"][f"USB_{s}"]["loss"]["samples_got"] * 2 / max(r["spp"][f"USB_{s}"]["board"]["ms"] / 1000, 1e-9) for s in spps]
eff = [s * 2 / (s * 2 + 13) * 200000 for s in spps]
x = np.arange(len(spps))
ax.bar(x - 0.2, com, 0.4, label="COM @ 2 Mbaud, measured (zero loss)")
ax.bar(x + 0.2, usb_good, 0.4, label="USB @ speed=0, goodput (heavy loss)", color="C3", alpha=.7)
ax.plot(x - 0.2, eff, "k_", ms=25, mew=2, label="theory: 200,000 x payload/(payload+13)")
ax.set_xticks(x, [str(s) for s in spps]); ax.set_xlabel("samples per packet (int16)"); ax.set_ylabel("payload bytes/s")
ax.set_title("Mission 1: packet size vs throughput"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
fig.savefig(f"{OUT}/m1_spp.png", dpi=130); plt.close(fig)

# Mission 1: real-time table as a grid
rt = r["realtime"]
rows = ["COM_115200", "COM_921600", "COM_2000000", "USB_native"]
cols = ["16k_f32", "16k_i16", "16k_i8", "8k_i16", "8k_i8"]
G = np.array([[1 if rt[f"{a}_{b}"]["keeps_up"] else 0 for b in cols] for a in rows])
fig, ax = plt.subplots(figsize=(8.5, 3), layout="constrained")
ax.imshow(G, cmap="RdYlGn", vmin=-0.3, vmax=1.3)
for i, a in enumerate(rows):
    for j, b in enumerate(cols):
        ms = rt[f"{a}_{b}"]["board_ms_for_4s"]
        ax.text(j, i, f"{'yes' if G[i, j] else 'NO'}\n{ms / 1000:.1f} s", ha="center", va="center", fontsize=7)
ax.set_xticks(range(len(cols)), [c.replace("_", " ") for c in cols], fontsize=8); ax.set_yticks(range(len(rows)), [a.replace("_", " ") for a in rows], fontsize=8)
ax.set_title("Can the port carry it at speed=1? (seconds to receive 4 s of audio)", fontsize=10)
fig.savefig(f"{OUT}/m1_realtime.png", dpi=130); plt.close(fig)

# Mission 2: where can the recording live?
lim = J("outputs/mission2/limits.json")
fig, ax = plt.subplots(figsize=(7.5, 3), layout="constrained")
places = [("SRAM (largest block)", lim["sram"]["largest_block"]), ("PSRAM (largest block)", lim["psram"]["largest_block"]),
          ("Flash LittleFS, default 4 MB scheme", 1441792), ("Flash LittleFS, our partitions.csv", 13500416)]
ax.barh([p[0] for p in places], [p[1] / 1e6 for p in places], color=["C7", "C0", "C7", "C2"])
for need, lab, y in [(4.608, "144 clips 16k i16\n4.61 MB", 0.5), (2.304, "16k i8\n2.30 MB", 1.5), (9.216, "16k f32\n9.22 MB", 0.5)]:
    ax.axvline(need, ls="--", lw=1, color="k"); ax.text(need + 0.1, y, lab, fontsize=7, ha="left", va="center")
ax.set_xlabel("MB"); ax.set_title("Mission 2: room for the recording", pad=14)
fig.savefig(f"{OUT}/m2_storage.png", dpi=130); plt.close(fig)

# Mission 3: variants
v = J("outputs/mission3/variants.json")
fig, ax = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
names = list(v)
ax[0].bar(names, [v[n]["compute_us_mean"] / 1000 for n in names], label="compute (ms)")
ax[0].plot(names, [v[n]["budget_us"] / 1000 for n in names], "r_", ms=30, mew=2, label="budget = hop (ms)")
ax[0].set_ylabel("ms per frame"); ax[0].set_ylim(0, 25); ax[0].legend(fontsize=7, loc="upper center", ncol=2); ax[0].tick_params(axis="x", labelsize=7)
ax[1].bar(names, [v[n]["bytes_back_per_s"] for n in names], color="C1")
ax[1].set_ylabel("bytes/s sent back"); ax[1].tick_params(axis="x", labelsize=7)
fig.suptitle("Mission 3: window/hop and log-mel vs MFCC (board, USB port)")
fig.savefig(f"{OUT}/m3_variants.png", dpi=130); plt.close(fig)

# Mission 5: classifier accuracy
m5 = J("outputs/mission5/results_board.json")
names = [k for k in m5 if k != "source"]
fig, ax = plt.subplots(figsize=(7.5, 3), layout="constrained")
xl = np.arange(len(names))
ax.bar(xl - 0.2, [m5[n]["classifier"]["acc_test_laptop"] * 100 for n in names], 0.4, label="test on laptop features")
ax.bar(xl + 0.2, [m5[n]["classifier"]["acc_test_board"] * 100 for n in names], 0.4, label="test on board features")
ax.axhline(100 / 6, ls=":", color="k"); ax.text(len(names) - 0.6, 18, "chance 16.7%", fontsize=7)
ax.set_xticks(xl, names, fontsize=8); ax.set_ylabel("accuracy (%)"); ax.legend(fontsize=7)
ax.set_title("Mission 5: nearest centroid trained on laptop features (48 test clips)")
fig.savefig(f"{OUT}/m5_accuracy.png", dpi=130); plt.close(fig)

# Overview: the data path
fig, ax = plt.subplots(figsize=(10, 3.3), layout="constrained"); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.3)
boxes = [(0.1, "team_audio.py\n48 kHz room +\nwords"), (1.6, "anti-alias filter\n+ decimate\n(16 kHz)"),
         (3.1, "quantise int16\nS = 1.0\n+ pack"), (4.6, "frames A5 5A\nseq | len | CRC32\n320 samples"),
         (6.1, "ESP32-S3: check CRC\n+ seq, store PSRAM\n-> SAVE flash"), (7.9, "features.h\nHann, FFT 512,\n40 mel, log")]
for x0, t in boxes:
    ax.add_patch(FancyBboxPatch((x0, 1.4), 1.35 if x0 < 6 else 1.65, 1.3, boxstyle="round,pad=0.05", fc="#e8f1f8", ec="#2a5d8a"))
    ax.text(x0 + (0.68 if x0 < 6 else 0.83), 2.05, t, ha="center", va="center", fontsize=7.5)
for a, b in [(1.45, 1.6), (2.95, 3.1), (4.45, 4.6), (5.95, 6.1), (7.75, 7.9)]:
    ax.add_patch(FancyArrowPatch((a, 2.05), (b, 2.05), arrowstyle="->", mutation_scale=12))
ax.text(5.2, 1.05, "laptop -> board: COM (CH343 UART bridge, micro-USB) or USB (native CDC, USB-C)", fontsize=7.5, ha="center")
ax.add_patch(FancyArrowPatch((8.7, 1.35), (2.0, 0.55), arrowstyle="->", mutation_scale=12, connectionstyle="arc3,rad=-0.15", color="C1"))
ax.text(5.5, 0.15, "board -> laptop: B5 5B 'F' frames (first_sample, compute_us, 40 x float32) -> label, dataset, compare with NumPy",
        fontsize=7.5, ha="center", color="C1")
ax.text(0.1, 3.05, "The doorbell's ears: the whole data path", fontsize=11, weight="bold")
fig.savefig(f"{OUT}/overview_data_path.png", dpi=130); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
