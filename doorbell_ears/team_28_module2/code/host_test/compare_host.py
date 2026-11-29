"""
compare_host.py -- does a features.h (compiled on the laptop) match dsp.features() within 0.05 dB?

    python host_test/compare_host.py            # builds both versions, tests several settings

Runs both the starter (slow DFT) and our version (fast FFT) on the SAME quantised samples
for several clips and settings, and reports the worst difference in dB.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from dsp import dequantise, features, quantise  # noqa: E402
from team_audio import get_clip  # noqa: E402

BUILDS = {"starter": "doorbell_board_starter", "ours": "doorbell_board"}
SETTINGS = [  # (fs, fmt, S, win, hop, nfft, mels, mfcc)
    (16000, "i16", 1.0, 480, 320, 512, 40, 0),
    (16000, "i8", 1.0, 480, 320, 512, 40, 0),
    (16000, "i8", 0.75, 480, 320, 512, 40, 0),
    (16000, "i16", 1.0, 400, 160, 512, 40, 0),
    (16000, "i16", 1.0, 400, 160, 512, 40, 13),
    (8000, "i16", 1.0, 240, 160, 256, 40, 0),
]
CLIPS = [0, 30, 60, 90, 110, 130]   # on, off, stop, go, unknown, silence
TOL = 0.05


def build():
    exe = {}
    for name, inc in BUILDS.items():
        out = os.path.join(HERE, f"feat_{name}")
        subprocess.run(["clang++", "-O2", "-std=c++17", "-I", os.path.join(HERE, "..", inc),
                        os.path.join(HERE, "feat_host.cpp"), "-o", out], check=True)
        exe[name] = out
    return exe


def run(exe, xs, fs, win, hop, nfft, mels, mfcc):
    with tempfile.TemporaryDirectory() as d:
        fi, fo = os.path.join(d, "in.f32"), os.path.join(d, "out.f32")
        xs.astype("<f4").tofile(fi)
        txt = subprocess.run([exe, fi, fo, *map(str, (fs, win, hop, nfft, mels, mfcc))],
                             check=True, capture_output=True, text=True).stdout
        us = float(txt.split("avg_us=")[1])
        return np.fromfile(fo, "<f4").reshape(-1, mfcc or mels), us


def main():
    exe = build()
    ok = True
    for fs, fmt, S, win, hop, nfft, mels, mfcc in SETTINGS:
        x = np.concatenate([get_clip(28, c, fs, antialias=True) for c in CLIPS])
        xs = dequantise(quantise(x, fmt, S), fmt, S)            # the board's exact samples
        ref = features(xs, fs, win, hop, nfft, mels, mfcc)
        line = f"fs={fs:5d} {fmt:3s} S={S:<4} win={win} hop={hop} nfft={nfft} mels={mels} mfcc={mfcc:2d}:"
        for name, e in exe.items():
            got, us = run(e, xs, fs, win, hop, nfft, mels, mfcc)
            err = np.abs(got - ref).max()
            ok &= name != "ours" or err <= TOL
            line += f"  {name}: max|diff|={err:.5f} dB ({us:7.1f} us/frame on laptop)"
        print(line)
    print("PASS: ours within 0.05 dB everywhere" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
