"""
board_runs.py -- stream clips to the board with one setting and keep everything that came back.

A "setting" is the whole recipe: sampling rate, filter, format, scale and feature parameters.
Each run is saved to outputs/board_runs/<name>.npz so Missions 4 and 5 can reuse it
without streaming again.
"""
import os
from dataclasses import asdict, dataclass

import numpy as np

from common import all_clips, make_payload, save_json, summary_of

RUNS = "outputs/board_runs"


@dataclass
class Setting:
    name: str
    fs: int = 16000
    antialias: bool = True
    fmt: str = "i16"
    scale: float = 1.0
    win: int = 480
    hop: int = 320
    nfft: int = 512
    mels: int = 40
    mfcc: int = 0


# the settings Mission 5 asks for (+ our baseline). Edit / add your own.
SETTINGS = {
    "16k_i16_S1": Setting("16k_i16_S1"),
    "16k_i8_S1": Setting("16k_i8_S1", fmt="i8"),
    "16k_i8_S075": Setting("16k_i8_S075", fmt="i8", scale=0.75),
    "16k_i8_S05": Setting("16k_i8_S05", fmt="i8", scale=0.5),
    "8k_i16_nofilter": Setting("8k_i16_nofilter", fs=8000, antialias=False, win=240, hop=160, nfft=256),
    "8k_i16_filter": Setting("8k_i16_filter", fs=8000, antialias=True, win=240, hop=160, nfft=256),
}


def run_setting(board, s: Setting, speed=1.0, store="none", spp=320, skip=(), ids=None, tag=""):
    x = all_clips(s.fs, s.antialias, ids=ids)
    payload, xq = make_payload(x, s.fmt, s.scale)
    r = board.stream(payload, fs=s.fs, fmt=s.fmt, scale=s.scale, win=s.win, hop=s.hop, nfft=s.nfft,
                     mels=s.mels, mfcc=s.mfcc, feat=True, store=store, speed=speed,
                     samples_per_packet=spp, skip=tuple(skip))
    name = s.name + (f"_{tag}" if tag else "")
    os.makedirs(RUNS, exist_ok=True)
    np.savez_compressed(f"{RUNS}/{name}.npz", features=r["features"], first_sample=r["first_sample"],
                        frame_numbers=r["frame_numbers"], compute_us=r["compute_us"], lag_s=r["lag_s"])
    meta = dict(setting=asdict(s), speed=speed, spp=spp, skip=list(skip), ids=ids, **summary_of(r))
    save_json(f"{RUNS}/{name}.json", meta)
    return r, meta


def load_run(name):
    import json
    d = dict(np.load(f"{RUNS}/{name}.npz"))
    d["meta"] = json.load(open(f"{RUNS}/{name}.json"))
    return d
