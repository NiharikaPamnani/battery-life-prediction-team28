"""
common.py -- small helpers shared by the mission scripts (Team 28).

    all_clips(fs, antialias)        -> one long float32 array of all 144 clips, in clip_list order
    make_payload(x, fmt, S)         -> (bytes for the wire, the dequantised samples the board will see)
    open_board(port, baud)          -> Board, with a friendly error if the port is wrong
    save_json(path, obj)            -> writes numpy-safe JSON
    label_frames(first, fs, win)    -> clip id, label and "straddles two clips" flag for every frame
"""
import json
import os

import numpy as np

from board_link import Board
from dsp import dequantise, pack, quantise
from team_audio import CLASSES, clip_list, get_clip

TEAM = 28
CLIPS = clip_list(TEAM)                     # [(clip_id, label), ...] 144 entries, 1 s each


def all_clips(fs=16000, antialias=True, ids=None):
    ids = [c for c, _ in CLIPS] if ids is None else ids
    return np.concatenate([get_clip(TEAM, c, fs, antialias=antialias) for c in ids]).astype(np.float32)


def make_payload(x, fmt="i16", S=1.0):
    q = quantise(x, fmt, S)
    return pack(q, fmt), dequantise(q, fmt, S)


def open_board(port, baud=921600, timeout=5.0):
    try:
        b = Board(port, baud=baud, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"cannot open {port}: {e}\n(run: python board_link.py ports)")
    if not b.ping():
        raise SystemExit(f"{port} opened but the board did not answer PING (baud? sketch flashed? press RST)")
    return b


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=2)


def summary_of(r):
    """The scalar parts of a stream() result (drop the big arrays)."""
    keep = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
    if len(r.get("compute_us", [])):
        keep["compute_us_mean"] = float(np.mean(r["compute_us"]))
        keep["compute_us_max"] = int(np.max(r["compute_us"]))
    if len(r.get("lag_s", [])):
        keep["lag_s_median"] = float(np.median(r["lag_s"]))
        keep["lag_s_max"] = float(np.max(r["lag_s"]))
        keep["lag_s_last"] = float(r["lag_s"][-1])
    return keep


def label_frames(first_sample, fs, win, ids=None):
    """Label each frame by the clip its samples come from.

    Clip i occupies samples i*fs .. (i+1)*fs-1 of the stream. A frame covering samples
    first .. first+win-1 'straddles' when those two ends fall in different clips. We keep
    straddling frames in the dataset but flag them, and give them the label of the clip
    holding the majority of their samples; training code should drop them (mixed audio).
    """
    ids = [c for c, _ in CLIPS] if ids is None else list(ids)
    first = np.asarray(first_sample, np.int64)
    a, b = first // fs, (first + win - 1) // fs
    straddle = a != b
    majority = np.where((first + win // 2) // fs > a, b, a)         # clip containing the middle sample
    pos = np.clip(majority, 0, len(ids) - 1)
    clip_id = np.array(ids)[pos]
    lab = {c: l for c, l in CLIPS}
    label = np.array([lab[c] for c in clip_id])
    label_idx = np.array([CLASSES.index(l) for l in label])
    return clip_id, label, label_idx, straddle
