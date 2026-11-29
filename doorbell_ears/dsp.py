"""
dsp.py -- Team 28's laptop-side signal processing for Module 2.

Everything the laptop needs to do to the audio, in one place:
    quantise / dequantise   float  -> int16/int8 codes, and back       (README section 5)
    pack / unpack           numbers -> little-endian bytes for the wire
    sqnr_db                 how much quantisation noise we added
    spectrum_db             a one-sided spectrum in dB (Mission 2 aliasing plots)
    mel_filterbank          the same HTK triangles the board builds in features.h
    features                frame -> Hann -> |FFT|^2/nfft -> mel -> 10*log10 (-> DCT)

The board must reproduce `features()` to within 0.05 dB, so every choice here
mirrors features.h line by line (see the comments marked "board:").
"""
import numpy as np

FMT_BITS = {"i16": 16, "i8": 8}
FMT_DTYPE = {"f32": "<f4", "i16": "<i2", "i8": "i1"}
FMT_BYTES = {"f32": 4, "i16": 2, "i8": 1}


# ------------------------------------------------------------------ quantisation
def qmax(fmt: str) -> int:
    """Largest positive code: 32767 for int16, 127 for int8."""
    return 2 ** (FMT_BITS[fmt] - 1) - 1


def quantise(x: np.ndarray, fmt: str, S: float = 1.0) -> np.ndarray:
    """Map floats in [-S, S] to integer codes. Anything beyond +-S is clipped.

    q = clip(round(x / S * qmax), -2**(b-1), qmax)
    A smaller S uses more of the codes for quiet sounds (less noise) but clips loud ones.
    """
    if fmt == "f32":
        return np.asarray(x, dtype=np.float32)
    b = FMT_BITS[fmt]
    q = np.round(np.asarray(x, dtype=np.float64) / S * qmax(fmt))
    return np.clip(q, -(2 ** (b - 1)), 2 ** (b - 1) - 1).astype(FMT_DTYPE[fmt])


def dequantise(q: np.ndarray, fmt: str, S: float = 1.0) -> np.ndarray:
    """Codes back to floats: xhat = q * S / qmax.

    board: x = q * qmaxInv * scale, all in float32. We do the same in float32 so the
    laptop and the board start from bit-identical samples.
    """
    if fmt == "f32":
        return np.asarray(q, dtype=np.float32)
    inv = np.float32(1.0) / np.float32(qmax(fmt))
    return (q.astype(np.float32) * inv) * np.float32(S)


def pack(q: np.ndarray, fmt: str) -> bytes:
    """Codes -> little-endian bytes, exactly as the board expects them."""
    return np.asarray(q).astype(FMT_DTYPE[fmt]).tobytes()


def unpack(buf: bytes, fmt: str) -> np.ndarray:
    """Bytes (e.g. from dump()) -> codes. The inverse of pack()."""
    return np.frombuffer(buf, dtype=FMT_DTYPE[fmt]).copy()


def sqnr_db(x: np.ndarray, xhat: np.ndarray) -> float:
    """Signal-to-quantisation-noise ratio: 10*log10(signal power / error power)."""
    x = np.asarray(x, np.float64)
    e = x - np.asarray(xhat, np.float64)
    pe = np.mean(e ** 2)
    return float("inf") if pe == 0 else float(10 * np.log10(np.mean(x ** 2) / pe))


# ------------------------------------------------------------------ spectra
def spectrum_db(x: np.ndarray, fs: int):
    """One-sided magnitude spectrum in dB (Hann window so tones don't smear)."""
    x = np.asarray(x, np.float64)
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    mag = np.abs(X) / (w.sum() / 2)          # a full-scale sine reads ~0 dB
    return np.fft.rfftfreq(len(x), 1 / fs), 20 * np.log10(np.maximum(mag, 1e-12))


def alias_frequency(f: float, fs: float) -> float:
    """Where a tone at f shows up after sampling at fs: its distance to the nearest multiple of fs."""
    return abs(f - fs * round(f / fs))


# ------------------------------------------------------------------ log-mel features
def hz2mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, np.float64) / 700.0)


def mel2hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, np.float64) / 2595.0) - 1.0)


def mel_filterbank(fs: int, nfft: int, mels: int, fmin: float = 20.0) -> np.ndarray:
    """(mels, nfft/2+1) matrix of triangles, edges evenly spaced in mel from fmin to fs/2.

    board: the triangle includes its centre on the rising side (lo < f <= ce) and
    excludes both feet. Matching this exactly matters only for bins that land on an edge.
    """
    nb = nfft // 2 + 1
    edge = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fs / 2.0), mels + 2))
    f = np.arange(nb) * fs / nfft
    W = np.zeros((mels, nb))
    for m in range(mels):
        lo, ce, hi = edge[m], edge[m + 1], edge[m + 2]
        up = (f > lo) & (f <= ce)
        dn = (f > ce) & (f < hi)
        W[m, up] = (f[up] - lo) / (ce - lo)
        W[m, dn] = (hi - f[dn]) / (hi - ce)
    return W


def dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """Orthonormal DCT-II, first n_out rows (same as scipy.fft.dct(type=2, norm='ortho'))."""
    q = np.arange(n_out)[:, None]
    m = np.arange(n_in)[None, :]
    D = np.cos(np.pi * q * (2 * m + 1) / (2.0 * n_in))
    D *= np.sqrt(2.0 / n_in)
    D[0] *= np.sqrt(0.5)
    return D


def n_frames(n_samples: int, win: int, hop: int) -> int:
    """Whole frames only: frame k covers samples k*hop .. k*hop+win-1."""
    return 0 if n_samples < win else 1 + (n_samples - win) // hop


def features(x, fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0, return_first=False):
    """The feature recipe (README section 5). Returns (frames, mels) or (frames, mfcc).

    x is a 1-D array of samples. To compare with the board, pass the SAME dequantised
    samples the board sees (dequantise(quantise(x))), not the original floats.
    """
    x = np.asarray(x, np.float64)
    if nfft < win or nfft & (nfft - 1):
        raise ValueError("nfft must be a power of 2 and at least win")
    K = n_frames(len(x), win, hop)
    first = np.arange(K) * hop
    idx = first[:, None] + np.arange(win)[None, :]
    frames = x[idx] * np.hanning(win)[None, :]                 # 1-2. frame and window
    P = np.abs(np.fft.rfft(frames, n=nfft, axis=1)) ** 2 / nfft  # 3. power spectrum
    M = P @ mel_filterbank(fs, nfft, mels).T                    # 4. mel bands
    L = 10.0 * np.log10(np.maximum(M, 1e-10))                   # 5. log
    if mfcc:
        L = L @ dct_matrix(mfcc, mels).T                        # 6. MFCC
    return (L, first) if return_first else L


def board_frame_bytes(out_dim: int) -> int:
    """Bytes on the wire for one 'F' frame back: 9 header + 8 (first, us) + 4*dim + 4 CRC."""
    return 9 + 8 + 4 * out_dim + 4


if __name__ == "__main__":
    # quick self-test
    from team_audio import get_clip
    x = get_clip(28, 0, 16000, antialias=True)
    for fmt in ("i16", "i8"):
        q = quantise(x, fmt)
        assert np.array_equal(unpack(pack(q, fmt), fmt), q)
        print(fmt, "SQNR %.1f dB" % sqnr_db(x, dequantise(q, fmt)))
    F = features(x)
    print("features", F.shape, "range %.1f .. %.1f dB" % (F.min(), F.max()))
    try:
        import scipy.fft
        D = dct_matrix(13, 40)
        v = np.random.default_rng(0).standard_normal(40)
        assert np.allclose(D @ v, scipy.fft.dct(v, type=2, norm="ortho")[:13])
        print("DCT matches scipy")
    except ImportError:
        pass
