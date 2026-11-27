"""Hand-made features per recording, without the segment files.

The signal is band-passed to 25-800 Hz, then turned into a log mel
spectrogram (32 ms windows, 8 ms hop). Murmurs add energy between and
around the heart sounds, mostly at 100-600 Hz, so besides the plain band
statistics the features look at how much of each band's energy is in its
quiet frames (where a murmur would be) and how regular the beat is.

usage: python -m hs.features data/features.npz
"""

import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt, stft

from hs.data import load_wav, patients

RATE = 4000
N_FFT, HOP, N_MELS = 128, 32, 24


def mel_filters(n_mels=N_MELS, n_fft=N_FFT, rate=RATE, fmin=25, fmax=800):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = hz(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1 / rate)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, c, hi = pts[i:i + 3]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[i] = np.clip(np.minimum(up, down), 0, None)
    return fb


FB = mel_filters()
SOS = butter(4, [25, 800], btype="band", fs=RATE, output="sos")


def logmel(x):
    x = sosfiltfilt(SOS, x)
    x = x / (np.std(x) + 1e-8)
    _, _, z = stft(x, fs=RATE, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None)
    return np.log(FB @ (np.abs(z) ** 2) + 1e-6)  # (mels, frames)


def beat_regularity(env, hop_s=HOP / RATE):
    """Height of the envelope autocorrelation peak for 40-200 beats/min,
    and the rate at that peak."""
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac /= ac[0] + 1e-12
    lo, hi = int(0.3 / hop_s), int(1.5 / hop_s)
    k = lo + int(np.argmax(ac[lo:hi]))
    return ac[k], 60 / (k * hop_s)


def recording_features(x):
    s = logmel(x)
    energy = s.max(axis=0)
    quiet = energy < np.percentile(energy, 40)
    loud = energy > np.percentile(energy, 80)
    f = [
        s.mean(axis=1), s.std(axis=1),
        np.percentile(s, 10, axis=1), np.percentile(s, 90, axis=1),
        s[:, quiet].mean(axis=1) - s[:, loud].mean(axis=1),  # quiet vs loud frames per band
    ]
    flux = np.diff(s, axis=1).clip(0).sum(axis=0)
    reg, bpm = beat_regularity(np.exp(energy - energy.max()))
    extra = [flux.mean(), flux.std(), reg, bpm, len(x) / RATE,
             np.percentile(energy, 90) - np.percentile(energy, 10)]
    return np.concatenate(f + [np.array(extra)])


def main(out):
    ps = patients()
    feats, pid, loc = [], [], []
    for i, p in enumerate(ps):
        for r in p["recordings"]:
            x, rate = load_wav(r["wav"])
            assert rate == RATE
            feats.append(recording_features(x))
            pid.append(p["id"])
            loc.append(r["location"])
        if i % 100 == 0:
            print(i, len(ps), flush=True)
    np.savez(out, X=np.array(feats), pid=np.array(pid), loc=np.array(loc))
    print(out, np.array(feats).shape)


if __name__ == "__main__":
    main(sys.argv[1])
