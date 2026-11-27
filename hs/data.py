"""Read the CirCor DigiScope training set.

Each patient has a <id>.txt file: the first line is "id n_recordings
sample_rate", then one line per recording (location, .hea, .wav, .tsv),
then "#Key: value" lines with the labels. A location can be recorded more
than once (MV_1, MV_2), and some patients have a Phc recording taken at
another spot.

The .tsv files mark heart sound segments: start s, end s, label
(0 unannotated, 1 S1, 2 systole, 3 S2, 4 diastole).
"""

import os

import numpy as np
import soundfile as sf

ROOT = "data/circor/training_data"


def read_patient(txt):
    with open(txt) as f:
        lines = [l.strip() for l in f if l.strip()]
    pid, n, rate = lines[0].split()
    d = os.path.dirname(txt)
    recs = []
    for l in lines[1:1 + int(n)]:
        loc, _, wav, tsv = l.split()
        recs.append({"location": loc, "wav": os.path.join(d, wav), "tsv": os.path.join(d, tsv)})
    tags = {}
    for l in lines[1 + int(n):]:
        k, _, v = l.lstrip("#").partition(":")
        tags[k.strip()] = v.strip()
    murmur_locs = tags.get("Murmur locations", "nan")
    return {
        "id": pid,
        "rate": int(rate),
        "recordings": recs,
        "murmur": tags["Murmur"],
        "outcome": tags["Outcome"],
        "murmur_locations": [] if murmur_locs == "nan" else murmur_locs.split("+"),
        "age": tags.get("Age", "nan"),
        "sex": tags.get("Sex", "nan"),
        "pregnant": tags.get("Pregnancy status") == "True",
        "height": _num(tags.get("Height")),
        "weight": _num(tags.get("Weight")),
        "campaign": tags.get("Campaign", ""),
    }


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def patients(root=ROOT):
    names = sorted(f for f in os.listdir(root) if f.endswith(".txt"))
    return [read_patient(os.path.join(root, f)) for f in names]


def load_wav(path):
    x, rate = sf.read(path, dtype="float32")
    return x, rate


def load_segments(path):
    """Array of (start_s, end_s, label)."""
    a = np.loadtxt(path, ndmin=2)
    return a[:, 0], a[:, 1], a[:, 2].astype(int)
