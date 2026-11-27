"""A small CNN on log mel windows, trained per recording.

Recording labels:
- present: the patient has a murmur and it was heard at this location
- absent: the patient has no murmur
- unknown: the patient's murmur label is Unknown (poor recordings)
Recordings of murmur patients at locations where it was not heard are
left out of training, since a faint murmur may still be there.

A recording's probabilities are the mean over 4 s windows (2 s hop). A
patient gets p(present) = max over recordings and p(unknown) = mean. The
patient is called Present if p(present) > a, else Unknown if p(unknown) >
b, else Absent. a and b are chosen on validation patients held out from
the training part of each fold (a fifth of it), never on the test fold.
Scored with the same patient folds as hs.baseline.

usage: python -m hs.cnn results/cnn.json [seeds] [epochs]
"""

import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import StratifiedKFold

from hs.cv import folds
from hs.data import load_wav, patients
from hs.features import logmel, HOP, RATE
from hs.metrics import murmur_score

WIN = int(4 * RATE / HOP)      # frames per window
STEP = WIN // 2
PRESENT, UNKNOWN, ABSENT = 0, 1, 2
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def rec_label(p, loc):
    if p["murmur"] == "Absent":
        return ABSENT
    if p["murmur"] == "Unknown":
        return UNKNOWN
    return PRESENT if loc in p["murmur_locations"] else -1


def load_all(ps):
    """Log mel per recording (normalised per band over the recording)."""
    out = []
    for i, p in enumerate(ps):
        for r in p["recordings"]:
            x, _ = load_wav(r["wav"])
            s = logmel(x).astype(np.float32)
            s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-5)
            if s.shape[1] < WIN:
                s = np.pad(s, ((0, 0), (0, WIN - s.shape[1])), mode="wrap")
            out.append((i, r["location"].split("_")[0], s))
    return out


class Net(nn.Module):
    def __init__(self, n_mels, n_out=3):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), nn.Dropout(0.3))
        self.head = nn.Linear(64 * 2, n_out)

    def forward(self, x):            # x: (batch, mels, frames)
        h = self.f(x[:, None])
        h = h.mean(2)                # over frequency
        h = torch.cat([h.mean(2), h.amax(2)], 1)
        return self.head(h)


def windows(s):
    starts = range(0, s.shape[1] - WIN + 1, STEP)
    return np.stack([s[:, a:a + WIN] for a in starts])


def train(recs, labels, epochs, seed, batch=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(recs[0].shape[0]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(recs) * 4 // batch + 1))
    counts = np.bincount(labels, minlength=3)
    # balance classes by sampling, then weight by the score weights
    pw = 1 / counts[labels]
    pw /= pw.sum()
    loss_fn = nn.CrossEntropyLoss()
    net.train()
    for _ in range(epochs):
        idx = rng.choice(len(recs), size=len(recs) * 4, p=pw)
        for a in range(0, len(idx), batch):
            xb, yb = [], []
            for k in idx[a:a + batch]:
                s = recs[k]
                o = rng.integers(0, s.shape[1] - WIN + 1)
                w = s[:, o:o + WIN].copy()
                w *= rng.uniform(0.8, 1.2)
                w += rng.normal(0, 0.1, w.shape).astype(np.float32)
                xb.append(w)
                yb.append(labels[k])
            xb = torch.from_numpy(np.stack(xb)).to(DEV)
            yb = torch.tensor(yb, device=DEV)
            opt.zero_grad()
            loss_fn(net(xb), yb).backward()
            opt.step()
            sched.step()
    return net


@torch.no_grad()
def predict(net, recs):
    net.eval()
    out = []
    for s in recs:
        w = torch.from_numpy(windows(s)).to(DEV)
        out.append(torch.softmax(net(w), 1).mean(0).cpu().numpy())
    return np.array(out)


def patient_probs_some(rec_prob, rec_pat, which, n):
    p = np.zeros((n, 3))
    for i in which:
        r = rec_prob[rec_pat == i]
        p[i, PRESENT] = r[:, PRESENT].max()
        p[i, UNKNOWN] = r[:, UNKNOWN].mean()
    p[which, ABSENT] = np.clip(1 - p[which, PRESENT] - p[which, UNKNOWN], 0, None)
    return p


GRID = np.linspace(0.05, 0.95, 37)


def pick(pp, a, b):
    return ["Present" if p[PRESENT] > a else "Unknown" if p[UNKNOWN] > b else "Absent" for p in pp]


def tune(pp, y):
    best = max((murmur_score(y, pick(pp, a, b)), a, b) for a in GRID for b in GRID)
    return best[1], best[2]


def split_val(ps, tr, seed):
    strata = [ps[i]["murmur"] + "/" + ps[i]["outcome"] for i in tr]
    a, b = next(StratifiedKFold(5, shuffle=True, random_state=100 + seed).split(tr, strata))
    return tr[a], tr[b]


def main(out, seeds=1, epochs=30):
    ps = patients()
    t0 = time.time()
    data = load_all(ps)
    print(f"loaded {len(data)} recordings in {time.time() - t0:.0f} s", flush=True)
    rec_pat = np.array([d[0] for d in data])
    labels = np.array([rec_label(ps[d[0]], d[1]) for d in data])
    ym = [p["murmur"] for p in ps]
    scores, probs, thresholds = [], [], []
    for seed in range(int(seeds)):
        pp = np.zeros((len(ps), 3))
        picks = np.empty(len(ps), object)
        for f, (tr, te) in enumerate(folds(ps, seed=seed)):
            fit, val = split_val(ps, tr, seed * 10 + f)
            fits = set(fit)
            ri = [k for k in range(len(data)) if rec_pat[k] in fits and labels[k] >= 0]
            net = train([data[k][2] for k in ri], labels[ri], int(epochs), seed * 10 + f)
            ev = np.concatenate([val, te])
            evs = set(ev)
            rj = np.array([k for k in range(len(data)) if rec_pat[k] in evs])
            full = np.zeros((len(data), 3))
            full[rj] = predict(net, [data[k][2] for k in rj])
            pat = patient_probs_some(full, rec_pat, ev, len(ps))
            a, b = tune(pat[val], [ym[i] for i in val])
            pp[te] = pat[te]
            picks[te] = pick(pat[te], a, b)
            thresholds.append([float(a), float(b)])
            print(f"seed {seed} fold {f}: a={a:.2f} b={b:.2f}, {time.time() - t0:.0f} s", flush=True)
        scores.append(murmur_score(ym, list(picks)))
        probs.append(pp.tolist())
        print(f"seed {seed}: murmur score {scores[-1]:.3f}", flush=True)
    print(f"murmur score {np.mean(scores):.3f} +- {np.std(scores):.3f} over {len(scores)} seeds")
    json.dump({"scores": scores, "epochs": int(epochs), "thresholds": thresholds,
               "ids": [p["id"] for p in ps],
               "probs": probs}, open(out, "w"))


if __name__ == "__main__":
    main(*sys.argv[1:])
