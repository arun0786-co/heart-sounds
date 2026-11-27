# heart-sounds

Murmur screening from heart sound recordings of children, on the public CirCor DigiScope dataset (PhysioNet). The task and the scores are the ones from the George B. Moody PhysioNet Challenge 2022.

## Data

CirCor DigiScope Phonocardiogram Dataset 1.0.3, open access (ODC-By 1.0): https://physionet.org/content/circor-heart-sound/1.0.3/

- 942 patients, 3,163 recordings at 4 kHz, 6.6 to 62 s each (median 29 s), from up to 4 spots on the chest (AV, PV, TV, MV).
- Murmur label per patient: Present 179, Absent 695, Unknown 68. For murmur patients, the spots where it was heard are listed.
- Outcome label per patient after a cardiologist's exam: Abnormal 456, Normal 486.

The challenge's hidden validation and test sets were never released, so every number here is 5-fold cross-validation on the 942 public patients. All recordings of a patient stay in one fold. The segment files (.tsv, marking S1, systole, S2 and diastole) were not given for the hidden data either, so nothing here uses them.

## Scores

- Murmur: weighted accuracy, where a correct Present counts 5, a correct Unknown 3 and a correct Absent 1 (higher is better).
- Outcome: mean cost per patient of screening, expert referral, treatment and missed cases (lower is better).

Formulas: https://moody-challenge.physionet.org/2022/ (`hs/metrics.py`).

## Results

| murmur | weighted accuracy |
|---|---:|
| everyone Present | 0.499 |
| everyone Absent | 0.387 |
| gradient boosting on hand-made features | 0.619 ± 0.007 (5 seeds) |
| CNN on log mel windows | **0.801 ± 0.005** (3 seeds) |

For seed 0 the CNN finds 152 of the 179 murmur patients (85%) and wrongly flags 42 of the 695 without one (6%).

For reference, the top 5 teams of the 2022 challenge scored 0.780 to 0.767 on the hidden test set, and 0.804 to 0.836 on the training set (official tables at https://moody-challenge.physionet.org/2022/results/). Cross-validation on public data is not the hidden test, so these are not on the same footing.

| outcome | cost |
|---|---:|
| everyone Abnormal | 14,851 |
| everyone Normal | 24,239 |
| gradient boosting | 11,493 ± 165 |

The outcome task has no CNN result yet.

## How the CNN works

- Each recording is band-passed to 25-800 Hz and turned into a log mel spectrogram (24 bands, 32 ms windows, 8 ms hop).
- Training uses random 4 s crops. A recording is labelled present only if the patient's murmur was heard at that spot; recordings at the other spots of murmur patients are left out of training.
- At test time a recording's probabilities are the mean over 4 s windows. A patient's p(present) is the maximum over their recordings and p(unknown) is the mean.
- A patient is called Present if p(present) > a, else Unknown if p(unknown) > b, else Absent. a and b are chosen on a fifth of each training fold that is held out from training, never on the test fold.

## What did not work

The first CNN weighted the classes three times over: balanced sampling, 5/3/1 weights in the loss and a 5/3/1 weighted pick. It found 175 of 179 murmurs but flagged 405 of 695 healthy patients, scoring 0.647 (1 seed). Its ranking was already good (AUC 0.956 for Present against the rest), so the fix was the threshold, not the network.

The chosen thresholds vary a lot between folds (a from 0.25 to 0.70) because each validation part holds only about 29 murmur patients.

## Run

```
uv sync
curl -L -o data/circor.zip https://physionet-open.s3.amazonaws.com/circor-heart-sound/circor-heart-sound-1.0.3.zip
unzip data/circor.zip -d data && mv data/the-circor-digiscope-phonocardiogram-dataset-1.0.3 data/circor
uv run python -m hs.features data/features.npz
uv run python -m hs.baseline data/features.npz 5
uv run python -m hs.cnn results/cnn.json 3 30      # about 11 min per seed on an M4 Pro (mps)
uv run pytest
```
