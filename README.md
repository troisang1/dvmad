# DVM-AD: Discriminant Vector Machine for Anomaly Detection

[![CI](https://github.com/<your-org>/dvmad/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-org>/dvmad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)

Official implementation of **DVM-AD: Discriminant Vector Machine for
Anomaly Detection** (ICML 2026).

DVM-AD is a closed-form, one-class anomaly detector. It augments the
training data with a single artificial reference point, solves a
generalised eigen-problem to extract two-tailed discriminant directions,
and scores test points by their nearest-neighbour distance in the
projected subspace. No gradient descent, no hyper-parameter tuning loop.

The package ships a **PyOD-compatible** `DVMAD` detector that subclasses
[`pyod.models.base.BaseDetector`](https://pyod.readthedocs.io/), so it
drops directly into any PyOD pipeline, benchmark, or ensemble.

---

## Install

```bash
pip install dvmad
```

Or from source:

```bash
git clone https://github.com/<your-org>/dvmad.git
cd dvmad
pip install -e .
```

Optional FAISS acceleration for fast exact NN search at predict time:

```bash
pip install "dvmad[faiss]"
```

---

## Quickstart (PyOD-style API)

```python
import numpy as np
from dvmad import DVMAD

X_train = np.random.randn(500, 10)
X_test  = np.random.randn(100, 10)

clf = DVMAD(contamination=0.1).fit(X_train)

scores = clf.decision_function(X_test)   # higher = more anomalous
labels = clf.predict(X_test)             # 0 = inlier, 1 = outlier

# Standard PyOD attributes
clf.decision_scores_   # training scores
clf.threshold_         # threshold derived from contamination
clf.labels_            # training labels
```

`DVMAD` honours the full PyOD `BaseDetector` contract, so any code that
takes a PyOD detector accepts it:

```python
from pyod.models.iforest import IForest
from dvmad import DVMAD

for clf in [DVMAD(), IForest()]:
    clf.fit(X_train)
    print(clf.decision_function(X_test))
```

A side-by-side benchmark example is in
[`examples/pyod_benchmark.py`](examples/pyod_benchmark.py).

---

## NumPy-only API

If you do not want a PyOD dependency, use `DVMADCore` directly:

```python
from dvmad.core import DVMADCore

clf = DVMADCore(mode="both", eps=0.1, artificial_mode="max").fit(X_train)
scores = clf.predict(X_test)
```

---

## Hyper-parameters

| Name              | Default | Description |
|-------------------|---------|-------------|
| `contamination`   | `0.1`   | Expected outlier rate; sets `threshold_` (PyOD only). |
| `mode`            | `"both"`| Tail of eigenvalues to keep: `"min"`, `"max"`, `"both"`. |
| `eps`             | `0.1`   | Tail width in `(0, 0.5)`. Keep eigenvalues `< eps` or `> 1 - eps`. |
| `artificial_mode` | `"max"` | Reference-point construction: `"max"`, `"min"`, `"farthest"`. |
| `use_faiss`       | `True`  | Use FAISS at predict time when available. |
| `chunk_size`      | `4096`  | Row chunk for the NumPy NN fallback. |

Defaults match the values used in the ICML 2026 paper.

---

## Reproducing the paper

This release contains the model only. Pipelines that reproduce the
**47-tabular**, **10 NLP/CV**, and **synthetic** experiments from the
paper (data prep, baselines, ranking, figures) are available in the
companion repository:

> `https://github.com/<your-org>/dvmad-experiments`

Brief reproduction outline (see that repo's README for full instructions):

1. Place datasets under `Data/Classical/`, `Data/NLP_by_BERT/`,
   `Data/CV_by_ResNet18/`.
2. Run the per-domain DVM-AD + baseline scripts.
3. Aggregate, rank, and render tables / figures.

---

## Tests

```bash
pip install -e ".[test]"
pytest -q
```

---

## Citation

```bibtex
@inproceedings{dvmad2026,
  title     = {DVM-AD: Discriminant Vector Machine for Anomaly Detection},
  author    = {DVM-AD Authors},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

See also [`CITATION.cff`](CITATION.cff).

---

## License

MIT — see [`LICENSE`](LICENSE).
