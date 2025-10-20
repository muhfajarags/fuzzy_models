# fuzzy_models

Comprehensive fuzzy clustering algorithms toolkit featuring multiple state-of-the-art clustering methods with a unified API.

## Features
- **PFCM** (Possibilistic Fuzzy C-Means)
- **EKM** (Equilibrium K-Means) with MiniBatch variant
- **FCM** (Fuzzy C-Means)
- **PCM** (Possibilistic C-Means)
- **MEFC** (Modified Exponential Fuzzy Clustering)
- **csiFCM** (Cluster Size Independent Fuzzy C-Means)
- **C_PCM** (Constrained Possibilistic C-Means)
- **siibFCM** (Size Independent Imbalanced Fuzzy C-Means)
- **FWPCM** (Fuzzy Weighted Possibilistic C-Means)
- **iFCM** (Imbalanced Fuzzy C-Means)
- **EM_iFCM** (Expectation-Maximization Imbalanced Fuzzy C-Means)
- **vFCM** (Variational Fuzzy C-Means)

## Requirements
- Python >= 3.9
- Runtime dependencies:
  - numpy >= 1.21
  - scikit-learn >= 1.1
- Optional acceleration extra:
  - numba >= 0.57 (install via the `accel` extra)

## Installation
Install from PyPI (distribution name `fuzzy_models`):

```bash
pip install fuzzy_models
```

With optional acceleration extras:

```bash
pip install "fuzzy_models[accel]"
```

## Quickstart
Import from the `fuzzy_models` namespace and use either the functional or class-based APIs.

```python
import numpy as np
from sklearn.datasets import make_blobs
from fuzzy_models import pfcm, EKM

X, _ = make_blobs(n_samples=300, centers=3, cluster_std=1.5, random_state=42)

# Functional API (PFCM)
centers, membership, typicality, objective = pfcm(X, c=3, expo=2, max_iter=100)

# Class API (EKM)
model = EKM(n_clusters=3, random_state=42).fit(X)
labels = model.labels_
```

For a more comprehensive demonstration covering all algorithms, see `example.py`.

## Public API
The following symbols are available at the top level of the `fuzzy_models` package:

```python
from fuzzy_models import (
    pfcm, EKM, MiniBatchEKM, FCM, PCM, MEFC,
    csiFCM, C_PCM, siibFCM, FWPCM, iFCM, EM_iFCM, vFCM,
)
```

## Project Links
- Homepage: https://github.com/muhfajarags/fuzzy_models
- Repository: https://github.com/muhfajarags/fuzzy_models
- Issues: https://github.com/muhfajarags/fuzzy_models/issues

## License
MIT License. See `LICENSE` for details.

