# TopoGeoML

[![Version](https://img.shields.io/badge/version-0.0.11--beta-grey)](CHANGELOG.md)

## 1. What this is and what problem it solves

TopoGeoML 0.0.11 is beta scientific software. This version distributes the post-0.0.8 differentiable cubical persistence and essential-H1 tie corrections; public APIs can change before 1.0. This corrective patch preserves the autograd path when a topology loss is exactly zero (PR #128). It does not change the empirical research conclusions.

TopoGeoML is a Python library for using topology in machine learning. It turns point clouds into fixed-length features for scikit-learn, constructs simplicial and Hodge operators, and provides experimental topology losses for PyTorch. The repository also contains a separate graph-classification research record. These are different deliverables: a working library does not imply a positive research result.

**Research authorship:** Santiago Maniches (ORCID [0009-0005-6480-1987](https://orcid.org/0009-0005-6480-1987)) is the sole scientific author of the research contributions and directs this project's development and publication. AI-assisted tools have supported coding, tests, documentation, and internal review; they do not constitute additional scientific authorship or external validation. The upstream libraries and established methods are credited below.

## 2. Why existing approaches fall short

A persistence engine returns birth–death intervals, not a fitted feature transformer, a training loss, or an auditable experiment. Connecting these pieces by hand risks mixing training and evaluation data or assigning gradients to the wrong critical edges. TopoGeoML supplies those connections; it does not replace the underlying numerical libraries.

## 3. What is genuinely new and what is inherited

The repository-specific work is the assembly of train-fitted feature calibration, typed diagram provenance, optional PyTorch critical-value routing, simplicial operators, and evidence-oriented experiment runners. Vietoris–Rips persistent homology comes from `ripser`; the optional cubical and tied-generator computations use `GUDHI` (Geometry Understanding in Higher Dimensions); classical numerical and model interfaces come from NumPy, SciPy, scikit-learn, NetworkX, and PyTorch. Persistence images, Betti curves, and Hodge Laplacians are established methods. The code and test record do not establish a new topology theorem or superiority over competing toolkits. To cite this release, use `CITATION.cff` with `version = {0.0.11}`.

## 4. Quickstart

Use Python **3.11 or 3.12**, Git, an internet connection for installation, and a **Portable Operating System Interface (POSIX) shell** (Linux/macOS). Run these commands exactly, starting outside the repository:

~~~bash
git clone https://github.com/smaniches/TopoGeoML.git
cd TopoGeoML
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/circles_vs_lines.py
~~~

A successful run prints `Building synthetic dataset`, cross-validation and training scores, and a `Fit provenance` block. Those scores are observations from your run, not guaranteed benchmark targets. This installs the current checkout, which can differ from the most recently published package version. Windows commands and the smaller direct application programming interface (API) example are in [Usage](docs/USAGE.md).

### Optional algebraic features for planar point clouds (unreleased)

`AlgebraicRelationFeatures` is a separate, experimental extractor for points in
a common `[-1, 1]²` box. It implements the empirical polynomial-relation count
signature introduced as dAGP by Edisy Kin Wai Chan and Andersen Ang
([arXiv:2611.26986, §2](https://arxiv.org/html/2611.26986#S2)).
The TopoGeoML API name identifies this implementation, not a new method.

```python
import numpy as np
from topogeoml import AlgebraicRelationFeatures

t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
u = np.column_stack((np.cos(t), np.sin(t)))
circle = 0.55 * u
quartic = 0.55 * np.sign(u) * np.sqrt(np.abs(u))
features = AlgebraicRelationFeatures().fit_transform([circle, quartic])
print(features.shape)  # (2, 174)
```

The default grid uses degrees 1–6 and 29 squared RMS tolerances from
`1e-8` to `1e-1`. No coordinates are silently scaled or clipped.
If you need scaling, choose a common physical box or estimate it on training
data only. Small samples may produce null directions from rank deficiency;
counts near a threshold are sensitive to numerical error. These are
algebraic features, not homology features, and they do not alter the
topology pipeline or imply that combining the two improves prediction.

## 5. Where it breaks

Vietoris–Rips complexes can become expensive for large point clouds; topology summaries discard information; and feature calibration must be learned only on training data. The differentiable one-dimensional homology path rejects ambiguous critical-edge gradients by default rather than inventing a derivative. Explicit GUDHI tie selection does not prove a unique derivative. The graph study includes invalidated, negative, and unfinished experiments. See [Limitations](docs/LIMITATIONS.md) before relying on scientific or scaling claims.

## 6. Technical documentation

[Architecture](docs/ARCHITECTURE.md) · [Design decisions](docs/DESIGN_DECISIONS.md) · [Limitations](docs/LIMITATIONS.md) · [Usage and troubleshooting](docs/USAGE.md)

Research evidence and reproduction: [Status](STATUS.md) · [Claims to evidence](docs/CLAIMS_TO_EVIDENCE.md) · [Reproducing results](REPRODUCING.md).
