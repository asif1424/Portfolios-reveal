# How Many Portfolios Reveal a Jump Structure?

**Identification of Atomic Lévy Measures from Finitely Many Portfolio Laws**

Numerical verification code for the paper by **Asifur Rahaman**
([ORCID 0009-0005-0653-7970](https://orcid.org/0009-0005-0653-7970)).

## Overview

The law of a portfolio return w⊤X, where X ∈ ℝᵈ is infinitely divisible, reveals only the
*visible* projected Lévy measure: jumps orthogonal to w are not jumps of the portfolio.
The paper asks how many portfolio laws determine the jump measure ν. For jump measures
with at most N atoms (co-jump scenarios), it proves that every set of m portfolios in
general position identifies ν against all Lévy measures if and only if
m ≥ (N + 1)(d − 1) + 1, and against competitors with at most N scenarios if and only if
m ≥ N(d − 1) + 1. It also gives generic thresholds, design lower bounds, and an explicit
polytope description of the identified set, which can be decided by linear programming.

The script `verify.py` implements the constructions and the recovery algorithm of the
paper and checks them numerically. As the paper says, the checks **guard against errors in
the statements; they do not replace the proofs**.

## Quick start

```bash
git clone https://github.com/asif1424/portfolios-reveal.git
cd portfolios-reveal
pip install -r requirements.txt
python verify.py
```

The full run takes under a minute (27 seconds in the verified run) and ends with
`ALL PASSED`. In Google Colab, upload `verify.py` and run `!python verify.py` in a cell.

## What the script checks

Each block of `verify.py` corresponds to the item with the same letter in Section 9.

| Check | Result verified | Paper | Size |
|---|---|---|---|
| A | Lévy worst-case sharpness: lifted polygon, (N + 1)(d − 1) directions fail, one more separates | Theorem 4.1(b) | 24 cases |
| B | Finite and restricted sharpness: N(d − 1) directions fail within A_N | Theorems 4.1(a), 4.7 | 24 cases |
| C | Design confounds: hypercube construction, plain and translated | Theorem 5.1 | 60 sets |
| D | d directions never suffice generically | Theorem 6.1(ii) | 80 cases |
| E | Generic recovery with d + 1 directions, atoms and weights recovered | Theorem 6.1(iii) | 120 cases |
| F | Exact support recovery at the worst-case threshold, in rational arithmetic | Theorem 4.1(b), Section 7 algorithm | 400 trials |
| G | Restricted threshold N(d − 1) + 1: exhaustive search, exact arithmetic | Theorem 4.7 | 6000 sampled configurations (non-general-position triples discarded) |
| H1 | Hexagon: \|C\| = 6, identified set not a point; a fourth direction certifies | Theorem 7.2, Example 7.6 | 1 example |
| H2 | Identification verdict does not depend on the intensities | Corollary 7.3 | 112 configurations × 3 weights |
| I | Equal-intensity swap confound within A_N at m = d | Theorem 6.4(b) | 80 cases |
| J | Minimum-intensity LP recovery at N(d − 1) + 1 directions | Theorem 7.4 | 300 trials (74 with spurious candidates) |
| J′ | Hexagon: the LP selects ν, not the three-atom confound | Theorem 7.4, Example 7.6 | 1 example |
| K | d generic directions within A_N: distinct intensities identified, equal not | Theorem 6.4 | 45 configurations |

## Requirements

| Package | Version |
|---|---|
| Python | 3.10 or later |
| NumPy | any recent version |
| SciPy | any recent version (HiGHS linear programming solver) |

The verified run in `expected_output.txt` used Python 3.13, NumPy 2.4.6 and SciPy 1.16.3.
The same verdicts and counts were also obtained with NumPy 2.5.3 and SciPy 1.18.1.

## Code structure

| Function | Role | Paper |
|---|---|---|
| `vis`, `full` | visible and full projected measures along a direction | Definition 2.1 |
| `min_sv` | general-position test (smallest determinant over all d-subsets) | Definition 2.5 |
| `polygon`, `polygon_dirs`, `lift` | switching polygon and lifting to ℝᵈ | Lemmas 4.4–4.5 |
| `candidates`, `system` | candidate set C, incidence matrix M and vector b | Section 7 |
| `identified_set_ranges` | 2\|C\| linear programs deciding identification | Theorem 7.2(a) |
| `exact_ok` | candidate enumeration in exact rational arithmetic | Section 7 algorithm |
| `l1_recover` | minimum-intensity linear program | Theorem 7.4 |
| `competitors_within` | exhaustive search for competitors within A_N | Theorem 6.4 |

## Reproducibility notes

- All randomness is seeded: NumPy `default_rng(20261114)`, and Python `random.seed(7)` in check G.
- `expected_output.txt` is the complete output of a verified run in which all checks passed.
- Floating-point comparisons use a tolerance of 10⁻⁶ unless stated otherwise; check F uses
  exact rational arithmetic, and check G uses exact integer and rational arithmetic.
- No data are used.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{rahaman_portfolios_reveal,
  author  = {Rahaman, Asifur},
  title   = {How Many Portfolios Reveal a Jump Structure? {I}dentification of
             Atomic {L}{\'e}vy Measures from Finitely Many Portfolio Laws},
  year    = {2026},
  note    = {Preprint}
}
```

GitHub also shows a **Cite this repository** button generated from `CITATION.cff`.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).

## Contact

Asifur Rahaman · asifurrahaman1223@gmail.com
