# Coefficient Restart

[Interactive recovery bench](https://harsh23kashyap.github.io/coefficient-restart/) · [Actual findings](FINDINGS.md) · [Frozen protocol](PROTOCOL.md)

A reproducible NMF persistence experiment motivated by Daniel D. Lee and H. Sebastian Seung's parts-based representations and multiplicative updates. Can coefficients rounded to zero resume fitting? Inspect source digits, reconstructions, residuals, coefficient snapshots and four solver traces, then export a review note with the underlying evidence.

The practical result favors a standard method: continuous projected gradient reaches the independently enumerated fixed-dictionary reference tolerance on all 1,152 saved cases. A one-step gradient restart improves the finite-sample mean versus epsilon refill, but loses 102 of 768 quantized cases. We do not claim a new algorithm or reproduce the original face/encyclopedia experiments.

## Reproduce locally

Use Python 3.12 or newer and the pinned NumPy version. The source inputs are included under CC BY 4.0 with attribution. No accounts or models are required. Use a disposable checkout for these commands because they rewrite saved arrays, the site projection, and release metadata.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python study.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python check.py
.venv/bin/python build_web.py
.venv/bin/python version_assets.py
.venv/bin/python -m http.server 4636 --directory web
```

`analysis/study.npz` preserves full float64 dictionaries, all coefficients, losses, references and inputs. The website projection uses 12 significant digits and is independently compared with every saved case. First/fresh scientific arrays match exactly on the originating machine; wall time is descriptive. See PROTOCOL.md for budgets, tolerance and inference limits. `verify_release.py` reproduces separately and checks scientific arrays numerically for portability, leaving published evidence unchanged.

## Sources and credit

- Daniel D. Lee and H. Sebastian Seung (1999), *Learning the parts of objects by non-negative matrix factorization*, Nature 401:788–791, DOI 10.1038/44565.
- Lee and Seung (2000), [Algorithms for Non-negative Matrix Factorization](https://proceedings.neurips.cc/paper/2000/hash/f9d1152547c0bde01830b7e8bd60024c-Abstract.html), NeurIPS 13.
- E. Alpaydin and C. Kaynak (1998), Optical Recognition of Handwritten Digits, UCI, DOI 10.24432/C50P49, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data attribution](data/ATTRIBUTION.md). Displayed reconstructions are modifications.

No author implementation or paper PDF is redistributed. Standard optimization components, fixed dictionary, finite sample; no classification, population generalization or joint-NMF global-optimality claim.
