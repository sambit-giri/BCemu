# Changelog

## 2.1.0

BCemu2021 no longer needs `smt` or `pyDOE2`, and works on Python ≥ 3.12 ([#8](https://github.com/sambit-giri/BCemu/issues/8)).

### Changed
- **Numpy KPLS.** The BCemu2021 emulators are evaluated with numpy (`BCemu.kpls.NumpyKPLS`) from `.npz` files
  (2.0–2.5 MB per redshift, 12 MB total, compared with 40–59 MB per smt pickle). They are downloaded on first use.
  Predictions match the original `smt==1.0.0` pickles to ≲1e-13 relative over the whole training box.
- `smt` and `pyDOE2` are no longer used. The original pickles can still be loaded by passing `.pkl` paths in
  `emul_names` (needs `pip install BCemu[legacy2021]`, i.e. `smt==1.0.0`); download them with
  `BCemu.download.download_emulators('BCemu2021-smt')`.
- `scripts/convert_kpls_2021.py` converts the smt pickles to `.npz`.
- New pip extras for the differentiable BCemu2025 backends: `BCemu[jax]` (jax + flax) and `BCemu[torch]`.
  CI now also runs the jax and torch backend tests.
- Runtime requirements trimmed to what the package imports. Removed: `cython`, `astropy`, `scikit-learn`,
  `pytest`, `nose`. Tests: `pip install BCemu[test]`.
- `BCM_3param` and `BCM_1param` are `BCM_7param` with fixed parameters. They now honour `below_kmin`,
  `above_kmax` and `above_zmax` (accepted but ignored before) and support z > 2. The k/z extrapolation
  messages respect `verbose`.
- Out-of-range parameters raise `BCemuParameterError`, which subclasses both `ValueError` and `AssertionError`.
  Code that catches `AssertionError` keeps working, and the check is no longer skipped under `python -O`.

### Fixed
- **`nu_*` of fixed parameters.** In `BCM_3param` (`mu, gamma, delta, eta` fixed) and `BCM_1param` (also
  `thej, deta`), the redshift evolution was still applied to the fixed values, so e.g. `nu_mu` changed S(k).
  A non-zero `nu_*` for a fixed parameter now raises `ValueError`.
- **Double redshift evolution at untrained redshifts.** `run()` evolved the parameters in place, so between
  trained redshifts the second node used `p (1+z0)^-nu (1+z1)^-nu`. This affected `BCM_3param`/`BCM_1param`
  and direct `run()` calls at untrained z.
- **State between calls.** The parameters and `nu_*` of one `get_boost` call persisted on the instance into
  later calls. `BCM_3param`/`BCM_1param.get_boost` also modified the caller's parameter dict. Both fixed.
- **Silent clipping.** Evolved parameters outside the training box are clipped to it, as before, but now with a
  `UserWarning` (previously a print, only with `verbose=True`).

### Documentation
- The redshift evolution is applied to `log10Mc` itself: `log10Mc(z) = log10Mc (1+z)^-nu_Mc`, not to `Mc`.
