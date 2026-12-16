"""
Convert the BCemu2021 KPLS emulators from smt pickles to numpy ``.npz`` files.

The BCemu2021 emulators were trained with ``smt==1.0.0`` and stored as pickled
``smt.surrogate_models.KPLS`` objects. Prediction only needs a few arrays of
the trained model, so this script keeps those and drops everything else
(training-time distance matrices, Cholesky factors, ...). The result is read
by :class:`BCemu.kpls.NumpyKPLS`, which needs only numpy.

This is a one-off maintenance script: it needs ``smt==1.0.0`` installed.

Usage
-----
    python scripts/convert_kpls_2021.py [input_dir] [output_dir]

Both directories default to the installed package's ``input_data`` folder.
"""

import os
import sys
import types
import pickle
import hashlib

import numpy as np

# smt 1.0.0 imports pyDOE2, which has an unused `import imp` (gone in Python 3.12).
if sys.version_info >= (3, 12) and "imp" not in sys.modules:
    sys.modules["imp"] = types.ModuleType("imp")

import smt  # needed to unpickle
import sklearn

Z_TAGS = ["0", "0p5", "1", "1p5", "2"]


def extract(emu):
    """Return the arrays needed to evaluate an smt KPLS model."""
    opts = emu.options
    if type(emu).__name__ != "KPLS":
        raise TypeError(f"Expected an smt KPLS model, got {type(emu).__name__}.")
    if opts["corr"] not in ("squar_exp", "abs_exp") or opts["poly"] not in ("constant", "linear"):
        raise ValueError(
            f"Unsupported KPLS options corr={opts['corr']}, poly={opts['poly']}."
        )
    return dict(
        X_offset=np.asarray(emu.X_offset, dtype=np.float64),
        X_scale=np.asarray(emu.X_scale, dtype=np.float64),
        X_norma=np.asarray(emu.X_norma, dtype=np.float64),
        coeff_pls=np.asarray(emu.coeff_pls, dtype=np.float64),
        theta=np.asarray(emu.optimal_theta, dtype=np.float64),
        beta=np.asarray(emu.optimal_par["beta"], dtype=np.float64),
        gamma=np.asarray(emu.optimal_par["gamma"], dtype=np.float64),
        y_mean=np.asarray(emu.y_mean, dtype=np.float64),
        y_std=np.asarray(emu.y_std, dtype=np.float64),
        poly=np.array(opts["poly"]),
        corr=np.array(opts["corr"]),
        n_comp=np.array(int(opts["n_comp"])),
    )


def main(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for tag in Z_TAGS:
        src = os.path.join(input_dir, f"kpls_emulator_z{tag}_nComp3.pkl")
        dst = os.path.join(output_dir, f"kpls_emulator_z{tag}_nComp3.npz")
        with open(src, "rb") as f:
            raw = f.read()
        emu = pickle.loads(raw)
        arrays = extract(emu)
        arrays.update(
            source_sha256=np.array(hashlib.sha256(raw).hexdigest()),
            smt_version=np.array(smt.__version__),
            sklearn_version=np.array(sklearn.__version__),
            numpy_version=np.array(np.__version__),
        )
        np.savez_compressed(dst, **arrays)
        shapes = {k: v.shape for k, v in arrays.items() if v.ndim}
        print(f"{os.path.basename(src)} -> {os.path.basename(dst)} "
              f"({os.path.getsize(dst) / 1e6:.2f} MB) {shapes}")


if __name__ == "__main__":
    from BCemu.download import get_package_resource_path

    default = get_package_resource_path("BCemu", "input_data")
    in_dir = sys.argv[1] if len(sys.argv) > 1 else default
    out_dir = sys.argv[2] if len(sys.argv) > 2 else in_dir
    main(in_dir, out_dir)
