"""
Numpy-only evaluation of the BCemu2021 KPLS (Kriging with Partial Least
Squares) emulators.

The BCemu2021 emulators were trained with ``smt==1.0.0`` (Bouhlel et al. 2016).
Only prediction is needed at run time, and it has a closed form. For an input
``x`` (n_eval, n_x):

    x_hat = (x - X_offset) / X_scale
    d_c   = sum_i (x_hat_i - X_norma_ji)^2 * coeff_pls_ic^2     (corr="squar_exp")
          = sum_i |x_hat_i - X_norma_ji| * |coeff_pls_ic|       (corr="abs_exp")
    r_j   = exp(- sum_c theta_c d_c)                            (n_comp PLS directions)
    f     = [1, x_hat]  (poly="linear")   or  [1]  (poly="constant")
    y     = y_mean + y_std * (f @ beta + r @ gamma)

which is what ``smt.surrogate_models.KPLS.predict_values`` computes. The trained
arrays are read from ``.npz`` files written by ``scripts/convert_kpls_2021.py``,
so neither ``smt`` nor ``pyDOE2`` is needed.
"""

import numpy as np

__all__ = ["NumpyKPLS"]

_ARRAYS = ("X_offset", "X_scale", "X_norma", "coeff_pls", "theta",
           "beta", "gamma", "y_mean", "y_std")


class NumpyKPLS:
    """Evaluate a trained KPLS emulator with numpy.

    Parameters
    ----------
    path : str
        ``.npz`` file written by ``scripts/convert_kpls_2021.py``.
    """

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            for name in _ARRAYS:
                setattr(self, name, np.array(data[name], dtype=np.float64))
            self.poly = str(data["poly"])
            self.corr = str(data["corr"])
            self.n_comp = int(data["n_comp"]) if "n_comp" in data else self.coeff_pls.shape[1]
        if self.corr not in ("squar_exp", "abs_exp"):
            raise ValueError(f"Unsupported correlation '{self.corr}' in {path}.")
        if self.poly not in ("constant", "linear"):
            raise ValueError(f"Unsupported regression '{self.poly}' in {path}.")
        self.path = path
        self.nt, self.nx = self.X_norma.shape
        self.ny = self.gamma.shape[1]
        nf = 1 + self.nx if self.poly == "linear" else 1
        expected = {"X_offset": (self.nx,), "X_scale": (self.nx,), "coeff_pls": (self.nx, self.n_comp),
                    "theta": (self.n_comp,), "beta": (nf, self.ny), "gamma": (self.nt, self.ny),
                    "y_mean": (self.ny,), "y_std": (self.ny,)}
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{path}: '{name}' has shape {getattr(self, name).shape}, expected {shape}.")
        # theta-weighted PLS loadings: d @ theta == g(dx) @ (|W|^p @ theta)
        if self.corr == "squar_exp":
            self._w = (self.coeff_pls ** 2) @ self.theta  # (nx,)
        else:
            self._w = np.abs(self.coeff_pls) @ self.theta

    def predict_values(self, x):
        """Emulated outputs at ``x``.

        Parameters
        ----------
        x : array_like, shape (n_eval, nx) or (nx,)

        Returns
        -------
        np.ndarray, shape (n_eval, ny)
        """
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if x.shape[1] != self.nx:
            raise ValueError(f"Expected {self.nx} inputs, got {x.shape[1]}.")
        x_hat = (x - self.X_offset) / self.X_scale
        dx = x_hat[:, None, :] - self.X_norma[None, :, :]  # (n_eval, nt, nx)
        dx = dx ** 2 if self.corr == "squar_exp" else np.abs(dx)
        r = np.exp(-(dx @ self._w))  # (n_eval, nt)
        if self.poly == "linear":
            trend = self.beta[0] + x_hat @ self.beta[1:]
        else:
            trend = np.broadcast_to(self.beta[0], (x.shape[0], self.ny))
        return self.y_mean + self.y_std * (trend + r @ self.gamma)

    def __repr__(self):
        return f"NumpyKPLS(nx={self.nx}, ny={self.ny}, nt={self.nt}, poly='{self.poly}', corr='{self.corr}')"
