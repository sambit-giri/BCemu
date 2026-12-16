"""
BCemu2021: KPLS emulators of the baryonic suppression of the matter power
spectrum (Giri & Schneider 2021, JCAP 12 046).

Created by Sambit K. Giri

The emulators are evaluated with numpy (:class:`BCemu.kpls.NumpyKPLS`) from
``.npz`` files. Since v2.1.0 neither ``smt`` nor ``pyDOE2`` is needed. The
original ``smt==1.0.0`` pickles can still be loaded by passing ``.pkl`` paths
in ``emul_names`` (this needs ``smt==1.0.0``).
"""

import os
import sys
import types
import pickle
import warnings

import numpy as np
from scipy.interpolate import splev, splrep

from .download import get_package_resource_path
from .kpls import NumpyKPLS

# Define the package where the files are located
package_name = "BCemu"

_Z_TAGS = {'0': '0', '0.5': '0p5', '1': '1', '1.5': '1p5', '2': '2'}


def _emulator_path(z_tag, ext='npz'):
	return get_package_resource_path(package_name, f'input_data/kpls_emulator_z{z_tag}_nComp3.{ext}')


path_to_emu0_file   = _emulator_path('0')
path_to_emu0p5_file = _emulator_path('0p5')
path_to_emu1_file   = _emulator_path('1')
path_to_emu1p5_file = _emulator_path('1p5')
path_to_emu2_file   = _emulator_path('2')

ks_emulated = np.array([ 0.0341045 ,  0.05861015,  0.08348237,  0.10855948,  0.13396836,
		        0.15800331,  0.18254227,  0.20724802,  0.23212444,  0.2567891 ,
		        0.28103674,  0.30569611,  0.33079354,  0.35528021,  0.37965142,
		        0.404148  ,  0.42867984,  0.45328332,  0.4779432 ,  0.50261366,
		        0.5271016 ,  0.55149765,  0.57618047,  0.60068947,  0.62521509,
		        0.64995821,  0.67464717,  0.69909405,  0.72353962,  0.74794006,
		        0.77257944,  0.79721068,  0.8218201 ,  0.84641959,  0.87094783,
		        0.89552692,  0.91995039,  0.94446984,  0.96905847,  0.99352717,
		        1.01807451,  1.04265491,  1.06732874,  1.09198076,  1.11652679,
		        1.14094596,  1.16538844,  1.18997249,  1.21454137,  1.23910819,
		        1.26372463,  1.28832777,  1.31294019,  1.33736488,  1.36188676,
		        1.38647099,  1.41088754,  1.43543816,  1.46000179,  1.48461337,
		        1.50917878,  1.5336324 ,  1.55828985,  1.58282587,  1.60737312,
		        1.63194377,  1.65639122,  1.68101056,  1.70559414,  1.73006237,
		        1.7545306 ,  1.77905407,  1.80374906,  1.82836316,  1.85291022,
		        1.87746965,  1.90194743,  1.9264312 ,  1.95096646,  1.97544012,
		        1.99995779,  2.02464604,  2.0492416 ,  2.07372144,  2.09825877,
		        2.12287081,  2.14742218,  2.17183929,  2.19641594,  2.22108696,
		        2.24561567,  2.28249413,  2.31919863,  2.34372827,  2.36822366,
		        2.39275106,  2.41736366,  2.45422376,  2.49100691,  2.51555959,
		        2.5401016 ,  2.57703286,  2.61373473,  2.63829902,  2.67525014,
		        2.71184415,  2.73638728,  2.77337491,  2.81011536,  2.83469182,
		        2.8716096 ,  2.90829837,  2.94512739,  2.98188263,  3.01883393,
		        3.05558917,  3.0923785 ,  3.12909011,  3.16603785,  3.21513235,
		        3.2519052 ,  3.28875968,  3.32549358,  3.36239263,  3.41145867,
		        3.44823639,  3.48510286,  3.5341483 ,  3.5832604 ,  3.62008455,
		        3.65703267,  3.7060856 ,  3.75515501,  3.80424913,  3.8532721 ,
		        3.902349  ,  3.95147159,  4.00055598,  4.04966883,  4.09877157,
		        4.14784735,  4.19693436,  4.24601388,  4.29511175,  4.34416169,
		        4.39321611,  4.45468133,  4.5159563 ,  4.56506615,  4.61413444,
		        4.67561052,  4.73691582,  4.78599272,  4.84740625,  4.90865463,
		        4.97012846,  5.03147234,  5.09286565,  5.15410242,  5.21558674,
		        5.27687181,  5.33827449,  5.41191905,  5.47320637,  5.53460643,
		        5.60825511,  5.68190978,  5.75552213,  5.82909965,  5.89035852,
		        5.9518537 ,  6.02549713,  6.09910125,  6.17273869,  6.25873037,
		        6.34454978,  6.41815464,  6.49181793,  6.5654902 ,  6.65144106,
		        6.73724886,  6.8108717 ,  6.89684204,  6.98270751,  7.06869507,
		        7.15448714,  7.24045448,  7.33862776,  7.42446926,  7.51047555,
		        7.60865781,  7.70682359,  7.79264862,  7.87861071,  7.97679073,
		        8.07497898,  8.17312454,  8.27126411,  8.38183955,  8.49219854,
		        8.59034035,  8.68854658,  8.79907933,  8.90941584,  9.01995908,
		        9.13035252,  9.24083808,  9.35119033,  9.46172083,  9.58445502,
		        9.70714802,  9.829853  ,  9.94022996, 10.05076646, 10.17348567,
		       10.30854414, 10.44348801, 10.56619074, 10.68889573, 10.82396168,
		       10.95882092, 11.09389811, 11.2288637 , 11.36392292, 11.51118508,
		       11.64610273, 11.78114023, 11.9283919 , 12.0756593 , 12.22293269,
		       12.37017986, 12.51740232])

#: Baryonification parameters, in the emulator's input order (fb is appended).
PARAM_NAMES = ('log10Mc', 'mu', 'thej', 'gamma', 'delta', 'eta', 'deta')
#: Redshift-evolution parameter of each baryonification parameter.
NU_NAMES = {'log10Mc': 'nu_Mc', 'mu': 'nu_mu', 'thej': 'nu_thej', 'gamma': 'nu_gamma',
            'delta': 'nu_delta', 'eta': 'nu_eta', 'deta': 'nu_deta'}
#: Training box (log10Mc, mu, thej, gamma, delta, eta, deta, fb).
PARAM_MINS = (11, 0.0, 2, 1, 3,  0.05, 0.05, 0.10)
PARAM_MAXS = (15, 2.0, 8, 4, 11, 0.40, 0.40, 0.25)
#: Redshifts at which the emulators are trained.
Z_TRAINED = (0.0, 0.5, 1.0, 1.5, 2.0)


class BCemuParameterError(ValueError, AssertionError):
	"""A parameter is outside the BCemu2021 training box.

	Subclasses both ``ValueError`` and ``AssertionError``: code written for
	BCemu < 2.1, which raised a bare ``AssertionError``, keeps working.
	"""


def _check_param(name, value, mn, mx):
	if not (mn <= value <= mx):
		raise BCemuParameterError(
			f"\n\n❌ Parameter '{name}' is outside its allowed range.\n"
			f"   - Value provided: {value}\n"
			f"   - Allowed range : [{mn}, {mx}]\n"
		)


def check_trained_emulators(emul_names=None):
	paths = list(emul_names.values()) if emul_names is not None else [_emulator_path(t) for t in _Z_TAGS.values()]
	missing = [p for p in paths if not os.path.exists(p)]
	if missing:
		from . import download
		download.download_emulators(model_name='BCemu2021')
		missing = [p for p in paths if not os.path.exists(p)]
		if missing:
			raise FileNotFoundError(f"BCemu2021 emulator files not found: {missing}")


def _load_smt_pickle(path):
	"""Load a legacy smt==1.0.0 pickle (needs smt)."""
	# smt 1.0.0 imports pyDOE2, whose doe_factorial.py has an unused `import imp`
	# (`imp` was removed in Python 3.12).
	if sys.version_info >= (3, 12) and 'imp' not in sys.modules:
		sys.modules['imp'] = types.ModuleType('imp')
	try:
		import smt  # noqa: F401
	except ImportError as err:
		raise ImportError(
			"Loading the legacy BCemu2021 pickles needs 'smt==1.0.0'. "
			"The default .npz emulators do not."
		) from err
	with open(path, 'rb') as f:
		emu = pickle.load(f)
	emu.options['print_prediction'] = False
	return emu


def load_emulator(path):
	"""Load one BCemu2021 emulator: ``.npz`` (numpy) or legacy ``.pkl`` (smt)."""
	if str(path).endswith('.pkl'):
		return _load_smt_pickle(path)
	return NumpyKPLS(path)


def ps_suppression_8param(theta, emul, return_std=False):
	if return_std:
		raise NotImplementedError("The BCemu2021 emulators do not provide a standard deviation.")
	theta = np.asarray(theta, dtype=float)
	for name, value, mn, mx in zip(PARAM_NAMES + ('fb',), theta, PARAM_MINS, PARAM_MAXS):
		_check_param(name, value, mn, mx)
	return np.asarray(emul.predict_values(theta[None, :])).squeeze()


def nearest_element_idx(arr, a, both=True):
	if both:
		dist = np.abs(arr-a)
		dist_arg = np.argsort(dist)
		return  dist_arg[0], dist_arg[1]
	else:
		return np.abs(arr-a).argmin()


def clip_range(x, mn, mx, message=None):
	if x<mn: out = mn
	elif x>mx: out = mx
	else: out = x
	if out!=x:
		if message is not None: print('{} set from {:.3f} to {:.3f}'.format(message,x,out))
	return out


class use_emul:
	"""Base class of the BCemu2021 emulators.

	The baryonification parameters and their redshift evolution (``nu_*``) are
	read from the dictionary given to :meth:`run` / ``get_boost`` and apply to
	that call only. ``nu_*`` not in the dictionary fall back to the instance
	attributes of the same name (0 by default).

	Redshift evolution: ``p(z) = p (1+z)^(-nu_p)`` for each parameter, applied
	to ``log10Mc`` itself for the halo mass (``log10Mc(z) = log10Mc (1+z)^(-nu_Mc)``).
	"""

	def __init__(self, emul_names=None, Ob=0.0463, Om=0.2793, verbose=True):
		if emul_names is None:
			emul_names = {'0'  : path_to_emu0_file,
						  '0.5': path_to_emu0p5_file,
						  '1'  : path_to_emu1_file,
						  '1.5': path_to_emu1p5_file,
						  '2'  : path_to_emu2_file
						  }
		self.emul_names = emul_names
		self.verbose    = verbose
		check_trained_emulators(self.emul_names)
		self.load_emulators()
		self.update_cosmology(Ob, Om)
		self.ks0 = ks_emulated
		self.mins = list(PARAM_MINS)
		self.maxs = list(PARAM_MAXS)
		self.__dict__.update({nu: 0 for nu in NU_NAMES.values()})

	def load_emulators(self, emul_names=None):
		if emul_names is not None: self.emul_names = emul_names
		emulators = []
		zs = []
		for ke in self.emul_names:
			zs.append(float(ke))
			emulators.append(load_emulator(self.emul_names[ke]))
		if self.verbose: print('Emulators loaded.')
		self.emulators = np.array(emulators, dtype=object)
		self.emul_zs   = np.array(zs)

	def update_cosmology(self, Ob, Om):
		self.fb = Ob/Om
		if self.verbose: print('Baryon fraction is set to {:.3f}'.format(self.fb))

	def _resolve(self, BCM_dict, nu_dict=None):
		"""Parameters and redshift evolution for one call, without touching the instance."""
		params = dict(BCM_dict)
		if nu_dict is not None: params.update(nu_dict)
		missing = [p for p in PARAM_NAMES if p not in params]
		if missing:
			raise KeyError(f"Missing baryonification parameter(s): {', '.join(missing)}.")
		values = {p: float(params[p]) for p in PARAM_NAMES}
		nus = {nu: float(params.get(nu, getattr(self, nu, 0))) for nu in NU_NAMES.values()}
		return values, nus

	def check_range(self, values=None, fb=None):
		"""Raise :class:`BCemuParameterError` if a parameter is outside the training box."""
		if values is None:
			values = {p: getattr(self, p) for p in PARAM_NAMES}
		fb = self.fb if fb is None else fb
		for name, mn, mx in zip(PARAM_NAMES + ('fb',), self.mins, self.maxs):
			_check_param(name, values[name] if name != 'fb' else fb, mn, mx)
		return None

	def evolve_params(self, values, nus, z):
		"""Parameters at redshift ``z``, without changing the instance.

		Each parameter evolves as ``p(z) = p (1+z)^(-nu_p)``. For the halo mass
		this is applied to ``log10Mc`` itself, ``log10Mc(z) = log10Mc (1+z)^(-nu_Mc)``,
		not to ``Mc``. Evolved values outside the training box are clipped to it,
		with a ``UserWarning``.
		"""
		evolved = {}
		for i, p in enumerate(PARAM_NAMES):
			raw = values[p]*(1+z)**(-nus[NU_NAMES[p]])
			evolved[p] = clip_range(raw, self.mins[i], self.maxs[i])
			if evolved[p] != raw:
				warnings.warn(f"BCemu2021: {p}(z={z:g}) = {raw:.4g} with {NU_NAMES[p]} = {nus[NU_NAMES[p]]:g} "
							  f"is outside the training range [{self.mins[i]}, {self.maxs[i]}]; "
							  f"clipped to {evolved[p]:.4g}.", stacklevel=2)
		return evolved

	def make_theta(self, z, values=None, nus=None):
		if values is None: values = {p: getattr(self, p) for p in PARAM_NAMES}
		if nus is None: nus = {nu: getattr(self, nu) for nu in NU_NAMES.values()}
		evolved = self.evolve_params(values, nus, z)
		return [evolved[p] for p in PARAM_NAMES] + [self.fb]

	def run(self, BCM_dict, z=0, nu_dict=None, return_std=False):
		"""Suppression on the trained wavenumbers ``self.ks0`` for ``0 <= z <= 2``."""
		if return_std:
			raise NotImplementedError("The BCemu2021 emulators do not provide a standard deviation.")
		if not 0 <= z <= 2:
			raise ValueError(f"BCemu2021.run needs 0 <= z <= 2, got z={z}.")
		values, nus = self._resolve(BCM_dict, nu_dict)
		self.check_range(values)
		# Keep the last parameters as attributes, for inspection only.
		self.BCM_dict = dict(BCM_dict)
		self.__dict__.update(values)

		if z in self.emul_zs:
			emu0 = self.emulators[self.emul_zs==z][0]
			return ps_suppression_8param(self.make_theta(z, values, nus), emu0), self.ks0
		i0, i1 = nearest_element_idx(self.emul_zs, z)
		z0, z1 = self.emul_zs[i0], self.emul_zs[i1]
		ps0 = ps_suppression_8param(self.make_theta(z0, values, nus), self.emulators[i0])
		ps1 = ps_suppression_8param(self.make_theta(z1, values, nus), self.emulators[i1])
		return ps0 + (ps1-ps0)*(z-z0)/(z1-z0), self.ks0


class BCM_7param(use_emul):
	"""Seven-parameter BCemu2021 model: log10Mc, mu, thej, gamma, delta, eta, deta.

	Parameters
	----------
	emul_names : dict, optional
		``{z: path}`` of the emulator files (``.npz``, or legacy smt ``.pkl``).
	Ob, Om : float
		Cosmic baryon and matter density, setting ``fb = Ob/Om``.
	verbose : bool
	below_kmin, above_kmax : 'extrapolate', float or callable
		Suppression below / above the trained k range (spline extrapolation by default).
	above_zmax : 'extrapolate' or 'zmax'
		Suppression above z = 2: linear extrapolation, or held at its z = 2 value.
	"""

	#: Parameters fixed by this model, and their values.
	fixed_params = {}

	def __init__(self, emul_names=None, Ob=0.0463, Om=0.2793, verbose=True,
	      				below_kmin='extrapolate', above_kmax='extrapolate',
						above_zmax='extrapolate'):
		super().__init__(emul_names=emul_names, Ob=Ob, Om=Om, verbose=verbose)
		self.below_kmin = below_kmin
		self.above_kmax = above_kmax
		self.above_zmax = above_zmax

	@property
	def free_params(self):
		return tuple(p for p in PARAM_NAMES if p not in self.fixed_params)

	def print_param_names(self):
		print('\nBaryonification parameters:')
		print('--------------------------')
		print(', '.join(self.free_params) + '\n')
		print('Redshift evolution parameters:')
		print('-----------------------------')
		print(', '.join(NU_NAMES[p] for p in self.free_params) + '\n')

	def _model_params(self, BCM_params):
		"""Fix the parameters this model does not vary, and their redshift evolution."""
		params = dict(BCM_params)
		for p, value in self.fixed_params.items():
			nu = NU_NAMES[p]
			if params.get(nu, 0) != 0 or getattr(self, nu, 0) != 0:
				raise ValueError(
					f"{type(self).__name__} fixes '{p}' = {value}, so it has no redshift evolution: "
					f"'{nu}' must be 0 (got {params.get(nu, getattr(self, nu, 0))}). "
					f"Free parameters: {', '.join(self.free_params)}.")
			params[p] = value
			params[nu] = 0.0
		return params

	def _message(self, text):
		if self.verbose: print(text)

	def get_boost(self, z, BCM_params, k_eval, fb=None):
		"""Baryonic suppression ``P_hydro/P_DMO`` at redshift ``z`` and ``k_eval`` (h/Mpc)."""
		if fb is not None: self.fb = fb
		k_eval = np.asarray(k_eval, dtype=float)
		params = self._model_params(BCM_params)
		if z in Z_TRAINED:
			pp, kk = self.run(params, z=z)
		else:
			P = np.array([self.run(params, z=zi)[0] for zi in Z_TRAINED])
			kk = self.ks0
			if z > 2 and str(self.above_zmax).lower() == 'zmax':
				self._message('Redshift z>2 is outside the training set and therefore set to suppressions at z=2.')
				pp = P[-1]
			else:
				if z > 2: self._message('Redshift z>2 is outside the training set and therefore extrapolated.')
				pp = np.array([splev(z, splrep(Z_TRAINED, P[:,ii], s=0, k=1)) for ii in range(len(kk))])

		pp_tck = splrep(kk, pp, k=3)
		p_eval = np.atleast_1d(splev(k_eval, pp_tck, ext=0))
		for side, mask, rule, kb in (('below', k_eval < self.ks0.min(), self.below_kmin, self.ks0.min()),
									 ('above', k_eval > self.ks0.max(), self.above_kmax, self.ks0.max())):
			if not np.any(mask): continue
			sign = '<' if side == 'below' else '>'
			if str(rule).lower() == 'extrapolate':
				self._message(f'Suppressions modelled at k{sign}{kb:.3f} h/Mpc are outside the training set and therefore extrapolated.')
			else:
				self._message(f'Suppressions modelled at k{sign}{kb:.3f} h/Mpc are outside the training set.')
				p_eval[mask] = rule(k_eval[mask]) if callable(rule) else rule
		return p_eval.reshape(np.shape(k_eval))


class BCM_3param(BCM_7param):
	"""Three-parameter BCemu2021 model: log10Mc, thej, deta.

	``mu, gamma, delta, eta`` are fixed (1.0, 2.5, 7.0, 0.2) and do not evolve
	with redshift: a non-zero ``nu_mu, nu_gamma, nu_delta, nu_eta`` raises ``ValueError``.
	"""
	fixed_params = {'mu': 1.0, 'gamma': 2.5, 'delta': 7.0, 'eta': 0.2}


class BCM_1param(BCM_7param):
	"""One-parameter BCemu2021 model: log10Mc.

	``mu, thej, gamma, delta, eta, deta`` are fixed (1.0, 3.5, 2.5, 7.0, 0.2,
	0.2) and do not evolve with redshift: a non-zero ``nu_*`` for them raises ``ValueError``.
	"""
	fixed_params = {'mu': 1.0, 'thej': 3.5, 'gamma': 2.5, 'delta': 7.0, 'eta': 0.2, 'deta': 0.2}


def get_boost_BCM_7param(z, BCM_params, k_eval, Ob=0.0463, Om=0.2793, verbose=True):
	bfcemu = BCM_7param(Ob=Ob, Om=Om, verbose=verbose)
	return bfcemu.get_boost(z, BCM_params, k_eval)


def get_boost_BCM_3param(z, BCM_params, k_eval, Ob=0.0463, Om=0.2793, verbose=True):
	if any(p in BCM_params for p in BCM_3param.fixed_params):
		print('3 parameter BCM model')
		print('delta, mu, gamma, eta = 7.0, 1.0, 2.5, 0.2')
	bfcemu = BCM_3param(Ob=Ob, Om=Om, verbose=verbose)
	return bfcemu.get_boost(z, BCM_params, k_eval)
