import os
import pytest
import numpy as np
import BCemu
from BCemu import baryonic_emulator_2021 as BEE
from BCemu.kpls import NumpyKPLS

### Cosmology
Ob, Om = 0.0463, 0.2793

bcmdict = {'log10Mc': 13.32,
		   'mu'     : 0.93,
		   'thej'   : 4.235,
		   'gamma'  : 2.25,
		   'delta'  : 6.40,
		   'eta'    : 0.15,
		   'deta'   : 0.14,
		   }
k_eval = 10**np.linspace(-1,1.08,50)


@pytest.fixture(scope='module')
def emu7():
	return BCemu.BCM_7param(Ob=Ob, Om=Om, verbose=False)


@pytest.fixture(scope='module')
def emu3():
	return BCemu.BCM_3param(Ob=Ob, Om=Om, verbose=False)


@pytest.mark.bcemu2021
def test_BCM_7param():
	'''
	With this test, the 7 parameter baryonic power suppression is tested.
	'''
	bfcemu = BCemu.BCM_7param(Ob=Ob, Om=Om)
	p0     = bfcemu.get_boost(0.0, bcmdict, k_eval)
	p0p5   = bfcemu.get_boost(0.5, bcmdict, k_eval)
	p1     = bfcemu.get_boost(1.0, bcmdict, k_eval)
	p1p5   = bfcemu.get_boost(1.5, bcmdict, k_eval)
	p2     = bfcemu.get_boost(2.0, bcmdict, k_eval)
	assert np.abs(p0[0]-0.999129)<0.00001 and np.abs(p0p5[0]-0.998741)<0.00001 and np.abs(p1[0]-0.998928)<0.00001 and np.abs(p1p5[0]-0.999030)<0.00001 and np.abs(p2[0]-0.999575)<0.00001

@pytest.mark.bcemu2021
def test_BCM_3param():
	'''
	With this test, the 3 parameter baryonic power suppression is tested.
	'''
	p0   = BCemu.get_boost_BCM_3param(0.0, bcmdict, k_eval, verbose=True)
	p0p5 = BCemu.get_boost_BCM_3param(0.5, bcmdict, k_eval, verbose=True)
	p1   = BCemu.get_boost_BCM_3param(1.0, bcmdict, k_eval, verbose=True)
	p1p5 = BCemu.get_boost_BCM_3param(1.5, bcmdict, k_eval, verbose=True)
	p2   = BCemu.get_boost_BCM_3param(2.0, bcmdict, k_eval, verbose=True)
	assert np.abs(p0[0]-0.999203)<0.00001 and np.abs(p0p5[0]-0.999118)<0.00001 and np.abs(p1[0]-0.999041)<0.00001 and np.abs(p1p5[0]-0.999229)<0.00001 and np.abs(p2[0]-0.999595)<0.00001


@pytest.mark.bcemu2021
def test_numpy_emulators_loaded(emu7):
	assert all(isinstance(e, NumpyKPLS) for e in emu7.emulators)
	assert all(e.nx == 8 and e.ny == len(BEE.ks_emulated) for e in emu7.emulators)


def _box_samples(n=1000, seed=0):
	"""Latin-hypercube samples of the full 8-D training box, plus all 2^8 corners."""
	from scipy.stats import qmc
	mins, maxs = np.array(BEE.PARAM_MINS, float), np.array(BEE.PARAM_MAXS, float)
	lhs = qmc.scale(qmc.LatinHypercube(d=8, seed=seed).random(n), mins, maxs)
	corners = np.array(np.meshgrid(*zip(mins, maxs))).reshape(8, -1).T
	return np.vstack([lhs, corners])


@pytest.mark.bcemu2021
@pytest.mark.parametrize('tag', ['0', '0p5', '1', '1p5', '2'])
def test_numpy_kpls_matches_smt(tag):
	'''The numpy KPLS reproduces the original smt==1.0.0 pickles over the whole box.'''
	pytest.importorskip("smt", reason="needs smt==1.0.0 (pip install BCemu[legacy2021])")
	pkl = BEE._emulator_path(tag, 'pkl')
	if not os.path.exists(pkl):
		pytest.skip("legacy pickles not downloaded (BCemu.download.download_emulators('BCemu2021-smt'))")
	theta = _box_samples()
	old = BEE.load_emulator(pkl).predict_values(theta)
	new = NumpyKPLS(BEE._emulator_path(tag)).predict_values(theta)
	assert new.shape == old.shape == (len(theta), len(BEE.ks_emulated))
	np.testing.assert_allclose(new, old, rtol=1e-10, atol=0)


@pytest.mark.bcemu2021
@pytest.mark.parametrize('poly', ['constant', 'linear'])
@pytest.mark.parametrize('corr', ['squar_exp', 'abs_exp'])
def test_numpy_kpls_options_match_smt(tmp_path, poly, corr):
	'''Every supported (poly, corr) setting, on a small KPLS trained here with smt.'''
	pytest.importorskip("smt", reason="needs smt==1.0.0 (pip install BCemu[legacy2021])")
	import importlib.util
	from smt.surrogate_models import KPLS
	spec = importlib.util.spec_from_file_location(
		'convert_kpls_2021', os.path.join(os.path.dirname(__file__), '..', 'scripts', 'convert_kpls_2021.py'))
	conv = importlib.util.module_from_spec(spec); spec.loader.exec_module(conv)
	rng = np.random.default_rng(1)
	X = rng.random((60, 4)); Y = np.column_stack([np.sin(3*X).sum(1), (X**2).sum(1), X[:, 0]*X[:, 1]])
	sm = KPLS(n_comp=2, poly=poly, corr=corr, print_global=False)
	sm.set_training_values(X, Y); sm.train()
	np.savez(tmp_path/'m.npz', **conv.extract(sm))
	Xt = rng.random((50, 4))
	np.testing.assert_allclose(NumpyKPLS(str(tmp_path/'m.npz')).predict_values(Xt), sm.predict_values(Xt), rtol=1e-10, atol=1e-12)


@pytest.mark.bcemu2021
def test_numpy_kpls_rejects_unknown_settings(tmp_path):
	data = dict(np.load(BEE._emulator_path('0')))
	np.savez(tmp_path/'bad.npz', **{**data, 'poly': np.array('quadratic')})
	with pytest.raises(ValueError, match='quadratic'):
		NumpyKPLS(str(tmp_path/'bad.npz'))


@pytest.mark.bcemu2021
@pytest.mark.parametrize('model, nu', [('BCM_3param', 'nu_mu'), ('BCM_3param', 'nu_eta'),
									   ('BCM_1param', 'nu_thej'), ('BCM_1param', 'nu_deta')])
def test_fixed_params_nu_raises(model, nu):
	'''Non-zero nu_* of a parameter fixed by the model is an error (cloe-org/cloelib#703).'''
	emu = getattr(BCemu, model)(verbose=False)
	p = {k: v for k, v in dict(log10Mc=13.32, thej=4.235, deta=0.14).items() if k in emu.free_params}
	ref = emu.get_boost(2.0, dict(p), k_eval)
	with pytest.raises(ValueError, match=nu):
		emu.get_boost(2.0, {**p, nu: 0.3}, k_eval)
	np.testing.assert_array_equal(emu.get_boost(2.0, {**p, nu: 0.0}, k_eval), ref)
	setattr(emu, nu, 0.3)   # the instance-attribute path
	with pytest.raises(ValueError, match=nu):
		emu.get_boost(2.0, dict(p), k_eval)


@pytest.mark.bcemu2021
def test_free_params_evolve(emu3):
	p = dict(log10Mc=13.32, thej=4.235, deta=0.14)
	ref = emu3.get_boost(1.0, dict(p), k_eval)
	out = emu3.get_boost(1.0, {**p, 'nu_Mc': 0.05}, k_eval)
	assert not np.allclose(out, ref)


@pytest.mark.bcemu2021
def test_no_state_between_calls(emu7):
	'''A call with nu_* does not change later calls: compare with a fresh instance.'''
	emu7.get_boost(1.0, {**bcmdict, 'nu_Mc': 0.1, 'nu_thej': 0.2}, k_eval)
	out = emu7.get_boost(1.0, dict(bcmdict), k_eval)
	fresh = BCemu.BCM_7param(Ob=Ob, Om=Om, verbose=False).get_boost(1.0, dict(bcmdict), k_eval)
	np.testing.assert_array_equal(out, fresh)


@pytest.mark.bcemu2021
def test_params_not_mutated(emu3):
	p = dict(log10Mc=13.32, thej=4.235, deta=0.14)
	emu3.get_boost(0.5, p, k_eval)
	assert p == dict(log10Mc=13.32, thej=4.235, deta=0.14)


@pytest.mark.bcemu2021
@pytest.mark.parametrize('model', ['BCM_7param', 'BCM_3param', 'BCM_1param'])
def test_untrained_z_no_double_evolution(model):
	'''At z=0.75 the result is the linear interpolation of the z=0.5 and z=1 results,
	each from its own fresh instance (v2.0.6 evolved the parameters twice in run()).'''
	new = lambda: getattr(BCemu, model)(Ob=Ob, Om=Om, verbose=False)
	p = {k: v for k, v in bcmdict.items() if k in new().free_params}
	p['nu_Mc'] = 0.05
	s0 = new().get_boost(0.5, dict(p), k_eval)
	s1 = new().get_boost(1.0, dict(p), k_eval)
	np.testing.assert_allclose(new().get_boost(0.75, dict(p), k_eval), 0.5*(s0 + s1), rtol=1e-12)
	out, _ = new().run({**bcmdict, 'nu_Mc': 0.05}, z=0.75)   # the run() path itself
	r0, _ = new().run({**bcmdict, 'nu_Mc': 0.05}, z=0.5)
	r1, _ = new().run({**bcmdict, 'nu_Mc': 0.05}, z=1.0)
	np.testing.assert_allclose(out, 0.5*(r0 + r1), rtol=1e-12)


@pytest.mark.bcemu2021
def test_clipping_warns(emu7):
	'''log10Mc(z) = log10Mc (1+z)^-nu_Mc: 13.32 * 1.5^-0.5 = 10.88 < 11 is clipped, with a warning.'''
	with pytest.warns(UserWarning, match='log10Mc'):
		emu7.get_boost(0.5, {**bcmdict, 'nu_Mc': 0.5}, k_eval)


@pytest.mark.bcemu2021
def test_out_of_range_raises(emu7):
	with pytest.raises(BEE.BCemuParameterError):
		emu7.get_boost(0.0, {**bcmdict, 'log10Mc': 16.0}, k_eval)
	# backward compatible with code catching the old AssertionError
	with pytest.raises(AssertionError):
		emu7.get_boost(0.0, {**bcmdict, 'thej': 1.0}, k_eval)
	with pytest.raises(ValueError):
		emu7.get_boost(0.0, dict(bcmdict), k_eval, fb=0.3)
	emu7.update_cosmology(Ob, Om)
