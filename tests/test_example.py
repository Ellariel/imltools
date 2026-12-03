"""Regression test based on the README quick start (mtcars, regression,
repeated CV).

Checks that (1) the analysis is reproducible for a fixed seed, (2) it matches
reference values, and (3) figures are produced.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use("Agg")

from ncvgbdt import NCVGBDTRegressor, make_figures  # noqa: E402

SEED = 3141592

# mtcars (Motor Trend, 1974; as distributed with R): 32 rows, kept as a CSV
# file so that no extra package is needed to load it.
MTCARS = Path(__file__).parent / "data" / "mtcars.csv"

# Reference values produced with seed=3141592: R2 per outer fold and mean
# absolute SHAP value per feature of the first fold. Library releases can
# change random number handling slightly, so these belong to the current
# releases (Python 3.12 and 3.13 give identical numbers).
REFERENCE = {
    "r2": [0.5744220628194414, 0.31965420046604076, 0.6168051993806891,
           0.6434127743766387, 0.9185376160070287],
    "shap0": [4.0335133035468, 1.071256766948107, 0.2031878098453746],
}
# Tolerance for platform/BLAS level float differences (same library versions).
RTOL, ATOL = 1e-3, 1e-4


def _fit(output_dir=None, seed=SEED):
    df = pd.read_csv(MTCARS, index_col="model")
    model = NCVGBDTRegressor(x_con_names=['wt'],
                             x_cat_bin_names=['vs'],
                             x_cat_mult_names=['gear'],
                             n_rep_outer_cv=1,
                             n_samples_inner_cv=10,
                             n_samples_rs=10,
                             max_samples_shap=10,
                             shap_interactions=False,
                             seed=seed,
                             output_dir=output_dir)
    return model.fit(df, df['mpg'])


def _summary(model):
    res = model.results_
    r2 = [s['r2'] for s in res['scores']]
    r2_sh = [s['r2'] for s in res['scores_sh']]
    shap0 = np.abs(res['explainations'][0].values).mean(axis=0)
    return np.array(r2), np.array(r2_sh), shap0


@pytest.fixture(scope="module")
def run_a(tmp_path_factory):
    d = tmp_path_factory.mktemp("run_a")
    return d, _fit(d)


def _check_reference(model, ref):
    r2, _, shap0 = _summary(model)
    assert len(r2) == 5
    np.testing.assert_allclose(r2, ref["r2"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(shap0, ref["shap0"], rtol=RTOL, atol=ATOL)


def test_expected_values(run_a):
    _check_reference(run_a[1], REFERENCE)


def test_reproducible(run_a):
    _, model_a = run_a
    model_b = _fit()
    for a, b in zip(_summary(model_a), _summary(model_b)):
        np.testing.assert_array_equal(a, b)
    assert model_a.results_['best_params'] == model_b.results_['best_params']


def test_figures(run_a):
    d, model = run_a
    figs = make_figures(model, output_dir=d / 'figs')
    assert {'fit_scatter', 'fit_violin', 'shap_effects',
            'shap_effects_distribution', 'shap_values'} <= set(figs)
    assert (d / 'figs' / 'fit_scatter.png').exists()
