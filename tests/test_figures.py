"""Tests of the figure interface: make_figures returns (fig, ax) per figure
name, selects figures with plot_type, applies figsize / plot_kwargs, and only
writes files when asked to."""
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ncvgbdt import (  # noqa: E402
    NCVGBDTClassifier, NCVGBDTRegressor, make_figures)
from ncvgbdt.plotting import _call, save_figures  # noqa: E402

FAST = dict(n_rep_outer_cv=1, n_samples_inner_cv=10, n_samples_rs=4,
            max_samples_shap=15)
DEFAULT_KEYS = {"fit_scatter", "fit_violin", "summary", "shap_effects",
                "shap_effects_distribution", "shap_values"}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({"pid": np.repeat(np.arange(40), 3),
                       "a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = df.a * 2 + rng.normal(size=n)
    df["bin"] = (df.a + rng.normal(size=n) > 0).astype(int)
    df["c"] = rng.integers(0, 4, n)          # categorical predictor (target encoded)
    return df


@pytest.fixture(scope="module")
def reg(data):
    """Regressor with interaction values (all figure types available)."""
    return NCVGBDTRegressor(x_con_names=["a", "b"], shap_interactions=True,
                            **FAST).fit(data, "y", groups="pid")


@pytest.fixture(scope="module")
def reg_tt(data):
    """One train-test split: no p values over folds."""
    return NCVGBDTRegressor(x_con_names=["a", "b"], shap_interactions=True,
                            evaluation="TT", **FAST).fit(data, "y", groups="pid")


@pytest.fixture(scope="module")
def reg_plain(data):
    return NCVGBDTRegressor(x_con_names=["a", "b"], shap_interactions=False,
                            **FAST).fit(data, "y", groups="pid")


@pytest.fixture(scope="module")
def clf(data):
    return NCVGBDTClassifier(x_con_names=["a", "b"], shap_interactions=False,
                             **FAST).fit(data, "bin", groups="pid")


def _is_axes(ax):
    if isinstance(ax, dict):          # named axes (the summary figure)
        ax = list(ax.values())
    items = np.ravel(ax) if isinstance(ax, np.ndarray) else (ax if isinstance(ax, list) else [ax])
    return all(isinstance(a, Axes) for a in items)


def test_returns_named_fig_ax_pairs_and_writes_nothing(reg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a stray file would end up here
    figs = make_figures(reg)
    assert set(figs) == DEFAULT_KEYS
    for name, (fig, ax) in figs.items():
        assert isinstance(fig, Figure) and _is_axes(ax), name
    assert list(tmp_path.iterdir()) == []


def test_every_figure_is_its_own_figure(reg):
    """Figures stay open; SHAP and pandas draw into the current figure, so
    each one must start on a fresh figure and not overwrite an earlier one."""
    before = len(plt.get_fignums())
    figs = make_figures(reg, plot_type="all")
    assert len(plt.get_fignums()) - before == len(figs)
    numbers = [fig.number for fig, _ in figs.values()]
    assert len(set(numbers)) == len(numbers)
    # the bar plot holds one bar per predictor and nothing else
    fig, ax = figs["shap_effects"]
    assert len(ax.patches) == 2 and len(fig.axes) == 1
    # the beeswarm figure holds its own axes plus the colorbar
    fig, ax = figs["shap_values"]
    assert len(fig.axes) == 2


def test_plot_type_selection(reg, reg_plain):
    assert set(make_figures(reg, plot_type="fit")) == {"fit_scatter", "fit_violin"}
    assert set(make_figures(reg, plot_type=["shap_effects", "fit"])) == {
        "fit_scatter", "fit_violin", "shap_effects"}
    # fixed drawing order, whatever the order asked for
    assert list(make_figures(reg, plot_type=["shap_values", "fit"]))[:2] == [
        "fit_scatter", "fit_violin"]
    everything = make_figures(reg, plot_type="all")
    assert {"parameters:estimator__regressor__path_smooth", "dependence:a",
            "dependence:b", "interaction_effects",
            "interaction_values:a:b"} <= set(everything)
    # 'all' skips what does not apply instead of failing
    plain = make_figures(reg_plain, plot_type="all")
    assert not any(k.startswith("interaction") for k in plain)
    assert "dependence:a" in plain


def test_plot_type_errors(reg, reg_plain):
    with pytest.raises(ValueError, match="Unknown plot_type"):
        make_figures(reg, plot_type="nope")
    with pytest.raises(ValueError, match="Unknown plot_type"):
        make_figures(reg, plot_type=["fit", "nope"])
    with pytest.raises(ValueError, match="shap_interactions=True"):
        make_figures(reg_plain, plot_type="interaction_values")
    # nothing is drawn when the arguments are wrong
    before = len(plt.get_fignums())
    with pytest.raises(ValueError):
        make_figures(reg, plot_type=["fit", "nope"])
    assert len(plt.get_fignums()) == before


def test_figsize(reg):
    one = make_figures(reg, plot_type=["fit", "shap_effects"], figsize=(5, 3))
    for fig, _ in one.values():
        assert tuple(fig.get_size_inches()) == (5, 3)
    some = make_figures(reg, plot_type=["fit", "shap_effects"],
                        figsize={"fit": (6, 2)})
    assert tuple(some["fit_scatter"][0].get_size_inches()) == (6, 2)
    default = make_figures(reg, plot_type="shap_effects")
    assert tuple(some["shap_effects"][0].get_size_inches()) == tuple(
        default["shap_effects"][0].get_size_inches())
    for bad in ((5,), (0, 3), "big", {"nope": (5, 3)}, {"fit": 5}):
        with pytest.raises(ValueError, match="figsize"):
            make_figures(reg, figsize=bad)


def test_plot_kwargs(reg):
    figs = make_figures(reg, plot_type="fit",
                        plot_kwargs={"fit_scatter": {"color": "red", "alpha": 0.5}})
    points = figs["fit_scatter"][1].collections[0]
    assert tuple(points.get_facecolor()[0][:3]) == to_rgba("red")[:3]
    for bad in ({"nope": {}}, {"fit_scatter": "red"}, {"fit": {}}):
        with pytest.raises(ValueError, match="plot_kwargs"):
            make_figures(reg, plot_type="fit", plot_kwargs=bad)


def test_call_lets_user_arguments_override_defaults():
    seen = {}

    def fn(*args, **kwargs):
        seen.update(args=args, kwargs=kwargs)

    _call(fn, {"color": "red"}, 1, 2, color="blue", alpha=0.5)
    assert seen == {"args": (1, 2), "kwargs": {"color": "red", "alpha": 0.5}}


def test_classes_selection(clf, reg):
    both = make_figures(clf, plot_type="shap_effects")
    assert set(both) == {"shap_effects:class_0", "shap_effects:class_1"}
    one = make_figures(clf, plot_type="shap_effects", classes=[1])
    assert set(one) == {"shap_effects:class_1"}
    with pytest.raises(ValueError, match="Unknown classes"):
        make_figures(clf, classes=[7])
    with pytest.raises(ValueError, match="classification"):
        make_figures(reg, classes=[1])
    assert {"fit_confusion", "fit_violin"} <= set(make_figures(clf, plot_type="fit"))


@pytest.mark.parametrize("correction, column", [
    (None, "p_value"), (False, "p_value"), (True, "p_value_bonferroni"),
    ("bonferroni", "p_value_bonferroni"), ("holm", "p_value_holm"),
    ("fdr_bh", "p_value_fdr_bh")])
def test_effect_figure_shows_the_table_p_values(reg_plain, correction, column):
    """The p values in the figure are those of effect_sizes_."""
    from ncvgbdt.format import format_p
    figs = make_figures(reg_plain, plot_type="shap_effects",
                        multiple_comparison_correction=correction)
    shown = sorted(t.get_text().split("|")[1] for t in figs["shap_effects"][1].texts)
    expected = sorted(format_p(p) for p in reg_plain.effect_sizes_[column])
    assert shown == expected


def test_interaction_figure_shows_the_table_p_values(reg):
    figs = make_figures(reg, plot_type="interaction_effects",
                        multiple_comparison_correction="holm")
    shown = sorted(t.get_text().split("\n")[1] for t in figs["interaction_effects"][1].texts)
    from ncvgbdt.format import format_p
    expected = sorted(format_p(p) for p in reg.interaction_effects_["p_value_holm"])
    assert shown == expected


def test_correction_argument_is_validated(reg_plain):
    for bad in ("nope", 2, "Holm"):
        with pytest.raises(ValueError, match="multiple_comparison_correction"):
            make_figures(reg_plain, multiple_comparison_correction=bad)


def test_shap_values_style_and_correction(reg_plain):
    graph = make_figures(reg_plain, plot_type="shap_values",
                         shap_values_style="graph",
                         multiple_comparison_correction=True)
    assert set(graph) == {"shap_values"}
    with pytest.raises(ValueError, match="shap_values_style"):
        make_figures(reg_plain, shap_values_style="nope")


def test_saving_formats_and_dpi(reg, tmp_path):
    out = tmp_path / "new" / "dir"            # created on demand
    figs = make_figures(reg, plot_type="fit", output_dir=out,
                        fig_format=["png", "svg", "pdf"], dpi=50)
    assert sorted(p.name for p in out.iterdir()) == sorted(
        f"{n}.{ext}" for n in figs for ext in ("png", "svg", "pdf"))
    low = plt.imread(out / "fit_scatter.png")
    save_figures(figs, tmp_path / "hi", "png", dpi=100)
    high = plt.imread(tmp_path / "hi" / "fit_scatter.png")
    assert abs(high.shape[0] / low.shape[0] - 2) < 0.05    # dpi sets the pixels
    # no files for a single format request other than the ones asked for
    only = make_figures(reg, plot_type="fit", output_dir=tmp_path / "one")
    assert {p.suffix for p in (tmp_path / "one").iterdir()} == {".png"}
    assert len(only) == 2


def test_saving_errors(reg, tmp_path):
    for bad in ("jpg", ["png", "tiff"], []):
        with pytest.raises(ValueError, match="fig_format"):
            make_figures(reg, plot_type="fit", output_dir=tmp_path, fig_format=bad)
    for bad in (0, -5, "high", True):
        with pytest.raises(ValueError, match="dpi"):
            make_figures(reg, plot_type="fit", output_dir=tmp_path, dpi=bad)
    assert list(tmp_path.iterdir()) == []


def test_edit_then_save(reg, tmp_path):
    figs = make_figures(reg, plot_type="shap_effects")
    fig, ax = figs["shap_effects"]
    ax.set_title("edited title")
    paths = save_figures(figs, tmp_path, ["png", "pdf"], dpi=80)
    assert sorted(p.rsplit(".", 1)[-1] for p in paths) == ["pdf", "png"]
    assert all(os.path.exists(p) for p in paths)
    assert ax.get_title() == "edited title"


def test_save_figures_keeps_names_apart(tmp_path):
    """Names that become the same file name must not overwrite each other."""
    fig_a, ax_a = plt.subplots()
    fig_b, ax_b = plt.subplots()
    paths = save_figures({"a:b": (fig_a, ax_a), "a__b": (fig_b, ax_b)}, tmp_path)
    assert len(set(paths)) == 2 and len(list(tmp_path.iterdir())) == 2


# --- labels, texts, font sizes and the p-value formatter ------------------------

ALL_TYPES = ["fit", "summary", "shap_effects", "shap_values", "dependence",
             "interaction_effects"]


def _all_text(figs):
    """Every title, axis label and in-plot text of the figures, by name."""
    out = {}
    for name, (fig, ax) in figs.items():
        items = [fig_ax.get_title() for fig_ax in fig.axes]
        items += [fig_ax.get_xlabel() for fig_ax in fig.axes]
        items += [fig_ax.get_ylabel() for fig_ax in fig.axes]
        items += [t.get_text() for fig_ax in fig.axes for t in fig_ax.texts]
        items += [t.get_text() for fig_ax in fig.axes
                  for t in fig_ax.get_xticklabels() + fig_ax.get_yticklabels()]
        out[name] = items
    return out


def test_empty_options_change_nothing(reg):
    plain = _all_text(make_figures(reg, plot_type=ALL_TYPES))
    plt.close("all")
    empty = _all_text(make_figures(reg, plot_type=ALL_TYPES, texts={}, fontsizes={},
                                   labels={}, format_p=None))
    assert plain == empty


def test_labels_replace_predictor_names_but_not_keys(reg):
    figs = make_figures(reg, plot_type=ALL_TYPES, labels={"a": "Alpha score"})
    assert {"dependence:a", "dependence:b"} <= set(figs)          # original names
    assert "dependence:Alpha score" not in figs
    ticks = [t.get_text() for t in figs["shap_effects"][1].get_yticklabels()]
    assert "Alpha score" in ticks and "a" not in ticks and "b" in ticks
    assert figs["dependence:a"][1].get_xlabel() == "Alpha score"
    cells = [t.get_text() for t in figs["interaction_effects"][1].get_xticklabels()]
    assert "Alpha score" in cells
    beeswarm = [t.get_text() for t in figs["shap_values"][1].get_yticklabels()]
    assert "Alpha score" in beeswarm
    # only names changed: the numbers in the figure are the same
    plt.close("all")
    base = make_figures(reg, plot_type="shap_effects")
    again = make_figures(reg, plot_type="shap_effects", labels={"a": "Alpha score"})
    assert [t.get_text() for t in base["shap_effects"][1].texts] == [
        t.get_text() for t in again["shap_effects"][1].texts]


def test_labels_errors(reg):
    with pytest.raises(ValueError, match="unknown predictors"):
        make_figures(reg, labels={"nope": "x"})
    with pytest.raises(ValueError, match="ambiguous"):
        make_figures(reg, labels={"a": "b"})                      # same as predictor b
    with pytest.raises(ValueError, match="ambiguous"):
        make_figures(reg, labels={"a": "X", "b": "X"})
    with pytest.raises(ValueError, match="dict"):
        make_figures(reg, labels=["a"])


def test_texts_scoping_placeholders_and_precedence(reg):
    figs = make_figures(
        reg, plot_type=["shap_effects", "dependence", "fit"],
        texts={"*": {"title": "ALL", "subtitle": "n = {target}"},
               "dependence": {"title": "Effect of {feature} on {target}",
                              "xlabel": "{feature} (z)"},
               "dependence:b": {"title": "Exact"},
               "shap_effects": {"title": "", "ylabel": "{unknown}"}})
    assert figs["dependence:a"][1].get_title() == "Effect of a on y"
    assert figs["dependence:a"][1].get_xlabel() == "a (z)"
    assert figs["dependence:b"][1].get_title() == "Exact"          # exact name wins
    assert figs["fit_scatter"][1].get_title() == "ALL"             # '*' applies
    assert figs["shap_effects"][1].get_title() == ""               # '' hides
    assert figs["shap_effects"][1].get_ylabel() == "{unknown}"     # unknown stays
    subs = [t.get_text() for t in figs["fit_scatter"][1].texts]
    assert "n = y" in subs


def test_default_subtitle_is_the_rest_of_the_title(reg):
    plain = make_figures(reg, plot_type="shap_effects")["shap_effects"][1].get_title()
    first, _, rest = plain.partition("\n")
    assert rest                                               # two-line default title
    plt.close("all")
    new = make_figures(reg, plot_type="shap_effects",
                       texts={"shap_effects": {"title": "My title"}})["shap_effects"][1]
    assert new.get_title() == "My title"
    assert rest in [t.get_text() for t in new.texts]          # old second line kept
    plt.close("all")
    only_sub = make_figures(reg, plot_type="shap_effects",
                            texts={"shap_effects": {"subtitle": "S"}})["shap_effects"][1]
    assert only_sub.get_title() == first and "S" in [t.get_text() for t in only_sub.texts]


def test_texts_on_figures_with_several_axes(reg):
    fig, ax = make_figures(reg, plot_type="fit",
                           texts={"fit_violin": {"title": "T", "xlabel": "X", "ylabel": "Y"}}
                           )["fit_violin"]
    assert isinstance(ax, np.ndarray) and len(ax) == 2
    assert ax[0].get_title() == "T" and ax[1].get_title() == ""
    assert ax[1].get_xlabel() == "X"
    assert [a.get_ylabel() for a in ax] == ["Y", "Y"]


def test_texts_and_fontsizes_errors(reg):
    for bad in ({"nope": {"title": "x"}}, {"*": {"colour": "x"}}, {"*": {"title": 3}},
                {"*": "title"}, ["*"]):
        with pytest.raises(ValueError, match="texts"):
            make_figures(reg, texts=bad)
    for bad in ({"heading": 12}, {"title": 0}, {"title": "big"}, {"title": True}, [12]):
        with pytest.raises(ValueError, match="fontsizes"):
            make_figures(reg, fontsizes=bad)
    # a figure name is accepted if it starts with a known figure kind
    make_figures(reg, plot_type="dependence", texts={"dependence:a": {"title": "A"}})


def test_fontsizes(reg):
    figs = make_figures(reg, plot_type=["shap_effects", "dependence"],
                        fontsizes={"title": 14, "label": 12, "tick": 7, "annotation": 6},
                        texts={"shap_effects": {"subtitle": "sub"}})
    ax = figs["dependence:a"][1]
    assert ax.title.get_fontsize() == 14
    assert ax.xaxis.label.get_fontsize() == 12 and ax.yaxis.label.get_fontsize() == 12
    assert all(t.get_fontsize() == 7 for t in ax.get_xticklabels())
    bars = figs["shap_effects"][1]
    sizes = {t.get_text(): t.get_fontsize() for t in bars.texts}
    assert sizes["sub"] == 10                                # subtitle keeps its own size
    assert all(v == 6 for k, v in sizes.items() if k != "sub")   # p-value texts
    # sizes that are not given keep their defaults
    other = make_figures(reg, plot_type="dependence", fontsizes={"tick": 7})
    assert other["dependence:a"][1].xaxis.label.get_fontsize() == 10


def test_subtitle_and_title_sizes_are_separate(reg):
    ax = make_figures(reg, plot_type="shap_effects",
                      fontsizes={"title": 15, "subtitle": 8})["shap_effects"][1]
    assert ax.title.get_fontsize() == 15
    assert [t.get_fontsize() for t in ax.texts if t.get_text().startswith("mean(")] == [8]


def test_format_p_callable_is_used_for_every_p_value(reg):
    seen = []

    def mine(p):
        seen.append(p)
        return "P*" if p < 0.05 else "ns"

    figs = make_figures(reg, plot_type=["fit", "shap_effects", "interaction_effects"],
                        format_p=mine)
    effect_texts = [t.get_text() for t in figs["shap_effects"][1].texts]
    assert all(txt.endswith(("|P*", "|ns")) for txt in effect_texts)
    cells = [t.get_text().split("\n")[1] for t in figs["interaction_effects"][1].texts]
    assert set(cells) <= {"P*", "ns"} and len(cells) == 4      # 2 x 2 matrix
    # the MAE and R2 texts of the predicted-vs-true figure carry p values too
    scatter = " ".join(t.get_text() for t in figs["fit_scatter"][1].texts)
    assert scatter.count("|P*") + scatter.count("|ns") == 2
    assert all(isinstance(x, float) for x in seen)
    assert len(seen) >= 2 + 4 + 2        # effects, matrix cells, MAE and R2 texts


def test_format_p_gets_nan_for_a_single_split(reg_tt):
    seen = []

    def mine(p):
        seen.append(p)
        return "n/a" if np.isnan(p) else f"p={p:.2f}"

    figs = make_figures(reg_tt, plot_type="shap_effects", format_p=mine)
    assert seen and all(np.isnan(x) for x in seen)
    assert all(t.get_text().endswith("|n/a") for t in figs["shap_effects"][1].texts)


def test_format_p_errors(reg):
    with pytest.raises(ValueError, match="format_p"):
        make_figures(reg, format_p="p")
    with pytest.raises(TypeError, match="must return a string"):
        make_figures(reg, plot_type="shap_effects", format_p=lambda p: 3)


def test_class_placeholder_per_class(clf):
    figs = make_figures(clf, plot_type="shap_effects",
                        texts={"shap_effects": {"title": "Class {class}"}})
    assert figs["shap_effects:class_0"][1].get_title() == "Class 0"
    assert figs["shap_effects:class_1"][1].get_title() == "Class 1"


# --- the integrated summary figure ------------------------------------------------------

@pytest.fixture(scope="module")
def reg_cat(data):
    """Continuous and target-encoded predictors, with interaction values."""
    return NCVGBDTRegressor(x_con_names=["a", "b"], x_cat_mult_names=["c"],
                            shap_interactions=True, **FAST).fit(data, "y", groups="pid")


@pytest.fixture(scope="module")
def multi_inter(data):
    d = data.assign(multi=pd.cut(data.a + 0.5 * data.c, [-99, 0, 1.5, 99], labels=False))
    return NCVGBDTClassifier(x_con_names=["a", "b"], shap_interactions=True,
                             **FAST).fit(d, "multi", groups="pid")


def _rows(fig_axes):
    """{row y: (name text, p text)} from the label column of a summary figure."""
    ax = fig_axes[1]["labels"]
    names = {round(t.get_position()[1]): t.get_text()
             for t in ax.texts if t.get_fontsize() == 10}
    ps = {round(t.get_position()[1]): t.get_text()
          for t in ax.texts if t.get_fontsize() == 9}
    return {y: (names[y], ps[y]) for y in names}


def _bar_widths(ax):
    """{row y: width} of the importance bars (zebra stripes have height 1)."""
    return {round(r.get_y() + r.get_height() / 2): r.get_width()
            for r in ax.patches if abs(r.get_height() - 0.55) < 1e-9}


def _diamonds(ax):
    from matplotlib.collections import PathCollection
    out = {}
    for c in ax.collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()) == 1:
            x, y = c.get_offsets()[0]
            out[round(y)] = x
    return out


def test_summary_has_named_axes(reg):
    figs = make_figures(reg, plot_type="summary")
    assert set(figs) == {"summary"}
    fig, axes = figs["summary"]
    assert isinstance(fig, Figure) and _is_axes(axes)
    assert list(axes) == ["frame", "labels", "swarm", "bars", "direction"]


def test_summary_shows_the_table_values(reg_cat):
    from ncvgbdt.format import format_p
    fig_axes = make_figures(reg_cat, plot_type="summary")["summary"]
    es = reg_cat.effect_sizes_.sort_values("effect", ascending=False).reset_index(drop=True)
    rows = _rows(fig_axes)
    ys = sorted(rows, reverse=True)                       # top row first
    assert [rows[y][0] for y in ys] == list(es["feature"])   # sorted by effect
    for y, (_, r) in zip(ys, es.iterrows()):
        assert rows[y][1].startswith(format_p(r["p_value"]))      # p value by the name
    bars = fig_axes[1]["bars"]
    widths, nulls = _bar_widths(bars), _diamonds(bars)
    for y, (_, r) in zip(ys, es.iterrows()):
        assert widths[y] == pytest.approx(r["effect"])
        assert nulls[y] == pytest.approx(r["effect_shuffled"])
    texts = [t.get_text() for t in bars.texts]
    for _, r in es.iterrows():
        assert f"{r['effect']:.2f}  {r['effect_share']:.0f}%" in texts
    direction = {round(t.get_position()[1]): t.get_text()
                 for t in fig_axes[1]["direction"].texts}
    for y, (_, r) in zip(ys, es.iterrows()):
        expected = "\u2014" if np.isnan(r["slope_per_sd"]) else f"{r['slope_per_sd']:+.2f}/SD"
        assert direction[y] == expected
    # the target-encoded predictor has no direction
    assert direction[ys[list(es["feature"]).index("c")]] == "\u2014"


@pytest.mark.parametrize("correction, column", [
    (None, "p_value"), ("holm", "p_value_holm"), ("fdr_bh", "p_value_fdr_bh"),
    ("bonferroni", "p_value_bonferroni")])
def test_summary_shows_the_chosen_correction(reg_cat, correction, column):
    from ncvgbdt.format import format_p
    fig_axes = make_figures(reg_cat, plot_type="summary",
                            multiple_comparison_correction=correction)["summary"]
    es = reg_cat.effect_sizes_.set_index("feature")
    for _, (name, ptext) in _rows(fig_axes).items():
        assert ptext.startswith(format_p(es.loc[name, column]))
    note = fig_axes[1]["frame"].get_title()
    if correction:
        assert {"bonferroni": "Bonferroni", "holm": "Holm",
                "fdr_bh": "Benjamini-Hochberg"}[correction] in note
    else:
        assert "adjusted" not in note


def test_summary_other_row_follows_shap_additivity(reg_cat):
    """max_display=1: the rest is one row whose effect is that of the summed SHAP
    values (SHAP values add up)."""
    es = reg_cat.effect_sizes_.sort_values("effect", ascending=False)
    top, others = es["feature"].iloc[0], list(es["feature"].iloc[1:])
    figs = make_figures(reg_cat, plot_type="summary",
                        plot_kwargs={"summary": {"max_display": 1}})
    fig_axes = figs["summary"]
    rows = _rows(fig_axes)
    assert rows[1][0] == top and rows[0] == (f"other ({len(others)})", "")
    sv = reg_cat.shap_values_
    per_fold = (sv[sv["feature"].isin(others)].groupby(["fold", "row"])["shap_value"]
                .sum().abs().groupby("fold").mean())
    assert _bar_widths(fig_axes[1]["bars"])[0] == pytest.approx(per_fold.mean())
    assert "2 more predictors summed in 'other'" in fig_axes[1]["frame"].get_title()


def test_summary_never_hides_a_single_predictor(reg_cat):
    # three predictors, max_display=2: showing 'other (1)' would hide nothing useful
    fig_axes = make_figures(reg_cat, plot_type="summary",
                            plot_kwargs={"summary": {"max_display": 2}})["summary"]
    names = [v[0] for v in _rows(fig_axes).values()]
    assert len(names) == 3 and not any(n.startswith("other") for n in names)


def test_summary_panels_and_switches(reg_cat):
    from matplotlib.container import ErrorbarContainer
    from matplotlib.collections import PathCollection
    only = make_figures(reg_cat, plot_type="summary",
                        plot_kwargs={"summary": {"panels": ["bars"]}})["summary"][1]
    assert list(only) == ["frame", "labels", "bars"]
    bars = make_figures(reg_cat, plot_type="summary", plot_kwargs={"summary": {
        "panels": ["bars"], "show_ci": False, "show_null": False}})["summary"][1]["bars"]
    assert not any(isinstance(c, ErrorbarContainer) for c in bars.containers)
    assert not any(isinstance(c, PathCollection) for c in bars.collections)
    full = make_figures(reg_cat, plot_type="summary",
                        plot_kwargs={"summary": {"panels": ["bars"]}})["summary"][1]["bars"]
    assert any(isinstance(c, ErrorbarContainer) for c in full.containers)
    stars = make_figures(reg_cat, plot_type="summary", plot_kwargs={"summary": {"stars": False}}
                         )["summary"]
    assert not any("*" in ptext for _, ptext in _rows(stars).values())
    partner = make_figures(reg_cat, plot_type="summary", plot_kwargs={
        "summary": {"panels": ["bars", "partner"]}})["summary"][1]["partner"]
    assert partner.texts and all(t.get_text().startswith("x ") for t in partner.texts)


def test_summary_kwargs_errors(reg_cat, reg_plain):
    for bad in ({"nope": 1}, {"max_display": 0}, {"max_display": 2.5}, {"panels": []},
                {"panels": ["bars", "bars"]}, {"panels": ["x"]}, {"panels": "bars"},
                {"show_ci": "yes"}, {"alpha": 0}, {"alpha": 1.5}, {"cmap": "not_a_cmap"},
                {"colors": "red"}, {"colors": {"nope": "red"}},
                {"colors": {"significant": "not-a-colour"}}):
        with pytest.raises(ValueError):
            make_figures(reg_cat, plot_type="summary", plot_kwargs={"summary": bad})
    with pytest.raises(ValueError, match="shap_interactions=True"):
        make_figures(reg_plain, plot_type="summary",
                     plot_kwargs={"summary": {"panels": ["partner"]}})


def test_summary_colours_categorical_predictors_grey(reg_cat):
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_rgba
    fig_axes = make_figures(reg_cat, plot_type="summary")["summary"]
    es = reg_cat.effect_sizes_.sort_values("effect", ascending=False).reset_index(drop=True)
    y_of = {f: len(es) - 1 - i for i, f in enumerate(es["feature"])}
    colours = {}
    for c in fig_axes[1]["swarm"].collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()) > 1:
            colours[round(np.mean(c.get_offsets()[:, 1]))] = np.unique(
                np.round(c.get_facecolor()[:, :3], 3), axis=0)       # RGB, alpha ignored
    grey = np.round(to_rgba("#8c8c8c")[:3], 3)
    assert (colours[y_of["c"]] == grey).all() and len(colours[y_of["c"]]) == 1
    assert len(colours[y_of["a"]]) > 5                       # a continuous colour scale


def test_summary_single_split_has_no_intervals_or_p_values(reg_tt):
    from matplotlib.container import ErrorbarContainer
    fig_axes = make_figures(reg_tt, plot_type="summary")["summary"]
    assert all(ptext == "n/a" for _, ptext in _rows(fig_axes).values())
    bars = fig_axes[1]["bars"]
    assert not any(isinstance(c, ErrorbarContainer) for c in bars.containers)
    assert "single train-test split" in fig_axes[1]["frame"].get_title()


def test_summary_with_labels_texts_fontsizes_and_format_p(reg_cat):
    figs = make_figures(
        reg_cat, plot_type="summary", labels={"a": "Alpha score"},
        format_p=lambda p: "PP", fontsizes={"annotation": 6},
        texts={"summary": {"title": "My summary", "subtitle": "my note", "xlabel": "importance!"}})
    fig, axes = figs["summary"]
    assert axes["frame"].get_title().startswith("My summary")
    assert "my note" in [t.get_text() for t in axes["frame"].texts]
    assert axes["bars"].get_xlabel() == "importance!"
    names = [t.get_text() for t in axes["labels"].texts]
    assert "Alpha score" in names and "a" not in names
    ptexts = [t.get_text() for t in axes["labels"].texts if t.get_text().startswith("PP")]
    assert len(ptexts) == 3
    assert all(t.get_fontsize() == 6 for t in axes["labels"].texts)
    assert "summary" in figs                                  # keys keep original names


def test_summary_class_figures(clf, multi_inter):
    binary = make_figures(clf, plot_type="summary")
    assert set(binary) == {"summary:class_1"}                  # the positive class only
    axes = binary["summary:class_1"][1]
    assert "log-odds" in axes["bars"].get_xlabel()
    assert "(class: 1)" in axes["frame"].get_title()
    multi = make_figures(multi_inter, plot_type="summary")
    assert set(multi) == {"summary:class_0", "summary:class_1", "summary:class_2"}
    only = make_figures(multi_inter, plot_type="summary", classes=[2],
                        plot_kwargs={"summary": {"panels": ["bars", "partner"]}})
    assert set(only) == {"summary:class_2"}
    assert "(class: 2)" in only["summary:class_2"][1]["frame"].get_title()
    assert only["summary:class_2"][1]["partner"].texts


def test_summary_figsize_and_save(reg_cat, tmp_path):
    figs = make_figures(reg_cat, plot_type="summary", figsize={"summary": (9, 4)},
                        output_dir=tmp_path, fig_format=["png", "svg"])
    assert tuple(figs["summary"][0].get_size_inches()) == (9, 4)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["summary.png", "summary.svg"]


def test_summary_colour_scheme_can_be_changed(reg_cat):
    from matplotlib.colors import to_hex, to_rgba
    figs = make_figures(reg_cat, plot_type="summary", plot_kwargs={"summary": {
        "colors": {"significant": "#ff0000", "not_significant": "#00ff00",
                   "null": "#0000ff", "categorical": "#ffff00", "stripe": "#eeeeee",
                   "text": "#123456", "muted": "#abcdef"}}})
    axes = figs["summary"][1]
    es = reg_cat.effect_sizes_.sort_values("effect", ascending=False).reset_index(drop=True)
    y_of = {f: len(es) - 1 - i for i, f in enumerate(es["feature"])}
    # bars: significant vs. not, by the p value of the table
    bars = {round(r.get_y() + r.get_height() / 2): to_hex(r.get_facecolor())
            for r in axes["bars"].patches if abs(r.get_height() - 0.55) < 1e-9}
    for _, r in es.iterrows():
        assert bars[y_of[r["feature"]]] == ("#ff0000" if r["p_value"] < 0.05 else "#00ff00")
    # diamonds, categorical points, row shading, text colours
    from matplotlib.collections import PathCollection
    diamonds = [c for c in axes["bars"].collections if isinstance(c, PathCollection)]
    assert all(to_hex(c.get_edgecolor()[0]) == "#0000ff" for c in diamonds)
    swarm = {round(np.mean(c.get_offsets()[:, 1])): c for c in axes["swarm"].collections
             if isinstance(c, PathCollection) and len(c.get_offsets()) > 1}
    assert np.allclose(swarm[y_of["c"]].get_facecolor()[:, :3], to_rgba("#ffff00")[:3])
    stripes = [r for r in axes["labels"].patches if abs(r.get_height() - 1.0) < 1e-9]
    assert stripes and all(to_hex(r.get_facecolor()) == "#eeeeee" for r in stripes)
    name_colours = {t.get_text(): to_hex(t.get_color())
                    for t in axes["labels"].texts if t.get_fontsize() == 10}
    for _, r in es.iterrows():
        assert name_colours[r["feature"]] == ("#123456" if r["p_value"] < 0.05 else "#abcdef")


def test_summary_cmap_changes_the_beeswarm_colours(reg_cat):
    from matplotlib.collections import PathCollection

    def colours(cmap):
        axes = make_figures(reg_cat, plot_type="summary",
                            plot_kwargs={"summary": {"cmap": cmap}})["summary"][1]
        biggest = max((c for c in axes["swarm"].collections if isinstance(c, PathCollection)),
                      key=lambda c: len(np.unique(np.round(c.get_facecolor(), 3), axis=0)))
        return np.round(biggest.get_facecolor()[:, :3], 3)

    assert not np.allclose(colours("viridis"), colours("plasma"))
