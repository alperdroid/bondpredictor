"""Real-time regimes and the weighted combination of the models."""

import numpy as np
import pandas as pd

from bondpredictor.inflation import regime_study, regimes
from bondpredictor.inflation.cli import build_parser


def _panel(T=160, M=6, h=3, seed=0, noise=None):
    """Forecasts of ``M`` models with different noise levels around an outcome, by monthly origin."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000-01", periods=T, freq="M")
    y = pd.Series(np.cumsum(rng.normal(0, 0.3, T)) + 2.0, index=idx)
    noise = np.linspace(0.2, 2.0, M) if noise is None else np.asarray(noise)
    F = pd.DataFrame(y.to_numpy()[:, None] + rng.normal(0, 1, (T, M)) * noise, index=idx, columns=[f"m{i}" for i in range(M)])
    return F, y, h


def test_scores_use_only_errors_whose_outcome_is_known():
    F, y, h = _panel()
    E2 = regimes.squared_errors(F, y)
    base = regimes.past_scores(E2, h, window=None)
    t = 100
    later = E2.copy()
    later[t - h + 1:] *= 50.0  # errors of forecasts whose target is not yet published at origin t
    assert np.allclose(regimes.past_scores(later, h, window=None)[t], base[t])
    earlier = E2.copy()
    earlier[t - h] *= 50.0  # the newest error that is known at t
    assert not np.allclose(regimes.past_scores(earlier, h, window=None)[t], base[t])
    assert np.isnan(base[regimes.MIN_OBS + h - 2]).all() and np.isfinite(base[regimes.MIN_OBS + h - 1]).all()
    assert np.allclose(base[t], E2[:t - h + 1].mean(axis=0))
    assert np.allclose(regimes.past_scores(E2, h, window=24)[t], E2[t - h - 23:t - h + 1].mean(axis=0))


def test_the_worst_share_is_left_out_and_unscored_models_stay_in():
    scores = np.array([[1.0, 4.0, 2.0, 3.0, np.nan, 0.5, 9.0, 0.7]])
    Fv = np.ones((1, 8))
    assert regimes.kept(scores, Fv, 0.25)[0].tolist() == [True, True, True, True, True, True, False, True]  # 7 scored: one out
    assert regimes.kept(scores, Fv, 0.5)[0].tolist() == [True, False, True, False, True, True, False, True]
    assert regimes.kept(np.full((1, 8), np.nan), Fv, 0.5)[0].all()
    missing = Fv.copy()
    missing[0, 6] = np.nan  # no forecast: not counted, and the next worst goes
    assert regimes.kept(scores, missing, 0.25)[0].tolist() == [True, False, True, True, True, True, False, True]


def test_weighted_combination_leaves_out_the_worst_and_weights_by_accuracy():
    F, y, h = _panel(M=8)
    f, W = regimes.weighted_combination(F, y, h)
    assert np.allclose(W.sum(axis=1), 1.0)
    early = W.iloc[5]
    assert np.allclose(early, 1 / 8) and np.isclose(f.iloc[5], F.iloc[5].mean())  # no record yet: the plain mean
    late = W.iloc[-1]
    assert (late == 0).sum() == 2 and set(late[late == 0].index) == {"m6", "m7"}  # the two noisiest of eight
    assert late["m0"] == late.max() and late["m0"] > 3 * late["m5"]
    scores = regimes.past_scores(regimes.squared_errors(F, y), h, window=None)[-1]
    kept = late[late > 0]
    assert np.allclose(kept / kept.sum(), (1 / scores[:6]) / (1 / scores[:6]).sum())
    # nothing after the origin, and no outcome published after it, moves the forecast made at that origin
    y2, F2 = y.copy(), F.copy()
    y2.iloc[100 - h + 1:] += 5.0
    F2.iloc[101:] += 3.0
    assert np.isclose(regimes.weighted_combination(F2, y2, h)[0].iloc[100], f.iloc[100])
    err = lambda x: float(((x - y) ** 2).iloc[60:].mean())
    assert err(f) < err(regimes.median(F)) < err(F["m7"])


def test_combinations_that_learn_do_not_look_ahead():
    F, y, h = _panel(T=200, M=5, h=6)
    y2 = y.copy()
    y2.iloc[150 - h + 1:] += 4.0
    R = {"levels": regimes.threshold_regimes(pd.DataFrame({"pi": y, "pi_d12": 0.0, "pi_vol": 1.0}), first="2000-01")}
    a, b = regimes.schemes(F, y, h, R), regimes.schemes(F, y2, h, R)
    assert a.shape[1] > 25 and regimes.HEADLINE in a
    assert np.allclose(a.iloc[:151], b.iloc[:151], equal_nan=True)
    assert not np.allclose(a.iloc[151:], b.iloc[151:], equal_nan=True)


def test_trimmed_and_weighted_medians():
    idx = pd.period_range("2020-01", periods=1, freq="M")
    F = pd.DataFrame([[1.0, 2.0, 3.0, 10.0]], index=idx, columns=list("abcd"))
    scores = np.array([[1.0, 1.0, 1.0, 5.0]])
    assert regimes.trimmed_median(F, scores, 0.25).iloc[0] == 2.0  # d is out
    assert regimes.median(F).iloc[0] == 2.5
    assert regimes.best_model(F, np.array([[2.0, 1.5, 3.0, 5.0]])).iloc[0] == 2.0
    assert regimes.weighted_median(F, np.array([[1.0, 1.0, 0.1, 1.0]])).iloc[0] == 3.0  # c carries most of the weight
    assert np.isclose(regimes.inverse_mse(F, np.array([[1.0, 1.0, 1.0, 1e9]])).iloc[0], 2.0, atol=1e-6)
    assert np.isclose(regimes.inverse_mse(F, scores, share=0.25).iloc[0], 2.0)


def _two_regimes(n=240, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1960-01", periods=n, freq="M")
    high = ((np.arange(n) // 60) % 2).astype(bool)  # five calm years, five high years, ...
    pi = np.where(high, 10.0, 2.0) + rng.normal(0, 0.4, n)
    return pd.DataFrame({"pi": pi, "pi_d12": rng.normal(0, 0.3, n), "pi_vol": np.where(high, 6.0, 2.0) + rng.normal(0, 0.2, n)}, index=idx), high


def test_jump_and_markov_models_recover_two_regimes():
    X, high = _two_regimes()
    Z = ((X - X.mean()) / X.std()).to_numpy()
    mu = regimes.jump_fit([Z[:120], Z[120:]], K=2, penalty=2.0)
    assert mu[0, 0] < 0 < mu[1, 0]
    assert (regimes.jump_path(Z, mu, 2.0) == high).mean() > 0.98
    p0, A, mean, var = regimes.hmm_fit([Z], K=2)
    assert mean[0, 0] < 0 < mean[1, 0] and A[0, 0] > 0.9 and A[1, 1] > 0.9 and np.allclose(A.sum(axis=1), 1.0)
    alpha, _ = regimes._forward(regimes._gauss(Z, mean, var), A, p0)
    assert ((alpha[:, 1] > 0.5) == high).mean() > 0.98


def test_regimes_are_identified_with_data_up_to_each_month_only():
    X, high = _two_regimes(n=300)
    other = X.iloc[100:].copy() * 1.05
    for method in ("hmm", "jump"):
        full = regimes.identify({"A": X, "B": other}, method, first="1972-01", K=2)
        cut = pd.Period("1978-12", "M")
        short = regimes.identify({"A": X.loc[:cut], "B": other.loc[:cut]}, method, first="1972-01", K=2)
        a, b = full["A"].now.loc[:cut], short["A"].now.loc[:cut]
        assert a.notna().all().all() and np.allclose(a, b)
        lab = full["A"].labels()
        assert (lab.to_numpy().astype(bool) == high[X.index.get_indexer(lab.index)]).mean() > 0.95
        r = full["A"]
        assert len(r.starts) == len(r.past) == len(r.z) == len(r.centres) and r.starts[0] == pd.Period("1972-01", "M")
        assert all(p.index.max() < s for p, s in zip(r.past, r.starts))  # each relabelling covers the months before its fit
        assert r.centres[-1][0, 0] < 4 < r.centres[-1][1, 0]  # centres in the units of the inputs
    levels = regimes.identify({"A": X}, "levels", first="1972-01")["A"]
    lab = levels.labels()
    assert levels.now.shape[1] == 3 and ((lab == 2).to_numpy() == high[X.index.get_indexer(lab.index)]).all()  # above 4%


def test_regime_scores_use_the_errors_made_in_the_same_state():
    T, h = 200, 1
    idx = pd.period_range("2000-01", periods=T, freq="M")
    state = (np.arange(T) // 20) % 2
    y = pd.Series(0.0, index=idx)
    F = pd.DataFrame({"good_in_0": np.where(state == 0, 0.1, 2.0), "good_in_1": np.where(state == 0, 2.0, 0.1)}, index=idx)
    R = regimes.Regimes(pd.DataFrame(np.eye(2)[state], index=idx, columns=[0, 1]))
    S = regimes.past_scores(regimes.squared_errors(F, y), h, window=None, states=R.aligned(idx), shrink=1.0)
    t0, t1 = 185, 165  # an origin in state 1 and one in state 0, well after the first switch
    assert state[t0] == 1 and S[t0, 1] < S[t0, 0] and state[t1] == 0 and S[t1, 0] < S[t1, 1]
    plain = regimes.past_scores(regimes.squared_errors(F, y), h, window=None)
    assert abs(plain[t0, 0] - plain[t0, 1]) < abs(S[t0, 0] - S[t0, 1])
    best = regimes.best_model(F, S)
    assert (best.iloc[60:].abs() < 0.2).mean() > 0.9  # switching with the state picks the right model, bar the month of a switch


def test_history_is_put_in_front_and_live_weights_match_the_backtest():
    F, y, h = _panel(T=120, M=4)
    rw = y.shift(1).fillna(2.0)
    frames = {m: pd.DataFrame({"forecast": F[m], "rw": rw, "actual": y}) for m in F}
    late = {("US", h, m): r.iloc[60:] for m, r in frames.items()}
    early = {("US", h, m): r.iloc[:70] for m, r in frames.items()}  # ten origins overlap: the later run wins
    full = regimes.with_history(late, early)
    assert all(len(full[k]) == 120 and full[k].index.is_unique for k in full)
    bt, _ = regimes.weighted_backtest(full, start="2005-01", pool=tuple(F.columns))
    key = ("US", h, regimes.WEIGHTED)
    f, W = regimes.weighted_combination(F, y, h)
    assert bt[key].index.min() == pd.Period("2005-01", "M") and np.allclose(bt[key]["forecast"], f.loc["2005-01":])
    origin = F.index[-1]
    live = regimes.live_weights(full, "US", h, origin, pool=tuple(F.columns))
    assert np.allclose(live, W.iloc[-1]) and np.isclose(live.sum(), 1.0)
    nxt = regimes.live_weights(full, "US", h, origin + 1, pool=tuple(F.columns))  # one more outcome is known a month later
    assert np.isclose(nxt.sum(), 1.0) and (nxt == 0).sum() == 1
    only = regimes.live_weights(full, "US", h, origin, available=["m0", "m1", "m2"], pool=tuple(F.columns))
    assert only["m3"] == 0 and np.isclose(only.sum(), 1.0)


def test_latest_forecasts_get_the_weighted_combination(monkeypatch):
    F, y, h = _panel(T=120, M=5)
    monkeypatch.setattr(regimes, "LIVE_POOL", tuple(F.columns))
    results = {("UK", h, m): pd.DataFrame({"forecast": F[m], "rw": 2.0, "actual": y}) for m in F}
    live = {"m0": 3.0, "m1": 3.2, "m2": 2.8, "m3": 3.4, "m4": 9.0}
    latest = pd.DataFrame([{"country": "UK", "horizon": h, "model": m, "latest_print": str(F.index[-1]), "target_month": "2010-03",
                            "latest_yoy": 2.5, "forecast": v} for m, v in live.items()])
    table, weights = regimes.add_weighted(latest, results)
    row = table[table["model"] == regimes.WEIGHTED].iloc[0]
    assert weights.loc[weights["model"] == "m4", "weight"].iloc[0] == 0  # the noisiest model is left out
    assert np.isclose(weights["weight"].sum(), 1.0) and np.isclose(row["forecast"], (weights["weight"] * weights["forecast"]).sum())
    assert 2.8 < row["forecast"] < 3.4 and row["target_month"] == "2010-03"
    again, _ = regimes.add_weighted(table, results)  # running it twice does not add a second row
    assert (again["model"] == regimes.WEIGHTED).sum() == 1


def test_state_dependence_test_and_pooled_test():
    rng = np.random.default_rng(4)
    n = 400
    state = (np.arange(n) // 40) % 2
    R = np.eye(2)[state]
    same = rng.normal(0, 1, n)
    differs = rng.normal(0, 1, n) + np.where(state == 1, 1.0, -1.0)
    p_same, _ = regimes.conditional_ability(same, R, h=3)
    p_diff, means = regimes.conditional_ability(differs, R, h=3)
    assert p_same > 0.05 > p_diff and means[0] < 0 < means[1]
    idx = pd.period_range("2000-01", periods=n, freq="M")
    y = pd.Series(rng.normal(0, 1, n), index=idx)
    rw = pd.Series(0.0, index=idx)
    good, bad = y + rng.normal(0, 0.3, n), y + rng.normal(0, 1.0, n)
    m, p = regimes.pooled_test({("A", 3): (good, bad, y, rw, 3), ("B", 6): (good, bad, y, rw, 6)})
    assert m < 0 and p < 0.01
    assert regimes.pooled_test({("A", 3): (bad, good, y, rw, 3)})[1] > 0.99


def test_hindsight_ceilings_are_below_the_median_and_ordered():
    F, y, h = _panel(T=200, M=6)
    state = np.eye(2)[(np.arange(200) // 50) % 2]
    c = regimes.ceilings(F, y, h, state, start="2000-01")
    assert c["fixed weights"] <= c["best model"] + 1e-9 and c["weights by state"] <= c["fixed weights"] + 1e-9
    assert c["best model by state"] <= c["best model"] + 1e-9 and c["fixed weights"] < 1.0


def test_summary_and_the_adoption_rule():
    cells = {}
    for i, c in enumerate(("US", "UK")):
        for h in (3, 12):
            base = 0.8 + 0.02 * i
            t = pd.DataFrame({"all": {"Median": base, "Better": base * 0.97, "Mixed": base * 0.99, "n": 100},
                              "part1": {"Median": base, "Better": base * 0.96, "Mixed": base * 1.02, "n": 50},
                              "part2": {"Median": base, "Better": base * 0.98, "Mixed": base * 0.96, "n": 50}})
            cells[(c, h)] = t
    s = regime_study.summary(cells)
    assert np.isclose(s.loc["Better", "rel"], 0.97) and s.loc["Better", "wins"] == 4 and s.loc["Median", "wins"] == 0
    assert np.isclose(s.loc["Better", "h3"], 0.97) and np.isclose(s.loc["Better", "UK"], 0.97)
    assert regime_study.passes(s.loc["Better"]) and not regime_study.passes(s.loc["Mixed"]) and not regime_study.passes(s.loc["Median"])


def test_regimes_command_and_reweight_flag_are_registered():
    p = build_parser()
    args = p.parse_args(["regimes", "--out", "x.md"])
    assert args.out == "x.md" and args.jobs == 4 and callable(args.func)
    assert p.parse_args(["forecast", "--reweight"]).reweight is True


def test_driver_states_use_earlier_months_only():
    x = pd.Series([-2.0, -0.5, 0.0, 0.5, 0.6, np.nan], index=pd.period_range("2000-01", periods=6, freq="M"))
    assert regime_study.by_sign(x).tolist()[:5] == [0.0, 1.0, 1.0, 1.0, 2.0] and np.isnan(regime_study.by_sign(x).iloc[5])
    rng = np.random.default_rng(0)
    y = pd.Series(rng.normal(0, 1, 200), index=pd.period_range("1990-01", periods=200, freq="M"))
    t = regime_study.by_tercile(y, min_obs=60)
    assert t.iloc[:60].isna().all() and t.iloc[60:].notna().all()
    later = y.copy()
    later.iloc[150:] += 100.0  # what comes after a month cannot change its state
    assert t.iloc[:150].equals(regime_study.by_tercile(later, min_obs=60).iloc[:150])
    shares = t.dropna().value_counts(normalize=True)
    assert shares.min() > 0.2 and set(shares.index) == {0.0, 1.0, 2.0}
    k = 120
    lo, hi = y.iloc[:k].quantile(1 / 3), y.iloc[:k].quantile(2 / 3)
    assert t.iloc[k] == (2.0 if y.iloc[k] > hi else 0.0 if y.iloc[k] < lo else 1.0)


def test_driver_regimes_cover_policy_oil_stocks_and_the_vix():
    idx = pd.period_range("1965-01", periods=420, freq="M")
    rng = np.random.default_rng(2)
    def frame(policy):
        return pd.DataFrame({"pi": 3 + np.cumsum(rng.normal(0, 0.2, 420)), "pi_d12": rng.normal(0, 1.5, 420), "pi_vol": 2 + rng.random(420),
                             policy: rng.normal(0, 1.2, 420), "oil_yoy": rng.normal(5, 30, 420), "stocks_yoy": rng.normal(8, 20, 420)}, index=idx)
    frames = {"US": frame("fedfunds_d12"), "EA": frame("euribor3m_d12").drop(columns="stocks_yoy")}
    vix = pd.Series(15 + 10 * rng.random(300), index=idx[120:])
    X = regime_study.driver_inputs(frames, vix)
    assert X["EA"]["stocks"].equals(X["US"]["stocks"])  # US share prices stand in for the euro area
    assert list(X["US"].columns) == ["pi", "pi_d12", "pi_vol", "policy", "oil", "stocks", "vix"]
    regs = regime_study.driver_regimes(X, estimated=False)
    assert set(regs) == {"direction", "policy", "policy x direction", "oil", "stocks", "vix"}
    assert regs["policy x direction"]["US"].now.shape[1] == 9 and regs["policy"]["US"].now.shape[1] == 3
    lab = regs["policy x direction"]["US"].labels()
    pol, dirn = regs["policy"]["US"].labels().reindex(lab.index), regs["direction"]["US"].labels().reindex(lab.index)
    assert (lab == 3 * pol + dirn).all()
    assert regs["vix"]["US"].labels().index.min() == idx[120 + 60]  # five years of the VIX before its first state
    assert (regs["oil"]["US"].now.sum(axis=1) == 1).all()
    assert set(regime_study.driver_regimes(regime_study.driver_inputs(frames), estimated=False)) == {"direction", "policy", "policy x direction",
                                                                                                    "oil", "stocks"}


def test_bias_correction_uses_known_errors_only():
    F, y, h = _panel(T=160, M=3, h=6)
    f = F["m0"] - 1.0  # a forecast that is one point too low
    c = regimes.bias_corrected(f, y, h, shrink=1.0)
    assert np.allclose(c.iloc[:h], f.iloc[:h])  # no error is known yet
    assert abs(float((y - c).iloc[60:].mean())) < 0.2 < abs(float((y - f).iloc[60:].mean()))
    y2 = y.copy()
    y2.iloc[100 - h + 1:] += 9.0
    assert np.isclose(regimes.bias_corrected(f, y2, h, shrink=1.0).iloc[100], c.iloc[100])
    state = (np.arange(160) // 20) % 2
    g = F["m0"] + np.where(state == 0, -1.0, 1.0)  # too low in one state, too high in the other
    R = regimes.Regimes(pd.DataFrame(np.eye(2)[state], index=F.index, columns=[0, 1]))
    by_state = regimes.bias_corrected(g, y, h, R.aligned(F.index), shrink=1.0)
    plain = regimes.bias_corrected(g, y, h, shrink=1.0)
    err = lambda x: float(((y - x) ** 2).iloc[80:].mean())
    assert err(by_state) < err(plain) and err(by_state) < err(g)
