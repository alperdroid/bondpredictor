"""Inflation regimes and how the model combination should respond to them.

Two questions, both answered with what was known at each forecast origin:

1. **Which models to leave out of the median.**  A forecast made at origin
   ``j`` for horizon ``h`` can be scored at origin ``j + h``, so at origin
   ``k`` the errors of the origins up to ``k - h`` are known.  The trimmed
   median drops the models with the largest mean squared error over those
   errors (Aiolfi and Timmermann 2006; Stock and Watson 2004).  A second
   version lets a test decide how many to drop: the model confidence set of
   Hansen, Lunde and Nason (2011), used for trimming by Samuels and Sekkel
   (2017).

2. **Whether to shift between models with the regime.**  Regimes are
   identified in real time from three inputs (the level of y/y inflation,
   its change over a year, the volatility of monthly changes), pooled over
   the economies so that "high inflation" means the same thing everywhere,
   in three ways: fixed thresholds on the level, a hidden Markov model with
   filtered probabilities (Hamilton 1989), and a statistical jump model
   (Nystrup, Lindstrom and Madsen 2020; Shu, Yu and Mulvey 2024), a
   clustering with a penalty on changing state that gives persistent
   regimes.  The models' past errors are then scored regime by regime, and
   the combination can favour the models that did well in past months that
   looked like today.  Because the regime of the current month is observable
   while errors arrive ``h`` months late, this is the one route by which a
   combination can react faster than its own track record.  A version
   without named regimes weights each past month by how close its inputs
   were to today's (similarity weighting; Dendramis, Kapetanios and
   Marcellino 2020).

Alternatives that adapt without looking at the state are included as
yardsticks: weights from (discounted) squared errors (Bates and Granger
1969; Stock and Watson 2004), aggregation of experts with exponential
weights and a fixed share (Cesa-Bianchi and Lugosi 2006; Herbster and
Warmuth 1998) under delayed feedback, constrained least-squares stacking,
and switching to the single best model.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .evaluation import model_confidence_set, target_month

# Members of the live median: 13 models fitted per economy and 5 fitted on all economies together.
POOL = ("ridge", "adalasso", "enet", "di", "3prf", "csr", "krr", "rf", "lgbm", "mrf", "bart", "hnn", "mlp")
PANEL = ("panel:ridge", "panel:lgbm", "panel:mrf", "panel:bart", "panel:hnn")
MEMBERS = POOL + PANEL
FAMILIES = {"Linear": ("ridge", "adalasso", "enet", "di", "3prf", "csr"), "Trees": ("rf", "lgbm", "mrf", "bart"),
            "Kernel and nets": ("krr", "hnn", "mlp"), "Pooled": PANEL}
REGIME_INPUTS = ("pi", "pi_d12", "pi_vol")
INPUT_LABELS = {"pi": "Inflation (y/y, %)", "pi_d12": "Change over a year (pp)", "pi_vol": "Volatility of monthly changes (pp)"}
REGIME_START = "1960-01"  # first month of regime inputs
REGIME_FIRST = "1972-01"  # first month classified (the model is first fitted on the months before it)
LEVELS = (1.5, 4.0)  # y/y inflation below / between / above: low, moderate, high
STATE_NAMES = ("Low", "Middle", "High")
REGIME_METHODS = ("levels", "hmm", "jump")
METHOD_LABELS = {"levels": "level thresholds", "hmm": "hidden Markov model", "jump": "jump model"}

# Defaults, fixed before the results were looked at.
TRIM_WINDOW = 60  # months of realised errors
TRIM_SHARE = 0.25  # drop the worst quarter (Aiolfi and Timmermann sort models into quartiles)
MIN_OBS = 24  # realised errors needed before a model can be dropped
SHRINK = 24.0  # regime-specific scores are shrunk towards the all-regime score with this many months of weight
JUMP_PENALTY = 5.0
N_STATES = 3
BANDWIDTH = 1.0  # similarity weighting: distance (in standard deviations) at which a past month counts 0.6


# ------------------------------------------------------------------ panels

def with_history(results: dict, history: dict | None) -> dict:
    """Backtest results with earlier origins (``results/inflation/history``) put in front."""
    if not history:
        return results
    out = dict(results)
    for key, early in history.items():
        late = results.get(key)
        out[key] = early if late is None else pd.concat([early[~early.index.isin(late.index)], late]).sort_index()
    return out


def panel(results: dict, code: str, h: int, models=MEMBERS) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Forecasts by origin and model on a gap-free monthly index, the outcome and the no-change forecast."""
    frames = {m: results[(code, h, m)] for m in models if (code, h, m) in results}
    F = pd.DataFrame({m: r["forecast"] for m, r in frames.items()}).sort_index()
    idx = pd.period_range(F.index.min(), F.index.max(), freq="M")
    ref = pd.concat([r[["actual", "rw"]] for r in frames.values()])
    ref = ref[~ref.index.duplicated()].reindex(idx)
    return F.reindex(idx), ref["actual"], ref["rw"]


def squared_errors(F: pd.DataFrame, y: pd.Series) -> np.ndarray:
    return (F.to_numpy(float) - y.to_numpy(float)[:, None]) ** 2


# ------------------------------------------------------------------ regime identification

def regime_inputs(frame: pd.DataFrame, start: str = REGIME_START) -> pd.DataFrame:
    """Level, one-year change and volatility of inflation, as known at each origin."""
    return frame.loc[pd.Period(start, "M"):, list(REGIME_INPUTS)].dropna()


def _initial_labels(Z: np.ndarray, K: int) -> np.ndarray:
    """Start from equal-sized groups by the first input (the level)."""
    ranks = np.argsort(np.argsort(Z[:, 0]))
    return np.minimum(ranks * K // len(Z), K - 1)


def _jump_values(Z: np.ndarray, mu: np.ndarray, penalty: float) -> np.ndarray:
    """Cost of the cheapest state path ending in each state at each row (uses rows up to that one only)."""
    d = ((Z[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    V = np.empty_like(d)
    V[0] = d[0]
    for t in range(1, len(Z)):
        V[t] = d[t] + np.minimum(V[t - 1], V[t - 1].min() + penalty)
    return V


def jump_path(Z: np.ndarray, mu: np.ndarray, penalty: float) -> np.ndarray:
    """The cheapest state path through all rows of ``Z``."""
    V = _jump_values(Z, mu, penalty)
    lab = np.empty(len(Z), int)
    lab[-1] = int(np.argmin(V[-1]))
    for t in range(len(Z) - 2, -1, -1):
        lab[t] = lab[t + 1] if V[t, lab[t + 1]] <= V[t].min() + penalty else int(np.argmin(V[t]))
    return lab


def jump_fit(Zs: list[np.ndarray], K: int = N_STATES, penalty: float = JUMP_PENALTY, n_iter: int = 30,
             init: np.ndarray | None = None) -> np.ndarray:
    """Centres of a statistical jump model fitted to one or more sequences.

    Minimises the squared distance of every row to its state's centre plus ``penalty`` for every
    change of state, alternating between the centres and the cheapest state paths (dynamic
    programming).  Centres are returned sorted by their first coordinate.
    """
    Z = np.vstack(Zs)
    if init is None:
        lab = _initial_labels(Z, K)
        mu = np.vstack([Z[lab == s].mean(axis=0) for s in range(K)])
    else:
        mu = np.array(init, float)
    last = None
    for _ in range(n_iter):
        lab = np.concatenate([jump_path(z, mu, penalty) for z in Zs])
        if last is not None and np.array_equal(lab, last):
            break
        last = lab
        mu = np.vstack([Z[lab == s].mean(axis=0) if (lab == s).any() else mu[s] for s in range(K)])
    return mu[np.argsort(mu[:, 0])]


def _gauss(Z, mu, var):
    ll = -0.5 * (((Z[:, None, :] - mu[None]) ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(axis=2)
    return np.exp(ll - ll.max(axis=1, keepdims=True))


def _forward(B, A, p0):
    T, K = B.shape
    alpha, c = np.empty((T, K)), np.empty(T)
    a = p0 * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c


def _smooth(B, A, p0):
    """Smoothed state probabilities and summed transition counts of one sequence."""
    alpha, c = _forward(B, A, p0)
    T, K = B.shape
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = (alpha[:-1, :, None] * A[None] * (B[1:] * beta[1:])[:, None, :] / c[1:, None, None]).sum(axis=0)
    return gamma, xi


def hmm_fit(Zs: list[np.ndarray], K: int = N_STATES, n_iter: int = 40, sticky: float = 10.0, init=None):
    """Gaussian hidden Markov model with diagonal covariances, by EM, on one or more sequences.

    Returns (start probabilities, transition matrix, means, variances), states sorted by the mean
    of the first input.  ``sticky`` adds that many pseudo-months of staying to each state's
    transition counts, so that regimes do not flip from month to month.
    """
    Z = np.vstack(Zs)
    if init is None:
        lab = _initial_labels(Z, K)
        mu = np.vstack([Z[lab == s].mean(axis=0) for s in range(K)])
        var = np.vstack([Z[lab == s].var(axis=0) + 0.05 for s in range(K)])
        A = np.full((K, K), 0.05 / (K - 1))
        np.fill_diagonal(A, 0.95)
        p0 = np.full(K, 1.0 / K)
    else:
        p0, A, mu, var = (np.array(x, float) for x in init)
    for _ in range(n_iter):
        gammas, xi, start = [], np.zeros((K, K)), np.zeros(K)
        for z in Zs:
            g, x = _smooth(_gauss(z, mu, var), A, p0)
            gammas.append(g)
            xi += x
            start += g[0]
        G = np.vstack(gammas)
        A = xi + sticky * np.eye(K)
        A /= A.sum(axis=1, keepdims=True)
        p0 = (start + 1.0) / (start.sum() + K)
        n = G.sum(axis=0)[:, None] + 1e-9
        mu_new = G.T @ Z / n
        var = (G.T @ Z**2) / n - mu_new**2 + 0.05
        done = np.max(np.abs(mu_new - mu)) < 1e-4
        mu = mu_new
        if done:
            break
    order = np.argsort(mu[:, 0])
    return p0[order], A[np.ix_(order, order)], mu[order], var[order]


@dataclass
class StateWeights:
    """How much each month belonged to each state, as seen from each origin (rows on one forecast index).

    ``now[t]`` are the weights of origin ``t`` known at ``t``; ``past[block[t]]`` are the weights of
    all months under the estimates in force at ``t`` (only rows before ``t`` are ever read).
    """

    now: np.ndarray
    block: np.ndarray
    past: list[np.ndarray]

    def at(self, t: int, lo: int, hi: int):
        if self.block[t] < 0:
            return None, None
        return self.past[self.block[t]][lo:hi], self.now[t]


@dataclass
class Similarity:
    """One weight per past month: how close its standardised inputs were to those of origin ``t``."""

    block: np.ndarray
    Z: list[np.ndarray]
    bandwidth: float = BANDWIDTH

    def at(self, t: int, lo: int, hi: int):
        if self.block[t] < 0:
            return None, None
        Z = self.Z[self.block[t]]
        if not np.all(np.isfinite(Z[t])):
            return None, None
        d2 = ((Z[lo:hi] - Z[t]) ** 2).sum(axis=1)
        return np.exp(-d2 / (2 * self.bandwidth**2))[:, None], np.ones(1)


@dataclass
class Regimes:
    """Real-time regimes of one economy.

    ``now``: state weights by month, each row using data up to that month only.  The model is
    re-estimated at every month in ``starts``; ``past[b]`` relabels the months before ``starts[b]``
    under that estimate (so that "months like this one" is judged with one yardstick) and ``z[b]``
    holds the inputs standardised as that estimate saw them.  ``centres[b]`` are the state means
    in the units of the inputs.
    """

    now: pd.DataFrame
    starts: list = field(default_factory=list)
    past: list = field(default_factory=list)
    z: list = field(default_factory=list)
    centres: list = field(default_factory=list)

    def _block(self, index: pd.PeriodIndex) -> np.ndarray:
        if not self.starts:
            return np.where(self.now.reindex(index).notna().all(axis=1), 0, -1)
        s = pd.PeriodIndex(self.starts, freq="M")
        return np.searchsorted(s.asi8, index.asi8, side="right") - 1

    def aligned(self, index: pd.PeriodIndex) -> StateWeights:
        now = self.now.reindex(index).to_numpy(float)
        if not self.starts:
            return StateWeights(now, self._block(index), [now])
        past = []
        for s, p in zip(self.starts, self.past):
            a = now.copy()
            before = np.asarray(index < s)
            a[before] = p.reindex(index[before]).to_numpy(float)
            past.append(a)
        return StateWeights(now, self._block(index), past)

    def similarity(self, index: pd.PeriodIndex, bandwidth: float = BANDWIDTH) -> Similarity:
        return Similarity(self._block(index), [z.reindex(index).to_numpy(float) for z in self.z], bandwidth)

    def labels(self) -> pd.Series:
        """The most likely state of each month, as judged at the time."""
        x = self.now.dropna()
        return pd.Series(x.to_numpy().argmax(axis=1), index=x.index)


def threshold_regimes(X: pd.DataFrame, levels=LEVELS, first: str = REGIME_FIRST) -> Regimes:
    """States from the level of inflation alone: below, between and above ``levels``."""
    X = X.loc[pd.Period(first, "M"):]
    s = np.searchsorted(np.asarray(levels), X["pi"].to_numpy(float), side="right")
    return Regimes(pd.DataFrame(np.eye(len(levels) + 1)[s], index=X.index, columns=range(len(levels) + 1)))


def identify(inputs: dict[str, pd.DataFrame], method: str, first: str = REGIME_FIRST, refit: int = 12,
             K: int = N_STATES, penalty: float = JUMP_PENALTY, min_rows: int = 36) -> dict[str, Regimes]:
    """Real-time regimes of every economy from one model fitted on all of them together.

    ``inputs``: economy -> frame of ``REGIME_INPUTS`` by month (as known in that month).  Every
    ``refit`` months, starting at ``first``, the inputs are standardised with the pooled mean and
    spread of the months before, the model is re-estimated on those months, and the following
    ``refit`` months of every economy are classified one at a time with data up to each month:
    filtered probabilities for the hidden Markov model (``method="hmm"``), the end state of the
    cheapest path for the jump model (``"jump"``).  ``"levels"`` needs no estimation.
    """
    if method == "levels":
        return {c: threshold_regimes(X, first=first) for c, X in inputs.items()}
    if method not in ("hmm", "jump"):
        raise ValueError(f"unknown regime method {method!r}")
    last = max(X.index.max() for X in inputs.values())
    out = {c: Regimes(pd.DataFrame(np.nan, index=X.loc[pd.Period(first, "M"):].index, columns=range(K))) for c, X in inputs.items()}
    start, params = pd.Period(first, "M"), None
    while start <= last:
        end = start + refit - 1
        train = {c: X.loc[:start - 1] for c, X in inputs.items()}
        train = {c: X for c, X in train.items() if len(X) >= min_rows}
        stacked = pd.concat(train.values())
        mean, std = stacked.mean(), stacked.std()
        Zs = [((X - mean) / std).to_numpy(float) for X in train.values()]
        if method == "hmm":
            params = hmm_fit(Zs, K, init=params)
            p0, A, mu, var = params
        else:
            params = mu = jump_fit(Zs, K, penalty, init=params)
        centre = mu * std.to_numpy() + mean.to_numpy()
        for c, X in inputs.items():
            Xc = X.loc[:end]
            if Xc.empty:
                continue
            Zc = (Xc - mean) / std
            z = Zc.to_numpy(float)
            n_past = int((Xc.index < start).sum())
            if method == "hmm":
                B = _gauss(z, mu, var)
                now = _forward(B, A, p0)[0]
                past = _smooth(B[:n_past], A, p0)[0] if n_past > 1 else now[:n_past]
            else:
                now = np.eye(K)[np.argmin(_jump_values(z, mu, penalty), axis=1)]
                past = np.eye(K)[jump_path(z[:n_past], mu, penalty)] if n_past > 1 else now[:n_past]
            r = out[c]
            block = Xc.index[n_past:]
            r.now.loc[block] = now[n_past:]
            r.starts.append(start)
            r.past.append(pd.DataFrame(past, index=Xc.index[:n_past], columns=range(K)))
            r.z.append(Zc)
            r.centres.append(centre)
        start = end + 1
    return out


# ------------------------------------------------------------------ past performance

def past_scores(E2: np.ndarray, h: int, window: int | None = TRIM_WINDOW, discount: float = 1.0,
                min_obs: int = MIN_OBS, states=None, shrink: float = SHRINK) -> np.ndarray:
    """Mean squared error of each model over the errors known at each origin (NaN: too few).

    Row ``t`` uses rows up to ``t - h`` only: later forecasts have no outcome yet.  ``window`` keeps
    the last so many of them, ``discount`` down-weights older ones geometrically.  With ``states``
    (``StateWeights`` or ``Similarity``) the score is specific to the state of origin ``t``: each
    past error is weighted by how much its origin belonged to a state, each state's score is
    shrunk towards the all-state score by ``shrink`` months, and the states are mixed with the
    weights of origin ``t``.
    """
    T, M = E2.shape
    out = np.full((T, M), np.nan)
    for t in range(T):
        hi = t - h + 1
        if hi <= 0:
            continue
        lo = 0 if window is None else max(0, hi - window)
        e = E2[lo:hi]
        ok = np.isfinite(e)
        e0 = np.where(ok, e, 0.0)
        w = discount ** np.arange(hi - lo - 1, -1, -1.0)[:, None] * ok
        n = w.sum(axis=0)
        base = np.where(n > 0, (e0 * w).sum(axis=0) / np.where(n > 0, n, 1.0), np.nan)
        enough = ok.sum(axis=0) >= min_obs
        r, mix = states.at(t, lo, hi) if states is not None else (None, None)
        if r is None or not np.all(np.isfinite(mix)):
            out[t] = np.where(enough, base, np.nan)
            continue
        r = np.where(np.isfinite(r), r, 0.0)
        score = np.zeros(M)
        for s in range(r.shape[1]):
            ws = w * r[:, s:s + 1]
            ns = ws.sum(axis=0)
            ms = (e0 * ws).sum(axis=0) / np.where(ns > 0, ns, 1.0)
            score += mix[s] * (ns * ms + shrink * np.nan_to_num(base)) / (ns + shrink)
        out[t] = np.where(enough, score, np.nan)
    return out


# ------------------------------------------------------------------ combinations

def _nanmedian(a: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=1)


def median(F: pd.DataFrame) -> pd.Series:
    return pd.Series(_nanmedian(F.to_numpy(float)), index=F.index)


def kept(scores: np.ndarray, Fv: np.ndarray, share: float = TRIM_SHARE) -> np.ndarray:
    """Which models stay in at each origin: all but the worst ``share`` of those with a score.

    Models without a score yet (too few realised errors) stay in.
    """
    keep = np.isfinite(Fv)
    for t in range(len(Fv)):
        s = np.where(keep[t], scores[t], np.nan)
        have = np.flatnonzero(np.isfinite(s))
        drop = math.floor(share * len(have) + 1e-9)
        if drop > 0:
            keep[t, have[np.argsort(s[have], kind="stable")[-drop:]]] = False
    return keep


def trimmed_median(F: pd.DataFrame, scores: np.ndarray, share: float = TRIM_SHARE) -> pd.Series:
    """Median of the models left after dropping the worst ``share`` by past score."""
    Fv = F.to_numpy(float)
    return pd.Series(_nanmedian(np.where(kept(scores, Fv, share), Fv, np.nan)), index=F.index)


def best_model(F: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    """Switch to the single model with the best past score (the median before any score exists)."""
    Fv = F.to_numpy(float)
    s = np.where(np.isfinite(Fv), scores, np.nan)
    out = _nanmedian(Fv)
    have = np.isfinite(s).any(axis=1)
    if have.any():
        out[have] = Fv[have, np.nanargmin(s[have], axis=1)]
    return pd.Series(out, index=F.index)


def _weights(scores: np.ndarray, Fv: np.ndarray, power: float = 1.0, keep: np.ndarray | None = None) -> np.ndarray:
    """Weights proportional to 1 / score**power; a model without a score yet gets the average weight of the others."""
    live = np.isfinite(Fv) if keep is None else keep & np.isfinite(Fv)
    have = live & np.isfinite(scores)
    w = np.where(have, 1.0 / np.maximum(np.where(have, scores, 1.0), 1e-12) ** power, 0.0)
    n = have.sum(axis=1, keepdims=True)
    neutral = np.where(n > 0, w.sum(axis=1, keepdims=True) / np.where(n > 0, n, 1), 1.0)
    return np.where(live & ~have, neutral, w)


def _weighted_mean(Fv: np.ndarray, w: np.ndarray) -> np.ndarray:
    tot = w.sum(axis=1)
    return np.where(tot > 0, (w * np.nan_to_num(Fv)).sum(axis=1) / np.where(tot > 0, tot, 1.0), np.nan)


def mean(F: pd.DataFrame) -> pd.Series:
    return F.mean(axis=1)


def inverse_mse(F: pd.DataFrame, scores: np.ndarray, power: float = 1.0, share: float = 0.0) -> pd.Series:
    """Weighted mean with weights proportional to 1 / score**power, after dropping the worst ``share``."""
    Fv = F.to_numpy(float)
    keep = kept(scores, Fv, share) if share > 0 else None
    return pd.Series(_weighted_mean(Fv, _weights(scores, Fv, power, keep)), index=F.index)


def trimmed_mean(F: pd.DataFrame, scores: np.ndarray, share: float = TRIM_SHARE) -> pd.Series:
    """Plain mean of the models left after dropping the worst ``share`` by past score."""
    Fv = F.to_numpy(float)
    return pd.Series(_weighted_mean(Fv, kept(scores, Fv, share).astype(float)), index=F.index)


def weighted_median(F: pd.DataFrame, scores: np.ndarray, power: float = 1.0, share: float = 0.0) -> pd.Series:
    """Median in which each model counts in proportion to 1 / score**power (after dropping the worst ``share``)."""
    Fv = F.to_numpy(float)
    keep = kept(scores, Fv, share) if share > 0 else None
    W = _weights(scores, Fv, power, keep)
    out = np.full(len(Fv), np.nan)
    for t in range(len(Fv)):
        ok = W[t] > 0
        if not ok.any():
            continue
        f, w = Fv[t, ok], W[t, ok]
        order = np.argsort(f, kind="stable")
        f, c = f[order], np.cumsum(w[order]) / w.sum()
        i = int(np.searchsorted(c, 0.5 - 1e-12))
        out[t] = 0.5 * (f[i] + f[i + 1]) if abs(c[i] - 0.5) < 1e-12 and i + 1 < len(f) else f[i]
    return pd.Series(out, index=F.index)


def bias_corrected(f: pd.Series, y: pd.Series, h: int, states=None, shrink: float = SHRINK) -> pd.Series:
    """A forecast plus its own mean past error, shrunk towards zero by ``shrink`` months of weight.

    Only errors known at the origin are used.  With ``states`` the mean is taken over the errors made
    in the state of the origin (each past error weighted by how much its month belonged to it).
    """
    e, out = (y - f).to_numpy(float), f.to_numpy(float).copy()
    for t in range(len(e)):
        hi = t - h + 1
        if hi <= 0:
            continue
        r, mix = states.at(t, 0, hi) if states is not None else (np.ones((hi, 1)), np.ones(1))
        if r is None or not np.all(np.isfinite(mix)):
            continue
        ok = np.isfinite(e[:hi])
        r = np.where(np.isfinite(r), r, 0.0) * ok[:, None]
        num = (r * np.where(ok, e[:hi], 0.0)[:, None]).sum(axis=0)
        out[t] += float((mix * num / (r.sum(axis=0) + shrink)).sum())
    return pd.Series(out, index=f.index)


def confidence_set_median(F: pd.DataFrame, y: pd.Series, h: int, alpha: float = 0.25, window: int | None = 120,
                          refit: int = 12, min_obs: int = 60, n_boot: int = 500) -> pd.Series:
    """Median of the models in the model confidence set of the errors known at each origin.

    The set is recomputed every ``refit`` months; models it rejects at level ``alpha`` are left out.
    """
    Fv = F.to_numpy(float)
    E2 = pd.DataFrame(squared_errors(F, y), index=F.index, columns=F.columns)
    keep = np.isfinite(Fv)
    current = None
    for t in range(len(F)):
        hi = t - h + 1
        if hi >= min_obs and (t % refit == 0 or current is None):
            lo = 0 if window is None else max(0, hi - window)
            L = E2.iloc[lo:hi].dropna(axis=1, thresh=min_obs).dropna()
            if len(L) >= min_obs and L.shape[1] > 2:
                p = model_confidence_set(L, alpha=alpha, n_boot=n_boot, block=float(max(12, h)))
                current = set(p.index[p < alpha])
        if current:
            keep[t, [i for i, m in enumerate(F.columns) if m in current]] = False
    return pd.Series(_nanmedian(np.where(keep, Fv, np.nan)), index=F.index)


def expert_aggregation(F: pd.DataFrame, y: pd.Series, h: int, etas=(0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
                       share: float = 0.0) -> pd.Series:
    """Exponentially weighted average of the models, with a fixed share and delayed feedback.

    A loss is used from the month its outcome is published (``h`` months after the forecast).  Losses
    are squared errors divided by the running mean squared error of all models, so the learning
    rate has no units; it is picked each month as the one whose own past aggregate did best.
    ``share`` > 0 mixes the weights with equal weights after every update, which lets the
    aggregate follow a change of best model (fixed share).
    """
    Fv, yv = F.to_numpy(float), y.to_numpy(float)
    T, M = Fv.shape
    E2 = (Fv - yv[:, None]) ** 2
    W = np.full((len(etas), M), 1.0 / M)
    agg = np.full((len(etas), T), np.nan)
    cum = np.zeros(len(etas))
    out = np.full(T, np.nan)
    scale_sum, scale_n = 0.0, 0
    for t in range(T):
        j = t - h
        if j >= 0 and np.isfinite(yv[j]):
            e = E2[j]
            ok = np.isfinite(e)
            if ok.any():
                scale_sum += float(e[ok].mean())
                scale_n += 1
                loss = np.where(ok, e, e[ok].mean()) / (scale_sum / scale_n)
                for i, eta in enumerate(etas):
                    if np.isfinite(agg[i, j]):
                        cum[i] += (agg[i, j] - yv[j]) ** 2
                    w = W[i] * np.exp(-eta * (loss - loss.min()))
                    w /= w.sum()
                    W[i] = (1.0 - share) * w + share / M
        ok = np.isfinite(Fv[t])
        if not ok.any():
            continue
        for i in range(len(etas)):
            w = W[i] * ok
            agg[i, t] = float((w * np.where(ok, Fv[t], 0.0)).sum() / w.sum())
        out[t] = agg[int(np.argmin(cum)), t]
    return pd.Series(out, index=F.index)


def stacking(F: pd.DataFrame, y: pd.Series, h: int, window: int = 120, min_obs: int = 60) -> pd.Series:
    """Least-squares weights, non-negative and summing to one, fitted on the errors known at each origin."""
    from scipy.optimize import nnls

    Fv, yv = F.to_numpy(float), y.to_numpy(float)
    T = len(Fv)
    out = np.full(T, np.nan)
    unit = 1e3
    for t in range(T):
        ok_now = np.isfinite(Fv[t])
        if not ok_now.any():
            continue
        hi = t - h + 1
        lo = max(0, hi - window)
        cols = np.flatnonzero(ok_now)
        rows = [j for j in range(lo, max(hi, 0)) if np.isfinite(yv[j]) and np.all(np.isfinite(Fv[j, cols]))]
        if len(rows) < min_obs:
            out[t] = float(np.median(Fv[t, cols]))
            continue
        A = np.vstack([Fv[np.ix_(rows, cols)], np.full(len(cols), unit)])
        w = nnls(A, np.append(yv[rows], unit))[0]
        out[t] = float(w @ Fv[t, cols] / max(w.sum(), 1e-12))
    return pd.Series(out, index=F.index)


HEADLINE = "Weighted, worst quarter out (whole record)"


def weighted_combination(F: pd.DataFrame, y: pd.Series, h: int, share: float = TRIM_SHARE, window: int | None = None,
                         states=None, shrink: float = SHRINK) -> tuple[pd.Series, pd.DataFrame]:
    """The rule in use: leave out the worst ``share`` of the models, weight the others by their accuracy.

    Accuracy is the mean squared error over every error known at the origin (``window=None``: the
    whole record).  Returns the forecast and the weights by origin and model (rows sum to one;
    zero: left out).
    """
    scores = past_scores(squared_errors(F, y), h, window=window, states=states, shrink=shrink)
    Fv = F.to_numpy(float)
    W = _weights(scores, Fv, 1.0, kept(scores, Fv, share))
    tot = W.sum(axis=1, keepdims=True)
    W = W / np.where(tot > 0, tot, 1.0)
    return pd.Series(_weighted_mean(Fv, W), index=F.index), pd.DataFrame(W, index=F.index, columns=F.columns)


def schemes(F: pd.DataFrame, y: pd.Series, h: int, regimes: dict[str, Regimes] | None = None,
            full: bool = True) -> pd.DataFrame:
    """Every combination at every origin: the median, the trimmed medians, the weighted and the regime-based ones.

    ``regimes``: method -> ``Regimes`` of this economy.  ``full=False`` computes the main ones only.
    "5-year record" scores a model on its last 60 known errors, "whole record" on all of them.
    """
    E2 = squared_errors(F, y)
    recent = past_scores(E2, h)
    whole = past_scores(E2, h, window=None)
    out = {"Median": median(F),
           "Trimmed median (5-year record)": trimmed_median(F, recent),
           "Trimmed median (whole record)": trimmed_median(F, whole),
           HEADLINE: inverse_mse(F, whole, share=TRIM_SHARE)}
    if full:
        decade = past_scores(E2, h, window=120)
        out["Trimmed median, drop 10% (5-year record)"] = trimmed_median(F, recent, 0.10)
        out["Trimmed median, drop 50% (5-year record)"] = trimmed_median(F, recent, 0.50)
        out["Trimmed median, drop 50% (whole record)"] = trimmed_median(F, whole, 0.50)
        out["Trimmed median (10-year record)"] = trimmed_median(F, decade)
        out["Confidence-set median"] = confidence_set_median(F, y, h)
        out["Mean"] = mean(F)
        out["Accuracy weights (5-year record)"] = inverse_mse(F, recent)
        out["Accuracy weights (whole record)"] = inverse_mse(F, whole)
        out["Weighted, worst quarter out (5-year record)"] = inverse_mse(F, recent, share=TRIM_SHARE)
        out["Weighted, worst quarter out (10-year record)"] = inverse_mse(F, decade, share=TRIM_SHARE)
        out["Weighted, worst half out (whole record)"] = inverse_mse(F, whole, share=0.5)
        out["Weighted median (whole record)"] = weighted_median(F, whole)
        out["Discounted accuracy weights"] = inverse_mse(F, past_scores(E2, h, window=None, discount=0.95))
        out["Exponential weights"] = expert_aggregation(F, y, h)
        out["Fixed share"] = expert_aggregation(F, y, h, share=0.05)
        out["Stacking"] = stacking(F, y, h)
        out["Best single model (5-year record)"] = best_model(F, recent)
        out["Best single model (whole record)"] = best_model(F, whole)
    for name, R in (regimes or {}).items():
        label = METHOD_LABELS.get(name, name)
        S = R.aligned(F.index)
        soft = past_scores(E2, h, window=None, states=S)
        out[f"Regime trimmed median ({label})"] = trimmed_median(F, soft)
        out[f"Regime-weighted, worst quarter out ({label})"] = inverse_mse(F, soft, share=TRIM_SHARE)
        if full:
            out[f"Regime best model ({label})"] = best_model(F, soft)
            out[f"Regime-weighted, worst half out ({label})"] = inverse_mse(F, soft, share=0.5)
            loose = past_scores(E2, h, window=None, states=S, shrink=1e-6)
            out[f"Regime-weighted, no shrinkage ({label})"] = inverse_mse(F, loose, share=TRIM_SHARE)
            if R.z and name == "hmm":
                sim = past_scores(E2, h, window=None, states=R.similarity(F.index))
                out["Similarity-weighted, worst quarter out"] = inverse_mse(F, sim, share=TRIM_SHARE)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ evaluation

def score(S: pd.DataFrame, y: pd.Series, rw: pd.Series, h: int, start: str = "2000-01", splits=("2013-01",)) -> pd.DataFrame:
    """RMSE of each combination relative to no change from origin ``start``: whole sample and sub-periods.

    Sub-periods are cut at ``splits`` by target month.  Columns: ``all``, then one per sub-period.
    """
    d = pd.concat([S, y.rename("_y"), rw.rename("_rw")], axis=1).loc[pd.Period(start, "M"):].dropna()
    tm = target_month(d.index, h)
    cuts = [pd.Period(s, "M") for s in splits]
    parts = [("all", d)]
    edges = [None, *cuts, None]
    for i in range(len(edges) - 1):
        m = np.ones(len(d), bool)
        if edges[i] is not None:
            m &= np.asarray(tm >= edges[i])
        if edges[i + 1] is not None:
            m &= np.asarray(tm < edges[i + 1])
        parts.append((f"part{i + 1}", d[m]))
    rows = {}
    for label, x in parts:
        den = float(((x["_y"] - x["_rw"]) ** 2).mean()) if len(x) else np.nan
        rows[label] = {c: math.sqrt(float(((x["_y"] - x[c]) ** 2).mean()) / den) if len(x) else np.nan for c in S.columns}
        rows[label]["n"] = len(x)
    return pd.DataFrame(rows)


def conditional_ability(d: np.ndarray, R: np.ndarray, h: int) -> tuple[float, np.ndarray]:
    """Does a loss difference depend on the state?  Wald test that its mean is the same in every state.

    ``d``: loss of A minus loss of B by origin; ``R``: state weights at the origin (rows summing to
    one).  A regression of ``d`` on the states in the manner of Giacomini and White (2006), with a
    Newey-West covariance of ``h - 1`` lags.  Returns (p-value, mean difference by state).
    """
    from scipy.stats import chi2

    ok = np.isfinite(d) & np.all(np.isfinite(R), axis=1)
    d, X = d[ok], R[ok]
    use = X.sum(axis=0) > 12
    means = np.full(R.shape[1], np.nan)
    X = X[:, use]
    K = X.shape[1]
    if K < 2 or len(d) < 60:
        return np.nan, means
    b = np.linalg.lstsq(X, d, rcond=None)[0]
    means[use] = b
    u = (d - X @ b)[:, None] * X
    n = len(d)
    S = u.T @ u / n
    for k in range(1, min(h - 1, n - 1) + 1):
        G = u[k:].T @ u[:-k] / n
        S += (1 - k / h) * (G + G.T)
    XX = np.linalg.inv(X.T @ X / n)
    V = XX @ S @ XX / n
    C = np.hstack([np.ones((K - 1, 1)), -np.eye(K - 1)])
    w = C @ b
    stat = float(w @ np.linalg.solve(C @ V @ C.T + 1e-12 * np.eye(K - 1), w))
    return float(chi2.sf(stat, K - 1)), means


def _hard(R: np.ndarray) -> np.ndarray:
    ok = np.isfinite(R).all(axis=1, keepdims=True)
    return np.where(ok, np.eye(R.shape[1])[np.argmax(np.nan_to_num(R, nan=-1.0), axis=1)], np.nan)


def by_state(results: dict, regimes: dict[str, Regimes], codes, h: int, groups: dict | None = None,
             start: str = "2000-01", models=MEMBERS, min_n: int = 24) -> pd.DataFrame:
    """RMSE relative to no change of each group of models in each state, pooled over ``codes``.

    A group's forecast is the median of its members.  Squared errors are divided by the economy's
    no-change mean squared error over the whole sample before pooling, so no economy dominates.
    Rows: groups, then ``n`` (origin-months in each state); columns: states.
    """
    groups = groups or {**FAMILIES, "All (median)": tuple(models)}
    K = next(iter(regimes.values())).now.shape[1]
    num = {g: np.zeros(K) for g in groups}
    den, n = np.zeros(K), np.zeros(K)
    for c in codes:
        F, y, rw = panel(results, c, h, models)
        lab = regimes[c].labels().reindex(F.index)
        d = pd.DataFrame({g: median(F[[m for m in ms if m in F]]) for g, ms in groups.items() if any(m in F for m in ms)})
        d = pd.concat([d, y.rename("_y"), rw.rename("_rw"), lab.rename("_s")], axis=1).loc[pd.Period(start, "M"):].dropna()
        scale = float(((d["_y"] - d["_rw"]) ** 2).mean())
        for s in range(K):
            x = d[d["_s"] == s]
            den[s] += float(((x["_y"] - x["_rw"]) ** 2).sum()) / scale
            n[s] += len(x)
            for g in groups:
                if g in x:
                    num[g][s] += float(((x["_y"] - x[g]) ** 2).sum()) / scale
    t = pd.DataFrame({g: np.sqrt(num[g] / np.where(den > 0, den, np.nan)) for g in groups}).T
    t.loc[:, n < min_n] = np.nan
    t.loc["n"] = n
    return t


def state_dependence(results: dict, regimes: dict[str, Regimes], codes, h: int, a, b, start: str = "2000-01",
                     models=MEMBERS) -> dict:
    """Test, economy by economy, whether group ``a`` against group ``b`` depends on the state (p-values)."""
    out = {}
    for c in codes:
        F, y, _ = panel(results, c, h, models)
        fa, fb = median(F[[m for m in a if m in F]]), median(F[[m for m in b if m in F]])
        d = ((fa - y) ** 2 - (fb - y) ** 2).loc[pd.Period(start, "M"):]
        R = _hard(regimes[c].now.reindex(d.index).to_numpy(float))
        out[c] = conditional_ability(d.to_numpy(float), R, h)[0]
    return out


def ceilings(F: pd.DataFrame, y: pd.Series, h: int, states: np.ndarray | None = None, start: str = "2000-01",
             min_n: int = 36) -> dict:
    """What hindsight could gain over the median: RMSE ratios to the median, fitted on the evaluation sample itself.

    ``best model``: the single model that turned out best.  ``fixed weights``: the best non-negative
    weights summing to one.  With hard ``states`` (origins x states), the same per state:
    ``best model by state`` and ``weights by state``.  All are in-sample and so overstate what
    any real-time rule could achieve.
    """
    from scipy.optimize import nnls

    d = pd.concat([F, y.rename("_y")], axis=1)
    ok = (d.index >= pd.Period(start, "M")) & d.notna().all(axis=1).to_numpy()
    X, t = d.loc[ok, F.columns].to_numpy(float), d.loc[ok, "_y"].to_numpy(float)
    base = float(((np.median(X, axis=1) - t) ** 2).sum())

    def fit(rows):
        A = np.vstack([X[rows], np.full(X.shape[1], 1e3)])
        w = nnls(A, np.append(t[rows], 1e3))[0]
        return float(((X[rows] @ (w / max(w.sum(), 1e-12)) - t[rows]) ** 2).sum())

    def best(rows):
        return float(((X[rows] - t[rows, None]) ** 2).sum(axis=0).min())

    every = np.arange(len(t))
    out = {"best model": math.sqrt(best(every) / base), "fixed weights": math.sqrt(fit(every) / base)}
    if states is not None:
        lab = np.argmax(np.nan_to_num(states[ok], nan=-1.0), axis=1)
        groups = [np.flatnonzero(lab == s) for s in range(states.shape[1])]
        small = np.concatenate([g for g in groups if len(g) < min_n] or [np.array([], int)])
        groups = [g for g in groups if len(g) >= min_n] + ([small] if len(small) else [])
        out["best model by state"] = math.sqrt(sum(best(g) for g in groups) / base)
        out["weights by state"] = math.sqrt(sum(fit(g) for g in groups) / base)
    return out


def pooled_test(cells: dict) -> tuple[float, float]:
    """Is forecast A better than forecast B over all cells together?  (mean loss difference, one-sided p).

    ``cells``: key -> (A, B, outcome, no-change forecast, horizon), series by origin.  Each cell's
    squared-error difference is divided by the no-change mean squared error, the cells are averaged
    by origin, and the mean of that series is tested against zero with a Newey-West variance of as
    many lags as the longest horizon.
    """
    from scipy.stats import norm

    parts, lags = [], 1
    for a, b, y, rw, h in cells.values():
        d = pd.concat([a, b, y, rw], axis=1, keys=["a", "b", "y", "rw"]).dropna()
        scale = float(((d["y"] - d["rw"]) ** 2).mean())
        parts.append(((d["a"] - d["y"]) ** 2 - (d["b"] - d["y"]) ** 2) / scale)
        lags = max(lags, h)
    x = pd.concat(parts, axis=1).mean(axis=1).dropna().to_numpy(float)
    m = float(x.mean())
    u = x - m
    n = len(x)
    v = u @ u / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return m, float(norm.cdf(m / math.sqrt(max(v, 1e-18) / n)))


# ------------------------------------------------------------------ the rule in use

WEIGHTED = "ens:weighted"
BENCHMARKS = ("ucsv", "ar", "rw")
LIVE_POOL = POOL + BENCHMARKS  # every model refitted for the live forecast: the 13 models and the three benchmarks


def weighted_backtest(results: dict, codes=None, horizons=None, start: str = "2000-01", pool=LIVE_POOL) -> tuple[dict, dict]:
    """Backtest of the weighted combination: ({(economy, horizon, "ens:weighted"): frame}, weights by cell).

    ``results`` should include the origins before ``start`` where they exist (``with_history``): the
    weights at an origin use every error known by then.  Frames hold ``forecast``, ``rw`` and
    ``actual`` for the origins from ``start`` at which every model of the pool has a forecast.
    """
    cells = sorted({(c, h) for (c, h, m) in results if m in pool})
    out, weights = {}, {}
    for c, h in cells:
        if (codes and c not in codes) or (horizons and h not in horizons):
            continue
        F, y, rw = panel(results, c, h, pool)
        f, W = weighted_combination(F, y, h)
        ok = F.notna().all(axis=1) & (F.index >= pd.Period(start, "M"))
        out[(c, h, WEIGHTED)] = pd.DataFrame({"forecast": f, "rw": rw, "actual": y})[ok]
        weights[(c, h)] = W[ok]
    return out, weights


def live_weights(results: dict, code: str, h: int, origin: pd.Period, available=None, pool=LIVE_POOL,
                 share: float = TRIM_SHARE) -> pd.Series:
    """Weights of the models for a forecast made at ``origin`` (zero: left out), from the stored backtests."""
    F, y, _ = panel(results, code, h, pool)
    idx = pd.period_range(F.index.min(), max(F.index.max(), origin), freq="M")
    F, y = F.reindex(idx), y.reindex(idx)
    t = idx.get_loc(origin)
    scores = past_scores(squared_errors(F, y), h, window=None)[t:t + 1]
    live = np.array([[1.0 if available is None or m in available else np.nan for m in F.columns]])
    w = _weights(scores, live, 1.0, kept(scores, live, share))[0]
    return pd.Series(w / w.sum(), index=F.columns)


def add_weighted(latest: pd.DataFrame, results: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the weighted combination to a table of latest forecasts: (table with ``ens:weighted`` rows, weights).

    ``latest``: rows per economy, horizon and model as written by ``forecast``; ``results``: the
    stored backtests (with the pre-2000 origins where they exist).  The weights table has one row
    per economy, horizon and model: ``weight`` (zero: left out) and ``forecast``.
    """
    latest = latest[latest["model"] != WEIGHTED]
    rows, weights = [], []
    for (c, h), g in latest.groupby(["country", "horizon"]):
        f = g.set_index("model")["forecast"]
        have = [m for m in LIVE_POOL if m in f.index and (c, h, m) in results]
        if len(have) < 4:
            continue
        origin = pd.Period(g["latest_print"].iloc[0], "M") + 1
        w = live_weights(results, c, h, origin, available=have, pool=tuple(have))
        w = w[w.index.isin(have)]
        base = g.iloc[0][["country", "horizon", "latest_print", "target_month", "latest_yoy"]].to_dict()
        rows.append({**base, "model": WEIGHTED, "forecast": float((w * f[w.index]).sum() / w.sum())})
        weights += [{"country": c, "horizon": h, "model": m, "weight": float(w[m] / w.sum()), "forecast": float(f[m])} for m in w.index]
    out = pd.concat([latest, pd.DataFrame(rows)], ignore_index=True).sort_values(["country", "horizon", "model"]).reset_index(drop=True)
    return out, pd.DataFrame(weights)
