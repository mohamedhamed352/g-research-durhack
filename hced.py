"""Loading, cleaning and statistical modelling for the HCED battle dataset.

Quirks of the source CSV that the parsing here handles:

* a blank row follows every record, so 17,762 rows hold 8,881 battles;
* ``Year`` mixes plain integers with ranges such as ``"1941-1942"``;
* ``War`` mixes bare strings with stringified Python lists, and
  ``"World War I"`` is a substring of ``"World War II"``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_PATH = "HCED Data v2.csv"

# Lehmann-Zhukov scale: ordinal battle size, 1 (<5k troops) to 6 (>1M troops).
MEGA_SCALE = 5  # 500k+ combatants
MAJOR_SCALE = 4  # 100k+ combatants

_YEAR_RANGE = re.compile(r"^(-?\d{1,4})\s*[-/–]\s*\d{1,4}$")
_YEAR_PLAIN = re.compile(r"^-?\d{1,4}$")
_LIST_CHARS = re.compile(r"[\[\]']")

# A few battles carry the wrong war tag (Riga 1709 is labelled "World War I"),
# so each label is also constrained to the years the war was fought.
WW1_YEARS = (1914, 1918)
WW2_YEARS = (1937, 1945)  # 1937 to include the Second Sino-Japanese War theatre


def _gammainc_lower(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x).

    Series expansion below the transition point, continued fraction above it
    (Numerical Recipes 6.2).
    """
    if x < 0 or a <= 0:
        raise ValueError("require a > 0 and x >= 0")
    if x == 0:
        return 0.0
    log_pref = -x + a * math.log(x) - math.lgamma(a)

    if x < a + 1.0:  # series
        term = 1.0 / a
        total = term
        n = a
        for _ in range(1000):
            n += 1.0
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return total * math.exp(log_pref)

    # continued fraction for Q(a, x), then complement
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return 1.0 - math.exp(log_pref) * h


def _gamma_ppf(q: float, shape: float, scale: float = 1.0) -> float:
    """Quantile of a Gamma distribution, by bisection on the CDF."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    hi = max(shape, 1.0)
    while _gammainc_lower(shape, hi) < q:
        hi *= 2.0
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _gammainc_lower(shape, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * scale


def _gamma_pdf(x, shape: float, rate: float):
    """Gamma density (shape/rate parameterisation), vectorised over x."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = (
            shape * math.log(rate)
            + (shape - 1.0) * np.log(x)
            - rate * x
            - math.lgamma(shape)
        )
    return np.where(x > 0, np.exp(log_p), 0.0)


def parse_year(value) -> float:
    """Parse an HCED ``Year`` cell to a float year, BC as negative.

    Ranges resolve to their start year: ``"1941-1942"`` -> ``1941.0``.
    Unparseable values return ``nan``.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if _YEAR_PLAIN.match(text):
        return float(text)
    match = _YEAR_RANGE.match(text)
    if match:
        return float(match.group(1))
    return np.nan


def normalise_war(value) -> str:
    """Flatten a ``War`` cell to a plain lowercase string.

    Strips the stringified-list punctuation and collapses whitespace, so
    ``"['World War I       ']"`` and ``"World War I"`` compare equal.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(_LIST_CHARS.sub(" ", str(value)).split()).lower()


def label_world_wars(war: pd.Series, year: pd.Series) -> pd.DataFrame:
    """Flag WWI and WWII battles.

    Matches ``i`` on a word boundary and tests WWII first so those battles are
    not also caught by the WWI pattern, then requires the year to fall inside
    the war's span.
    """
    clean = war.map(normalise_war)
    is_ww2 = clean.str.contains(r"world war\s*ii\b", regex=True, na=False)
    is_ww1 = clean.str.contains(r"world war\s*i\b", regex=True, na=False) & ~is_ww2
    return pd.DataFrame(
        {
            "is_ww1": is_ww1 & year.between(*WW1_YEARS),
            "is_ww2": is_ww2 & year.between(*WW2_YEARS),
        },
        index=war.index,
    )


def load_clean(path: str = DEFAULT_PATH) -> pd.DataFrame:
    """Load the HCED CSV and return one row per battle with a usable year."""
    raw = pd.read_csv(path, encoding="latin-1", low_memory=False)

    df = raw[raw["Battle"].notna()].copy()
    df["year"] = df["Year"].map(parse_year)
    df = df[df["year"].notna()].copy()

    df["scale"] = pd.to_numeric(df["Lehmann Zhukov Scale"], errors="coerce")
    df["scale_known"] = df["scale"].notna()
    df["is_mega"] = df["scale"] >= MEGA_SCALE
    df["is_major"] = df["scale"] >= MAJOR_SCALE

    df = df.join(label_world_wars(df["War"], df["year"]))

    df["decade"] = (df["year"] // 10) * 10
    df["century"] = (df["year"] // 100) * 100
    df["era"] = pd.cut(
        df["year"],
        bins=[-2000, 0, 500, 1000, 1500, 1800, 1900, 1950, 2010],
        labels=[
            "Ancient (<0)",
            "Early Medieval (0-500)",
            "Medieval (500-1000)",
            "Late Medieval (1000-1500)",
            "Early Modern (1500-1800)",
            "Industrial (1800-1900)",
            "World Wars (1900-1950)",
            "Post-war (1950+)",
        ],
    )
    return df.reset_index(drop=True)


def scale_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Report how often the Lehmann-Zhukov scale is populated, by era.

    The scale is missing for ~45% of battles and far more often in the ancient
    record, so any count of large battles is a count of *scored* battles and
    the deep past is undercounted.
    """
    out = df.groupby("era", observed=True).agg(
        battles=("year", "size"),
        scored=("scale_known", "sum"),
    )
    out["coverage"] = out["scored"] / out["battles"]
    return out


def conflict_episodes(
    df: pd.DataFrame,
    min_scale: int = MEGA_SCALE,
    merge_gap: int = 5,
    start_year: float | None = None,
    end_year: float | None = None,
) -> pd.DataFrame:
    """Group large-scale battles into distinct wars.

    A single war contributes many battles -- WWII alone accounts for 46 at
    scale 5+ -- so the battles are not independent events. Years holding a
    qualifying battle that sit within ``merge_gap`` of each other collapse
    into one episode.
    """
    sel = df[df["scale"] >= min_scale]
    if start_year is not None:
        sel = sel[sel["year"] >= start_year]
    if end_year is not None:
        sel = sel[sel["year"] <= end_year]

    years = np.sort(sel["year"].unique())
    if len(years) == 0:
        return pd.DataFrame(columns=["start", "end", "battles", "peak_scale"])

    breaks = np.where(np.diff(years) > merge_gap)[0]
    groups = np.split(years, breaks + 1)

    rows = []
    for grp in groups:
        window = sel[sel["year"].between(grp[0], grp[-1])]
        rows.append(
            {
                "start": grp[0],
                "end": grp[-1],
                "battles": len(window),
                "peak_scale": window["scale"].max(),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class RatePosterior:
    """Gamma posterior over the annual rate of large-scale wars.

    Conjugate Poisson-Gamma. With a Jeffreys prior (shape 0.5, rate 0) the
    posterior after observing ``events`` episodes over ``exposure`` years is
    ``Gamma(0.5 + events, exposure)``. The exposure window runs to the end of
    the data, so the quiet years since the last war inform the estimate.
    """

    shape: float
    rate: float
    events: int
    exposure: float

    @property
    def mean(self) -> float:
        """Posterior mean annual rate."""
        return self.shape / self.rate

    @property
    def mean_recurrence(self) -> float:
        """Expected years between wars, at the posterior mean rate."""
        return 1.0 / self.mean

    def rate_interval(self, mass: float = 0.9) -> tuple[float, float]:
        """Equal-tailed credible interval on the annual rate."""
        tail = (1.0 - mass) / 2.0
        scale = 1.0 / self.rate
        return (
            _gamma_ppf(tail, self.shape, scale),
            _gamma_ppf(1.0 - tail, self.shape, scale),
        )

    def rate_density(self, x):
        """Posterior density of the rate, for plotting."""
        return _gamma_pdf(x, self.shape, self.rate)

    def p_within(self, years: float) -> float:
        """Posterior predictive P(at least one war within ``years``).

        Integrating ``1 - exp(-lambda t)`` over the Gamma posterior gives a
        Lomax tail, ``1 - (b / (b + t)) ** a``, which is wider than
        substituting the point estimate for the rate.
        """
        return float(1.0 - (self.rate / (self.rate + years)) ** self.shape)

    def wait_quantile(self, q: float) -> float:
        """Posterior predictive quantile of the wait, in years."""
        return float(self.rate * ((1.0 - q) ** (-1.0 / self.shape) - 1.0))


def fit_rate(
    episodes: pd.DataFrame,
    window: tuple[float, float],
    prior_shape: float = 0.5,
) -> RatePosterior:
    """Fit the annual war rate over ``window`` = (start, end), inclusive."""
    start, end = window
    n = int(((episodes["start"] >= start) & (episodes["start"] <= end)).sum())
    exposure = float(end - start + 1)
    return RatePosterior(
        shape=prior_shape + n, rate=exposure, events=n, exposure=exposure
    )


def backtest(
    df: pd.DataFrame,
    split_year: float,
    min_scale: int = MEGA_SCALE,
    merge_gap: int = 5,
) -> dict:
    """Fit on everything before ``split_year``, score the years after it.

    Fitting on the pre-industrial record under-predicts the 20th century by a
    wide margin, which is the evidence that the onset rate is non-stationary.
    """
    episodes = conflict_episodes(df, min_scale=min_scale, merge_gap=merge_gap)
    data_start, data_end = df["year"].min(), df["year"].max()

    train = fit_rate(episodes, (data_start, split_year - 1))
    horizon = data_end - split_year + 1
    observed = int(
        ((episodes["start"] >= split_year) & (episodes["start"] <= data_end)).sum()
    )
    return {
        "split_year": split_year,
        "train_events": train.events,
        "train_years": train.exposure,
        "train_rate": train.mean,
        "horizon_years": horizon,
        "predicted_p_at_least_one": train.p_within(horizon),
        "expected_events": train.mean * horizon,
        "observed_events": observed,
    }
