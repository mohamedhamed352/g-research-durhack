"""Tests for HCED parsing, episode grouping and the rate model."""

import numpy as np
import pandas as pd
import pytest

import hced


class TestParseYear:
    def test_plain_year(self):
        assert hced.parse_year("1944") == 1944.0

    def test_bc_year_is_negative(self):
        assert hced.parse_year("-333") == -333.0

    def test_range_resolves_to_start_year(self):
        assert hced.parse_year("1941-1942") == 1941.0
        assert hced.parse_year("548-549") == 548.0

    def test_whitespace_tolerated(self):
        assert hced.parse_year("  1914  ") == 1914.0

    def test_unparseable_is_nan(self):
        assert np.isnan(hced.parse_year("Barcelona"))
        assert np.isnan(hced.parse_year(None))
        assert np.isnan(hced.parse_year(np.nan))


class TestNormaliseWar:
    def test_strips_list_syntax_and_case(self):
        assert hced.normalise_war("['World War I       ']") == "world war i"

    def test_collapses_repeated_entries(self):
        assert hced.normalise_war("['World War II', 'World War II']") == (
            "world war ii , world war ii"
        )

    def test_missing_is_empty(self):
        assert hced.normalise_war(np.nan) == ""


class TestLabelWorldWars:
    def test_ww2_not_matched_as_ww1(self):
        # "World War I" is a substring of "World War II".
        war = pd.Series(["World War II", "World War I"])
        year = pd.Series([1943.0, 1916.0])
        out = hced.label_world_wars(war, year)
        assert out["is_ww1"].tolist() == [False, True]
        assert out["is_ww2"].tolist() == [True, False]

    def test_mislabelled_year_is_rejected(self):
        # The source tags Riga 1709 as "World War I".
        war = pd.Series(["World War I"])
        year = pd.Series([1709.0])
        out = hced.label_world_wars(war, year)
        assert not out["is_ww1"].iloc[0]

    def test_the_two_wars_are_disjoint(self):
        war = pd.Series(["World War I", "World War II", "world war ii"])
        year = pd.Series([1916.0, 1943.0, 1944.0])
        out = hced.label_world_wars(war, year)
        assert not (out["is_ww1"] & out["is_ww2"]).any()


class TestConflictEpisodes:
    @staticmethod
    def _frame(years, scale=6):
        return pd.DataFrame({"year": [float(y) for y in years], "scale": scale})

    def test_consecutive_years_collapse_into_one_war(self):
        eps = hced.conflict_episodes(self._frame(range(1939, 1946)))
        assert len(eps) == 1
        assert eps.iloc[0]["start"] == 1939.0
        assert eps.iloc[0]["end"] == 1945.0

    def test_distant_years_stay_separate(self):
        # Two clusters, each internally within merge_gap, 21 years apart.
        eps = hced.conflict_episodes(self._frame([1914, 1915, 1918, 1939, 1940, 1945]))
        assert len(eps) == 2
        assert eps["start"].tolist() == [1914.0, 1939.0]

    def test_merge_gap_is_respected(self):
        assert len(hced.conflict_episodes(self._frame([1900, 1908]), merge_gap=5)) == 2
        assert len(hced.conflict_episodes(self._frame([1900, 1908]), merge_gap=10)) == 1

    def test_empty_input_returns_empty_frame(self):
        eps = hced.conflict_episodes(self._frame([1914], scale=2))
        assert eps.empty


class TestRatePosterior:
    def test_posterior_counts_quiet_years_as_evidence(self):
        eps = pd.DataFrame({"start": [1914.0, 1939.0, 1991.0]})
        post = hced.fit_rate(eps, (1900, 2003))
        assert post.events == 3
        assert post.exposure == 104.0
        assert post.shape == pytest.approx(3.5)

    def test_probability_grows_with_horizon(self):
        post = hced.fit_rate(pd.DataFrame({"start": [1914.0]}), (1900, 2003))
        assert post.p_within(10) < post.p_within(50) < post.p_within(200)

    def test_probability_is_bounded(self):
        post = hced.fit_rate(pd.DataFrame({"start": [1914.0]}), (1900, 2003))
        assert 0.0 < post.p_within(1) < 1.0
        assert post.p_within(10_000) < 1.0

    def test_predictive_is_wider_than_the_plug_in_estimate(self):
        post = hced.fit_rate(pd.DataFrame({"start": [1914.0, 1939.0]}), (1900, 2003))
        plug_in = 1.0 - np.exp(-post.mean * 25)
        assert post.p_within(25) < plug_in

    def test_wait_quantile_inverts_p_within(self):
        post = hced.fit_rate(pd.DataFrame({"start": [1914.0, 1939.0]}), (1900, 2003))
        t = post.wait_quantile(0.5)
        assert post.p_within(t) == pytest.approx(0.5)


class TestGammaInternals:
    """Gamma(k, scale=2) equals chi-square with 2k df, so published
    chi-square tables supply reference values."""

    def test_cdf_matches_exponential_special_case(self):
        # Gamma(1, x) is the unit exponential CDF.
        for x in (0.5, 1.0, 3.0, 12.0):
            assert hced._gammainc_lower(1.0, x) == pytest.approx(1 - np.exp(-x), rel=1e-12)

    def test_cdf_spans_both_algorithm_branches(self):
        # x < a+1 uses the series, x >= a+1 the continued fraction.
        assert hced._gammainc_lower(3.5, 1.0) == pytest.approx(0.04015963, abs=1e-8)
        assert hced._gammainc_lower(3.5, 20.0) == pytest.approx(0.99999874, abs=1e-8)

    def test_cdf_is_bounded_and_monotone(self):
        vals = [hced._gammainc_lower(3.5, x) for x in np.linspace(0.01, 40, 60)]
        assert all(0.0 <= v <= 1.0 for v in vals)
        assert all(b >= a for a, b in zip(vals, vals[1:]))

    def test_quantile_matches_chi_square_table(self):
        # chi2(7): 5th pct 2.1673, 95th pct 14.0671 -> halve for Gamma(3.5, 1).
        assert hced._gamma_ppf(0.05, 3.5) == pytest.approx(2.1673 / 2, rel=1e-3)
        assert hced._gamma_ppf(0.95, 3.5) == pytest.approx(14.0671 / 2, rel=1e-3)

    def test_quantile_inverts_the_cdf(self):
        for q in (0.01, 0.25, 0.5, 0.9, 0.99):
            x = hced._gamma_ppf(q, 2.75)
            assert hced._gammainc_lower(2.75, x) == pytest.approx(q, abs=1e-9)

    def test_rate_interval_brackets_the_mean(self):
        post = hced.fit_rate(pd.DataFrame({"start": [1914.0, 1937.0, 1991.0]}), (1900, 2003))
        lo, hi = post.rate_interval(0.90)
        assert lo < post.mean < hi

    def test_pdf_integrates_to_one(self):
        grid = np.linspace(0, 8, 400_000)
        assert np.trapezoid(hced._gamma_pdf(grid, 3.5, 4.0), grid) == pytest.approx(1.0, abs=1e-6)

    def test_pdf_is_zero_below_support(self):
        assert hced._gamma_pdf([-1.0, 0.0], 3.5, 4.0).tolist() == [0.0, 0.0]
