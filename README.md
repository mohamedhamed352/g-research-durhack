# WW3 Predictor

Estimating how often large-scale wars begin, from 3,500 years of battle data — and testing
whether that rate can be projected forward.

Built on the **HCED** (Historical Conflict Event Database): ~8,900 battles from 1468 BC to
AD 2003, each scored on the Lehmann-Zhukov scale (1 = under 5,000 troops, 6 = over
1,000,000). Battles at scale 5+ involve 500,000 or more combatants, the band containing
both world wars.

The headline result is a negative one, and it is the interesting part: **the data supports
a recurrence rate, but not a predicted year.**

---

## Results

Grouping the 87 scale-5+ battles into distinct wars gives **13 episodes across 3,471
years**, and **3 since 1900** (WWI 1914-20, WWII/Korea 1937-51, Gulf 1991). A Poisson–Gamma
model fitted over 1900-2003:

| | |
|---|---|
| Posterior mean rate | 0.034 war onsets / year |
| Mean recurrence | ~30 years |
| 90% credible interval | 0.010 – 0.068 /yr, i.e. **15 to 96 years** between wars |
| P(≥1 onset within 50 yr of data end) | **75%** |

### The rate is not stationary

Fit the model on everything before a cut-off, then score what actually followed:

| Fit on | Expected onsets | Observed |
|---|---|---|
| < 1500 | 1.27 | 6 |
| < 1700 | 0.82 | 5 |
| < 1800 | 0.53 | 5 |
| < 1900 | 0.32 | 3 |

It under-predicts by 5-10x at every cut-off. Partly that is measurement (size-scale
coverage improves over time), partly real industrial-era escalation — the dataset cannot
separate the two. Either way, a rate fitted on history is not a valid forecast, which is
what rules out naming a year.

### The answer moves with the thresholds

Two knobs are set by hand: the scale that counts as a "large war", and the gap separating
one war from the next. Sweeping both moves P(within 50 yr) across **45% – 92%**. Any single
figure quoted without that range is overstated.

---

## Method

The analysis lives in [`ww3_analysis.ipynb`](ww3_analysis.ipynb); the reusable pipeline and
model are in [`hced.py`](hced.py).

**1. Data integrity.** Three properties of the source file change the numbers if handled
naively:

- A blank row follows every record, so 17,762 CSV rows hold 8,881 battles.
- Some years are ranges (`"1941-1942"`). A plain `to_numeric` drops 184 of them, skewed
  towards long multi-year engagements.
- `"World War I"` is a substring of `"World War II"`, so a case-insensitive
  `str.contains("World War I")` matches 731 battles — both wars combined.

**2. Measurement bias.** The size scale is missing for 45% of battles, and not at random:
coverage runs from ~20% in the medieval record to ~67% after 1900. Any count of large
battles is a count of *scored* battles, biased towards making the modern era look
unprecedented.

**3. War-level events.** WWII alone contributes 46 scale-5+ battles, so battles are not
independent arrivals. Contiguous years collapse into episodes, making the modelled event a
war *onset*.

**4. Poisson–Gamma rate model.** Conjugate, Jeffreys prior. The exposure window runs to the
end of the data, so quiet years count as evidence. Integrating over the posterior rather
than plugging in its mean gives a genuinely wider predictive distribution — with three
events, that difference dominates.

**5. Backtest and sensitivity.** As above.

**6. Assumptions kept separate from results.** Country risk scores and scenario
probabilities of the kind usually attached to this question are assumed constants, not
estimates — the HCED holds no dyadic, economic or alliance data to fit them from. The
notebook keeps such a layer, labelled as input, and shows that its two hand-picked
constants alone move the implied year across a **37-year span** with the historical data
held fixed.

---

## Repository

| File | |
|---|---|
| [`ww3_analysis.ipynb`](ww3_analysis.ipynb) | Main analysis, 8 executed cells |
| [`hced.py`](hced.py) | Data pipeline, episode extraction, rate model |
| [`tests/test_hced.py`](tests/test_hced.py) | 28 tests over parsing, grouping and the model |
| `war-prediction.ipynb` | Earlier exploratory pass, superseded |
| `HCED Data v2.csv` | Source dataset |

`hced.py` depends only on pandas and numpy — the Gamma quantile and density it needs are
implemented directly (`_gamma_ppf`, `_gamma_pdf`), verified against chi-square tables and
numerical quadrature.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook ww3_analysis.ipynb
```

Tests:

```bash
python -m pytest tests/ -q
```

---

## Limitations

- The data ends in **2003**, so the last two decades are absent.
- Size-scale coverage is 55% overall and era-dependent; no imputation is attempted.
- Battle records cannot see wars that were deterred, and under-represent non-Western
  conflict throughout.
- Scale ≥ 5 puts the 1991 Gulf War in the same class as WWII; the dataset has no measure
  separating "large war" from "world war".

The limiting factor is the dataset, not the model. Joining to
[Correlates of War](https://correlatesofwar.org/), [UCDP](https://ucdp.uu.se/),
[SIPRI](https://www.sipri.org/) or the Militarized Interstate Disputes series is the
productive next direction.

---

## Disclaimer

Educational and research use. This is a statistical description of a historical record with
known biases — not a forecast, and explicitly not a prediction of any specific future event.
