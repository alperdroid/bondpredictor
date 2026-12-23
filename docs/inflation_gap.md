# Closing the 12-month gap with the published models (US)

Design, diagnosis and rule: `bondpredictor/inflation/gap.py` (fixed before scoring, 23 December 2026).  Relative RMSE against the no-change forecast of the y/y rate 12 months on; windows by forecast origin.

## Decision

* Best candidate over 2000-2026: **Month under way from the fuel-price nowcast, 11 monthly forecasts**.
* Against the headline: 2000-2026 better, to 2012 better, from 2013 not better, 2020-2026 not better.
* **The rule fails: the headline stays.**

## Rule windows

| | 2000-2026 (n=310) | to 2012 (n=156) | from 2013 (n=154) | 2020-2026 (n=70) |
|---|---|---|---|---|
| Headline: sum of 12 monthly forecasts, median of 13 models | 0.811 | 0.795 | 0.827 | 0.787 |
| Combination it replaced | 0.821 | 0.774 | 0.866 | 0.844 |
| UCSV trend | 0.890 | 0.744 | 1.014 | 1.019 |
| Month under way from the fuel-price nowcast, 11 monthly forecasts | 0.805 | 0.776 | 0.832 | 0.794 |
| Half the headline, half the UCSV trend | 0.833 | 0.755 | 0.904 | 0.896 |
| A third each: headline, the combination it replaced, UCSV | 0.820 | 0.750 | 0.884 | 0.874 |
| Tree models' sums of monthly forecasts, median | 0.834 | 0.761 | 0.899 | 0.881 |

## The published papers' windows (best published: 0.74)

| | Medeiros et al. 2001-2015 (n=180) | Goulet Coulombe 2003-2014 (n=144) |
|---|---|---|
| Headline: sum of 12 monthly forecasts, median of 13 models | 0.821 | 0.820 |
| Combination it replaced | 0.804 | 0.811 |
| UCSV trend | 0.753 | 0.753 |
| Month under way from the fuel-price nowcast, 11 monthly forecasts | 0.804 | 0.804 |
| Half the headline, half the UCSV trend | 0.772 | 0.772 |
| A third each: headline, the combination it replaced, UCSV | 0.772 | 0.776 |
| Tree models' sums of monthly forecasts, median | 0.784 | 0.783 |

## Diebold-Mariano against the headline (origins 2000-2026)

| candidate | t | p |
|---|---|---|
| Month under way from the fuel-price nowcast, 11 monthly forecasts | -0.82 | 0.415 |
| Half the headline, half the UCSV trend | +0.63 | 0.527 |
| A third each: headline, the combination it replaced, UCSV | +0.27 | 0.788 |
| Tree models' sums of monthly forecasts, median | +0.69 | 0.491 |

## Latest origin (2026-12, target 2027-11)

| | forecast |
|---|---|
