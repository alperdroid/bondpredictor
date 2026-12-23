# How the forecasts compare with published models

Published results compare only where the target, the benchmark and the sample match.  Our target is the
year-on-year inflation rate h months after the latest print, scored against a no-change forecast of that rate.
For each paper we recomputed our backtest on its window and against its benchmark where we could.  Figures
below 1 beat the benchmark.  Paper figures were read from the papers themselves (preprint or working-paper
versions where the journal versions could not be fetched); "derived" marks our own arithmetic on printed figures.
Comparison made on 19 December 2026; US 12-month headline figures updated on 22 December 2026, after it became the
sum of 12 monthly forecasts (21 December).

## Where the comparison is close

| Paper | Target, benchmark, sample | Their result | Ours on the same window |
|---|---|---|---|
| Medeiros, Vasconcelos, Veiga, Zilberman (2021), US | 12-month CPI inflation ahead vs no change of the trailing 12-month rate; revised FRED-MD, rolling windows | Random forest 0.74 (2001-2015), 0.87 (1990-2000); ridge 0.86, lasso 0.91, factor 1.10, AR 1.21, UCSV 0.89 (2001-2015) | Headline 0.82 (2001-2015): since 21 December it is built their way, from 12 monthly forecasts added up, the median of the 13 models (one step: 0.91; the combination it replaced: 0.80); built that way our random forest scores 0.78 (`inflation_accumulated.md`).  Weighted combination 0.89, 0.98; our one-step random forest 0.89, 1.16; our UCSV 0.75, 1.08; MRF 0.83 (2001-2015) |
| Goulet Coulombe (2024), macroeconomic random forest, US | 12-month CPI inflation; 2003-2014; ratios printed vs AR, re-based to the Atkeson-Ohanian no-change forecast | Best variant 0.74, random forest 0.97 (derived: their ratio to AR divided by the AO-12 column) | Headline 0.82 (the combination it replaced: 0.81), MRF 0.83, random forest 0.89, UCSV 0.75 |
| Lenza, Moutachaker, Paredes (2023/2025), euro area | HICP y/y vs no change; forecasts each quarter, targets 2002-2022, revised data | Quantile regression forest 0.81, 0.83, 1.05 at 3, 6, 12 months; Eurosystem staff projections 0.65, 0.85, 0.88 (derived from printed RMSE levels) | Headline 0.78, 0.84, 1.00 |
| Joseph, Potjagailo, Kalamara, Chakraborty, Kapetanios (BoE, 2022 version), UK | CPI y/y vs a direct AR(2); targets 2009m1-2021m11 | Main table (CPI items as predictors): best 0.98, 0.84 (ridge), 0.96 at 3, 6, 12 months, random forest 0.99, 1.07, 1.21; with macro predictors, lasso 0.92, 0.97, 0.99 | Against our AR-type benchmark: 0.82, 0.90, 0.91 |

## Less comparable

* **Goulet Coulombe, Leroux, Stevanovic, Surprenant (2022), US**: 12-month inflation against a direct AR(BIC),
  1980-2017.  Best 0.83 (kernel ridge), random forest 0.87-0.96.  Ours against our AR-type benchmark: weighted
  combination 0.90, random forest 0.89, kernel ridge 0.96; the benchmarks are not the same model.
* **Maehashi and Shintani (2020), Japan**: CPI less fresh food (not headline), against an AR(BIC); the best of
  eight methods chosen after the fact.  RMSE ratios (square roots of the printed MSE ratios) 0.68, 0.73, 0.59 at
  6, 12, 24 months (rolling windows).  Ours against our AR, headline, 2000-2018: 0.85, 0.79, 0.70.
* **Goulet Coulombe, neural Phillips curve (hemisphere net)**: ratios only as charts; the text reports gains of
  10-25% over an AR(4) four quarters ahead, by subsample, to 2024.
* **Clark, Huber, Koop, Marcellino (2024), Bayesian non-parametric (Gaussian process)**: quarterly CPI
  four quarters ahead against UC-SV, 1980-2021: MSE ratios 0.84-0.95 (RMSE ratios about 0.92-0.97).
* **Barkan et al. (2023), hierarchical recurrent nets**: one-month changes against an AR(1), pre-2019; the
  networks are within 10% of the AR.
* **Foundation models and language models**: no paper prints ratios for US CPI against no change.  Carriero,
  Pettenuzzo, Shekhar (2025) find TimesFM and Moirai at 0.82-0.91 of an AR(1) for monthly PCE price changes 3 to
  12 months ahead (1985-2019), and warn that the models' training data include FRED-MD.  Language-model forecasts
  (Faria-e-Castro and Leibovici 2024; Alam et al. 2026) are, by the authors' own account, largely in-sample.
* Not read: Faust and Wright (2013, the survey comparison) and Naghi (2024, BART); both were behind paywalls.

## Reading

* **3 to 6 months**: as good as or better than the comparable published figures (euro area level with the
  quantile regression forest; UK ahead of the Bank of England's machine-learning models at 3 and 12 months,
  behind its ridge at 6).  No
  paper reports the US y/y rate at 3 months against no change; ours is 0.58-0.60.
* **12 months, US, before 2020**: the best published models score about 0.74, our headline 0.82 (0.80 for the
  combination it replaced), and our single machine-learning models 0.83-1.09 on the same windows (0.78 for our
  random forest built from monthly forecasts).  The published studies use revised data with all
  predictors treated as available at each date, and Medeiros et al. add a November 2008 dummy; ours shift every
  series by its publication lag.  Our UCSV (0.75) matches their best.  Most of the gap comes from forecasts made
  from mid-2007 to mid-2009, when the monthly models carried the 2008 oil spike forward.  A test of four ways to
  close it (rule fixed before scoring, `docs/inflation_gap.md`) failed: leaning on the UCSV trend reaches 0.77 on
  these windows but scores 0.87-0.90 over 2020-2026 against the headline's 0.79, and the nowcast for the month
  under way helps before 2013 but not after.
* **12 months, 2020-2025**: none of these papers covers it with printed ratios.  Our headline scores 0.79 there
  (0.84 for the combination it replaced), against 1.02 for the UCSV.
* **Professional forecasters** remain ahead at 12 months: the US Survey of Professional Forecasters 0.77 against
  our headline's 0.82 (2000-2025, `docs/inflation_surveys.csv`; Diebold-Mariano p = 0.48, so not a significant
  gap); Eurosystem staff 0.88 against 1.00 for the euro
  area (2002-2022, above).

## Sources read

* Medeiros et al., working paper version (May 2018): https://apps.unive.it/server/eventi/17435/Medeiros_paper.pdf (Tables 8-10)
* Goulet Coulombe et al. (2022): https://arxiv.org/pdf/2008.12477 (Table 7)
* Goulet Coulombe (2024): https://arxiv.org/pdf/2006.12724 (Appendix Table 5)
* Lenza, Moutachaker, Paredes: https://www.ecb.europa.eu/pub/pdf/scpwps/ecb.wp2830~81049ee58f.en.pdf (Tables 3, 6) and https://www.insee.fr/en/statistiques/fichier/8204400/DT2024-12.pdf (Table 7)
* Joseph et al.: https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2021/forecasting-uk-inflation-bottom-up.pdf (Tables 2-4)
* Maehashi and Shintani: https://www.cirje.e.u-tokyo.ac.jp/research/dp/2020/2020cf1146.pdf (Table 4)
* Goulet Coulombe, neural Phillips curve: https://arxiv.org/pdf/2202.04146
* Clark, Huber, Koop, Marcellino: https://strathprints.strath.ac.uk/87038/1/Clark_etal_AAS_2023_Forecasting_inflation_using_Bayesian_nonparametric_methods.pdf (Table 1)
* Barkan et al.: https://arxiv.org/pdf/2011.07920v3 (Table 3)
* Carriero, Pettenuzzo, Shekhar: https://arxiv.org/pdf/2407.00890v5 (Tables B.1, B.2, D.1)
* Faria-e-Castro and Leibovici: https://s3.amazonaws.com/real.stlouisfed.org/wp/2023/2023-015.pdf
* Alam, Boyle, Li, Sekhposyan: https://www.frbsf.org/wp-content/uploads/wp2026-04.pdf
