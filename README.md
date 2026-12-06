# Statistics and Time Series

Python notebooks covering statistical inference, Bayesian MCMC, clustering and classification, mixture models, the
EM algorithm and classical time-series forecasting. Every lab question is implemented and answered, with
Monte Carlo checks of the theory.

*Coursework from the **Advanced Statistics & Probability** and **Time Series** courses, 2IA, IMT Mines Alès, 2026.*

## Highlights

- **From-scratch EM algorithms** for a normal + uniform outlier model, Gaussian mixtures, mixtures of regressions and
  mixtures of experts. They reproduce the reference R results (`mixtools::regmixEM` on `CO2data`, `normalmixEM` on
  Old Faithful) and scikit-learn's `GaussianMixture`.
- **Bayesian regression with MCMC** (Gibbs sampling and random-walk Metropolis). A Laplace prior shrinks the slope from
  0.60 to 0.54 and lowers P(β > 0.5 | y) from 0.96 to 0.76.
- **Medical image classification**: a random forest on HOG descriptors reaches **83% accuracy** on 4 classes of chest
  CT scans (40% for the majority class). The pipeline first removes 153 duplicated images, 58 of which leaked across
  the original Kaggle train/valid/test folders.
- **Mixture of 4 linear experts** on the `mcycle` crash data (number of experts chosen by BIC): in-sample RMSE of
  23 g, against 46 g for a linear regression.
- **Time series**: decomposition, differencing with unit-root tests, and simple, double and Holt-Winters exponential
  smoothing (the first two implemented recursively from their update equations).

## Contents

| # | Notebook | Topic | Methods and libraries |
|---|---|---|---|
| **Probability & statistics** | | | |
| 01 | [Estimation](probability-statistics/01-estimation/estimation.ipynb) | Maximum likelihood, quadratic risk, confidence intervals | MLE (grid, optimisers, closed form), method of moments, Monte Carlo coverage · SciPy |
| 02 | [Bayesian regression with MCMC](probability-statistics/02-bayesian-regression-mcmc/bayesian_regression_mcmc.ipynb) | Posterior inference and prior sensitivity | Gibbs sampler, random-walk Metropolis, effective sample size · NumPy |
| 03 | [Statistical learning](probability-statistics/03-statistical-learning/statistical_learning.ipynb) | Clustering, model comparison, image classification | PCA, k-means, gap statistic, hierarchical clustering, k-NN / logistic / SVM / tree / random forest, HOG · scikit-learn, scikit-image, Plotly |
| 04 | [Mixture models](probability-statistics/04-mixture-models/mixture_models.ipynb) | Gaussian mixtures and mixtures of regressions | Vectorised simulation, k-means and scaling, regression mixtures, mixture of experts (EM) · NumPy, SciPy |
| 05 | [EM algorithm](probability-statistics/05-em-algorithm/em_algorithm.ipynb) | Outlier detection, Gaussian mixtures | EM derivation and implementation, comparison with direct optimisation · SciPy, scikit-learn |
| **Time series** | | | |
| 01 | [Warm-up](time-series/01-warm-up/warm_up.ipynb) | Dates and times in Python | `datetime`, NumPy `datetime64`, pandas resampling, shifting, rolling windows · pandas, yfinance |
| 02 | [Trend and seasonality](time-series/02-seasonal-trend/seasonal_trend.ipynb) | Chickenpox cases in New York, 1931-1972 | Seasonal profiles, ACF, additive vs multiplicative decomposition · statsmodels |
| 03 | [Differencing](time-series/03-differencing/differencing.ipynb) | Removing trend and seasonality | Recursive differencing, KPSS / ADF / PP tests (`ndiffs`), ACF · pmdarima |
| 04 | [Exponential smoothing](time-series/04-exponential-smoothing/exponential_smoothing.ipynb) | Forecasting | Simple, Holt and Holt-Winters smoothing · statsmodels |

## Probability & statistics

The original labs were R notebooks on Google Colab; they are re-implemented here in Python. The algorithms that R
provided ready-made (`regmixEM`, `flexmix`, `normalmixEM`, `fviz_nbclust`, `tanglegram`) are written from scratch in a
small documented package, [`src/advanced_statistics_probability`](src/advanced_statistics_probability).

### 01 · Estimation

The lab compares estimators on simulated data. For an exponential sample, the MLE is computed four ways: grid search,
`optim`-like optimisers on the likelihood and on the log-likelihood, and the closed form 1/x̄. Two estimators of a mean
are compared by their quadratic risk. For the bound of a uniform distribution, the moment estimator (risk
a²/3n) loses to the MLE (risk 2a²/((n+1)(n+2))), as shown analytically and by simulation. Finally, the coverage of
Student intervals is exact for Gaussian data (α = 0.0505) but drops to 89% for exponential data with n = 10.

![Moment vs maximum likelihood estimators of a uniform bound](probability-statistics/01-estimation/figures/uniform_estimators.png)

### 02 · Bayesian regression with MCMC

A regression slope is estimated from 30 points. With a vague normal-gamma prior, a Gibbs sampler gives
β̂ = 0.602, close to the least-squares slope 0.601, with a 95% credible interval of [0.49, 0.71]; a posterior
predictive interval is also computed at x\* = 8. A random-walk Metropolis sampler then handles a Laplace prior. The
step size σq = 0.15 is chosen from acceptance rates (0.89 / 0.40 / 0.07) and effective sample sizes. The informative
prior pulls the slope towards 0.

![Posterior of the slope under a normal and a Laplace prior](probability-statistics/02-bayesian-regression-mcmc/figures/prior_comparison.png)

### 03 · Statistical learning

- **Unsupervised.** PCA and k-means on a teenagers' social-network data set. The elbow, silhouette and gap criteria
  disagree (no natural clusters), but a 5-cluster segmentation is easy to interpret. On `USArrests`, hierarchical
  clustering splits the states into high-crime and low-crime groups; a tanglegram shows that the Euclidean and
  Manhattan trees agree (entanglement 0.16).
- **Supervised.** Six classifiers are compared on university admissions over 100 paired random splits, before and
  after [0, 1] scaling. Scaling only helps the distance-based models (SVM 68.3% → 70.0%, k-NN 67.5% → 68.8%), and no
  model beats the 68.3% baseline by more than 2 points. On chest CT scans, HOG descriptors with a random forest
  reach 83% accuracy in cross-validation.

![Confusion matrix of the CT-scan classifier](probability-statistics/03-statistical-learning/figures/ct_confusion_matrix.png)

### 04 · Mixture models

The lab simulates a two-Gaussian mixture (the vectorised code is about 40 times faster than the loop) and shows that
k-means depends on the scaling of the variables: on `iris`, standardising lowers the adjusted Rand index from 0.73
to 0.62. A mixture of two regressions on `CO2data` separates countries whose emissions grow with wealth from those
where they stay flat. A study of the log-likelihood and BIC flags the degenerate components that appear for larger k.
Finally, a gated mixture of linear experts models the `mcycle` crash data.

![Mixture of experts on the mcycle data](probability-statistics/04-mixture-models/figures/mcycle_mixture_of_experts.png)

### 05 · EM algorithm

The EM updates are derived and implemented for normal data contaminated by uniform outliers. Four of five
initialisations converge to the same estimates, which match direct likelihood maximisation to 5 decimals; one start
collapses onto an outlier. The posterior outlier probabilities flag exactly the three distant outliers. A
two-component Gaussian mixture then models the Old Faithful waiting times (36% of waits around 54.6 min, 64% around
80.1 min).

![Posterior probability of being an outlier](probability-statistics/05-em-algorithm/figures/em_outlier_probability.png)

## Time series

### 01 · Warm-up

The warm-up covers date types in Python, NumPy and pandas, date parsing pitfalls (`'1/7/2016'` is read as
7 January), and resampling vs `asfreq`, imputation, shifts and rolling statistics on stock prices from Yahoo Finance.

### 02 · Trend and seasonality

Monthly chickenpox cases in New York (1931-1972) have a strong yearly season (≈ 1,400 cases in March-April vs ≈ 84 in
September), a downward trend after the mid-1950s and a two-year epidemic cycle. A multiplicative decomposition fits
better than an additive one (mean absolute error of 111 vs 175 cases).

![Seasonal plot of chickenpox cases](time-series/02-seasonal-trend/figures/chickenpox_seasonal_plot.png)

### 03 · Differencing

On shampoo sales, a recursive differencing operator is checked against theory: three lag-1 differences of a cubic
trend give the constant 6a, and a lag-12 difference removes a yearly sine exactly. The unit-root tests (KPSS, ADF)
suggest d = 1.

### 04 · Exponential smoothing

Simple and Holt smoothing are implemented recursively and compared with `statsmodels`. A Holt-Winters model then
forecasts quarterly visitor nights in Australia: the period of 4 quarters is found with the ACF, and the fitted
smoothing parameters are all 0, i.e. a deterministic trend plus season.

![Holt-Winters forecast](time-series/04-exponential-smoothing/figures/holt_winters_forecast.png)

## Tech stack

Python 3.12 · NumPy · SciPy · pandas · scikit-learn · statsmodels · pmdarima · scikit-image · Matplotlib · Plotly ·
yfinance · kagglehub · Jupyter · [uv](https://docs.astral.sh/uv/)

## Installation and usage

```bash
git clone https://github.com/Giovanipt2/Statistics-and-Time-Series.git
cd Statistics-and-Time-Series
uv sync                      # creates .venv with the pinned dependencies and the local package
uv run jupyter lab           # open any notebook
uv run jupyter nbconvert --to notebook --execute --inplace probability-statistics/05-em-algorithm/em_algorithm.ipynb
```

All data sets are committed except two. The CT-scan images (about 120 MB) are downloaded from Kaggle by the
statistical learning notebook on its first run, and the stock prices of the time-series warm-up come from Yahoo
Finance; both need an internet connection.

## Repository structure

```text
.
├── probability-statistics/
│   ├── 01-estimation/                 # one folder per lab: notebook + figures/
│   ├── 02-bayesian-regression-mcmc/
│   ├── 03-statistical-learning/
│   ├── 04-mixture-models/
│   ├── 05-em-algorithm/
│   └── data/                          # small public data sets (sources in data/README.md)
├── time-series/
│   ├── 01-warm-up/
│   ├── 02-seasonal-trend/
│   ├── 03-differencing/
│   ├── 04-exponential-smoothing/
│   └── data/
├── src/advanced_statistics_probability/   # MCMC, EM, mixture and clustering algorithms
├── pyproject.toml
└── uv.lock
```

## Author and acknowledgements

**Giovani Mambrim Leme**, IMT Mines Alès.

The lab statements and starter code belong to the course instructors at IMT Mines Alès (the Advanced Statistics labs
are by Nicolas Sutton-Charani). The probability & statistics labs were first solved in R on Google Colab and are
re-implemented here in Python; the time-series notebooks follow the course's Python templates.
