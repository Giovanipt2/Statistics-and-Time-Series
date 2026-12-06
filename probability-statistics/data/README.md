# Data

Small public data sets used by the labs (committed so the notebooks run from a fresh clone).

| File | Content | Source |
|---|---|---|
| `teens.csv` | 1000 teenagers' social-network profiles (`;`-separated) | course material; subset of the *teens* data of B. Lantz, *Machine Learning with R* |
| `usarrests.csv` | Violent crime rates by US state, 1973 | R `datasets::USArrests`, via [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) |
| `admissions.csv` | 400 graduate school applications (admit, GRE, GPA, rank) | [UCLA OARC example data](https://stats.idre.ucla.edu/stat/data/binary.csv) |
| `co2data.csv` | GNP and CO2 emissions per capita of 28 countries | R package `mixtools` (`CO2data`) |
| `mcycle.csv` | Head acceleration in simulated motorcycle crashes | R package `MASS` (`mcycle`), via Rdatasets |
| `faithful.csv` | Old Faithful geyser eruption and waiting times | R `datasets::faithful`, via Rdatasets |

The chest CT-scan images of lab 03 (about 120 MB) are not committed: the notebook downloads them with `kagglehub`
from [Kaggle](https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images) into `chest-ctscan/` (git-ignored).
