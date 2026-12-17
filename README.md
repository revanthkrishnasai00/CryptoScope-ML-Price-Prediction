# CryptoScope

**Next-Day Closing Price Prediction of Litecoin and Ethereum Using Classical Machine Learning**

Essentials of Data Science (CS5113) | M.Tech | Mahindra University  
Course Instructor: Dr. Nidhi Goyal

## Overview

CryptoScope is a data science project that investigates whether historical cryptocurrency trading data can be used to predict the next day's closing price. We focus on Litecoin (LTC/USD) and Ethereum (ETH/USD), using genuine daily market records collected from Kraken.

We began with a published stock-price prediction methodology and extended it to cryptocurrency markets. Rather than relying on a neural network or choosing a single algorithm in advance, we use LazyPredict to screen classical regression models, followed by hyperparameter optimization, feature selection and chronological evaluation. We also developed a Streamlit dashboard to make the analysis and predictions easier to explore.

Our main objective is not simply to obtain a high R² score, but to determine whether the models can outperform a straightforward forecast that uses today's closing price as tomorrow's predicted price.

## Objectives

- Collect and verify long-term cryptocurrency market data from a public source.
- Understand price behaviour, trading volume, volatility and feature relationships through exploratory data analysis.
- Compare classical regression algorithms on a consistent forecasting task.
- Study the effect of return prediction, additional features, regularization and feature reduction.
- Evaluate forecasting performance against a previous-close baseline without randomly shuffling time-series observations.
- Present the results and next-day forecasts through an interactive dashboard.

## Dataset

| Attribute | Description |
|---|---|
| Source | [Kraken historical OHLCVT data](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data) |
| Recent records | [Kraken public OHLC API](https://docs.kraken.com/api/docs/rest-api/get-ohlc-data/) |
| Assets | Litecoin (LTC/USD), Ethereum (ETH/USD) |
| Requested period | 27 November 2015 – 26 November 2026 |
| Frequency | Daily, completed UTC candles |
| Raw fields | Date, Open, High, Low, Close, Volume, Trades |
| Target | Next-day closing price in USD |

The historical archive is downloaded and checked against its published checksum. Only the required daily trading-pair files are extracted. Recent completed candles are appended from Kraken's public API, and overlapping dates are deduplicated.

The saved archive-extraction output contains 3,958 Litecoin records and 3,960 Ethereum records through 30 September 2026. Full-period coverage must be checked after the API update. Missing observations are not replaced with invented prices. The requested 11-year period is a target, not a guarantee of uninterrupted coverage.

## Methodology

```mermaid
flowchart TD
    A[Kraken historical archive and public API] --> B[Data verification and cleaning]
    B --> C[Exploratory data analysis]
    C --> D[Feature engineering]
    D --> E[Chronological train / validation / test split]
    E --> F[LazyPredict model screening]
    F --> G[Top three distinct algorithms per asset]
    G --> H[Time-series hyperparameter optimization]
    H --> I[Permutation importance and feature selection]
    I --> J[Validation-based model selection]
    J --> K[Final test evaluation and baseline comparison]
    K --> L[Streamlit dashboard]
```

### Feature engineering

The seven original features are adapted from the reference paper. Five additional features are introduced to capture momentum and relative volatility.

| Feature | Description |
|---|---|
| H-L | High minus Low |
| O-C | Open minus Close |
| MA_7 | Seven-day closing-price moving average |
| MA_14 | Fourteen-day closing-price moving average |
| MA_21 | Twenty-one-day closing-price moving average |
| STD_7 | Seven-day closing-price standard deviation |
| Volume | Daily trading volume |
| Return_1 | One-day percentage change, expressed as a decimal |
| Return_5 | Five-day percentage change, expressed as a decimal |
| MA_7_Gap | Close / MA_7 − 1 |
| MA_21_Gap | Close / MA_21 − 1 |
| Volatility_7 | Seven-day standard deviation of daily returns |

All features are computed using information available through the current completed trading day. The next day's price is the target, not an input. Incomplete feature windows and missing targets are excluded.

### Experimental configurations

| Configuration | Number of features | Prediction target |
|---|---:|---|
| Original | 7 | Absolute closing price |
| Modified | 7 | Next-day return |
| Enhanced | 12 | Next-day return |

When a model predicts the next-day return, the closing price is reconstructed as:

`Predicted closing price = Current closing price × (1 + Predicted return)`

### Machine learning algorithms

The notebook configures 16 classical regression candidates:

| Group | Algorithms |
|---|---|
| Linear and statistical | Linear Regression, Ridge, Lasso, Elastic Net, Bayesian Ridge, Huber Regression |
| Distance and kernel based | K-Nearest Neighbors, Support Vector Regression |
| Tree and bagging based | Decision Tree, Random Forest, Extra Trees |
| Boosting based | AdaBoost, Gradient Boosting, Histogram Gradient Boosting, XGBoost, LightGBM |

LazyPredict automates the initial comparison. Up to 98 validation evaluations are possible across two assets, three configurations and two previous-close baselines, depending on successful model execution. No neural networks are used in the revised cryptocurrency workflow.

### Training and evaluation

| Partition | Target dates | Purpose |
|---|---|---|
| Training | Available history through 2022 | Fit the models |
| Validation | 2023 | Select algorithms, configurations and features |
| Testing | 2024 – 26 November 2026 | Evaluate the selected models |

We select three distinct algorithms per asset using validation RMSE. RandomizedSearchCV with TimeSeriesSplit is used for hyperparameter optimization, and permutation importance is used to rank features. Candidate subsets of 3, 5, 7 and all available features are compared. The chosen model is then refitted using training and validation data combined.

The notebook also investigates rolling-window training and prediction shrinkage as exploratory improvements. A fresh holdout is needed to independently confirm any changes motivated by previously inspected test results.

## Performance metrics

| Metric | Interpretation |
|---|---|
| RMSE | Root mean squared error; lower is better |
| MAE | Mean absolute error; lower is better |
| MAPE | Mean absolute percentage error; lower is better |
| MBE | Mean bias error (actual minus predicted); closer to zero is better |
| R² | Explained variation in the target; not a percentage accuracy measure |
| Directional accuracy | Percentage of matching price-change directions |
| Skill score | Percentage RMSE improvement over the previous-close baseline |

`Skill score = 100 × (1 − Model RMSE / Baseline RMSE)`

A negative skill score means the model performs worse than the previous-close forecast, even when R² is high. The previous-close baseline predicts no movement, so its directional accuracy is not a meaningful up-versus-down classification benchmark.

## Experimental findings and project status

During the initial Bitcoin–Ethereum development experiment, Ridge Regression was selected for both assets. Feature reduction retained five inputs for Bitcoin and three for Ethereum.

| Earlier development asset | Validation RMSE | Test RMSE | Test MAPE | Test R² | Test skill score |
|---|---:|---:|---:|---:|---:|
| Bitcoin | 653.6354 | 1957.3238 | 1.7907% | 0.9901 | −2.2768% |
| Ethereum | 44.0111 | 101.1209 | 2.4463% | 0.9815 | −0.4211% |

These results taught us that a close visual fit and high R² do not necessarily translate into an improvement over a naive forecasting benchmark.

We subsequently replaced Bitcoin with Litecoin to investigate another long-history cryptocurrency. The figures above are **earlier development results, not final Litecoin–Ethereum results**. The revised notebook must be executed to obtain the final comparison; the available saved evidence does not establish Litecoin's winning model or performance.

## CryptoScope dashboard

The Streamlit application is generated directly from the final section of the Colab notebook. It reads actual experiment exports instead of displaying hardcoded performance figures.

| Page | Function |
|---|---|
| Market overview | Historical prices, candlesticks, trading volume and data coverage |
| Data & features | Descriptive statistics, returns and correlations |
| Model leaderboard | Compare validation performance across ML algorithms |
| Optimization | Explore tuning, feature selection and rolling-window results |
| Test performance | Actual versus predicted prices, residuals and baseline comparison |
| Next-day forecast | Reconstruct and refit the selected model for a forecast origin |
| Methodology | Explain the research workflow, assumptions and limitations |

The forecast uses the latest available exported observations, not a live price feed. Model specifications are stored as JSON rather than executable pickle objects. Dashboard forecast refitting is separate from the notebook's historical testing experiment.

## Getting started

### Run in Google Colab (recommended)

1. Download or open `EDS_Project_Litecoin_Ethereum_Streamlit_Fresh.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run the data collection, analysis and machine learning cells in order (notebook cells 1–41, counting markdown cells).
3. Inspect the data coverage table and final evaluation results.
4. In the same runtime, run the Streamlit section (cells 43–47). It installs the dashboard dependencies, exports real results, creates the application, runs page checks and starts the server.
5. Open the generated preview URL or use the embedded Colab preview.
6. If the preview is blank, run the optional diagnostic cell (48). Run the stop cell (49) only when finished viewing the dashboard.

The large Kraken archive is reused if already present in the runtime. A future archive update may change the published part list or checksum; consult the official download page rather than bypassing integrity verification.

### Main dependencies

- Python, pandas, NumPy, Matplotlib and Seaborn
- requests, tqdm and standard Python archive utilities
- scikit-learn, LazyPredict, XGBoost and LightGBM
- Streamlit and Plotly

The notebook contains the required package-installation cells. Its Streamlit section requests `streamlit>=1.52,<2` and `plotly>=5.24,<7`.

## Repository files

Suggested layout for this repository:

```text
CryptoScope/
├── README.md
├── EDS_Project_Litecoin_Ethereum_Streamlit_Fresh.ipynb
└── CryptoScope_EDS_Detailed_Project_Report.docx
```

The notebook creates the following outputs at runtime:

```text
Litecoin_Ethereum_Results.zip
CryptoScope_Fresh/
├── app.py
├── forecast.py
├── streamlit.log
└── data/
    └── Litecoin_Ethereum_Streamlit_Data.zip
```

The archives contain real experiment outputs, prediction tables and, for the Streamlit data bundle, selected model specifications. Do not upload the multi-gigabyte Kraken archive, temporary runtime files or virtual environments to GitHub. Check the provider's data redistribution terms before publishing raw data or result bundles containing market records.

## Challenges faced and lessons learned

| Challenge | How we addressed it |
|---|---|
| Financial news API restrictions and sparse historical coverage | We investigated news sources during the stock-price precursor project, then limited the cryptocurrency study to reproducible market data rather than relying on incomplete sentiment inputs. |
| Obtaining long-term cryptocurrency data | We investigated Yahoo Finance and moved to Kraken for the requested historical period. |
| Large historical archive | We extracted only the required daily trading-pair files and used the public API for recent candles. |
| Missing dates and inconsistent variable names | We checked coverage, standardized timestamps, cleaned observations and kept asset names consistent throughout the notebook. |
| Model comparison and optimization | LazyPredict reduced repetitive model implementation; chronological validation and feature selection helped us organize the experiments. |
| High R² but negative baseline skill | We made the previous-close forecast a central benchmark and investigated rolling windows and prediction shrinkage. |
| Replacing Bitcoin with Litecoin | We updated the archive extraction, API pair and downstream asset references, and removed stale outputs from the revised notebook. |
| Windows application policy and package installation errors | We encountered a blocked pip executable, a wrong working directory, PyPI timeouts and package-resolution errors. We migrated the demo to Colab instead of disabling security controls. |
| Streamlit preview remained blank | The initial AppTest returned no application exceptions. We added page tests, fresh-port launch, proxy configuration, health checks and server logs. Full browser rendering remains to be confirmed. |

## Limitations and future work

The model relies on historical OHLCV-derived features and cannot directly account for unexpected news, regulatory developments or other external market shocks. Cryptocurrency markets are non-stationary, and a model that performs well in one period may not generalize to another. The development test period has already been examined, so subsequent changes require a new holdout for independent confirmation.

Future work includes completing the revised Litecoin–Ethereum experiment, evaluating cross-market features, testing adaptive training windows on fresh observations, statistically comparing forecast errors and confirming a stable dashboard deployment.

This project is intended for academic research and demonstration, not financial advice or automated trading.

## References and acknowledgements

1. Vijh, M., Chandola, D., Tikkiwal, V. A., & Kumar, A. (2020). *Stock Closing Price Prediction using Machine Learning Techniques*. Procedia Computer Science, 167, 599–606. [DOI](https://doi.org/10.1016/j.procs.2020.03.326).
2. [Kraken historical OHLCVT data](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data) and [public OHLC API](https://docs.kraken.com/api/docs/rest-api/get-ohlc-data/).
3. [LazyPredict](https://github.com/shankarpandala/lazypredict).
4. [Scikit-learn documentation](https://scikit-learn.org/stable/).
5. [Streamlit documentation](https://docs.streamlit.io/).
6. Dr. Nidhi Goyal, *Essentials of Data Science — Lecture 6: Project Guidelines*, Mahindra University, 2026.

We acknowledge our course instructor and the maintainers of the public data sources and open-source Python libraries used in this work. The notebook and documentation were developed with AI assistance; the reported numerical findings are based on available experiment outputs, not generated example scores.

### Contributors

Add the actual team members, roll numbers and individual contributions here before publishing the repository.
