# TensionIndex

My final-year project asks whether conflict and climate disasters help predict monthly price shocks
in Brent crude, US wheat and European natural gas.

Short answer: they move these markets, but prices register them first. The month-end and own-price
signals predict next month's shocks for all three commodities. Monthly conflict, disaster and
geopolitical-risk indices add nothing on top of that, because markets react within days and the
indices update a month later. Where Granger causality shows up, it runs from prices to the risk
indices. The pipeline is built so faster signals (daily news, shipping chokepoints, satellite crop
data) can be tested on the same footing.

Everything on the dashboard comes from one pipeline run, and every number is recorded in
`outputs/metrics/metrics_manifest.json`.

## Running it

You need conda (or miniforge), Node 24 and pnpm 11.

```bash
pnpm run setup   # conda env "tensionindex" from environment.yml, then pnpm install
pnpm pipeline    # data -> features -> ... -> serve_data (about 13 minutes cold, hyperparameter search cached afterwards)
pnpm dev         # FastAPI :8000, Express :3001, Vite :5173
pnpm notebook    # JupyterLab on the notebook (kernel "tensionindex")
pnpm test        # unit tests
```

Open http://localhost:5173 once `pnpm dev` is up. To pull newer public data before a run, use
`conda run -n tensionindex python -m tensionindex refresh-data`, and `data-freshness` shows how
current each source is.

## How it works

```
data -> features -> hpo -> { forecast, forecast_live, granger, gti, classify } -> export -> serve_data
```

Each classifier is retrained every year on all data up to December and scored on the next twelve
months, from 2015 onward. Features on a given month only use what was known at the end of the
previous month, and `tests/unit/test_no_lookahead.py` checks that by changing every later input.
Hyperparameters are tuned on data up to 2014, and alert thresholds come only from scores produced
before each test window.

Forecasts are scored walk-forward against naive and random-walk baselines. The main one-month
forecast takes last month's closing price; ARIMA is the benchmark. The Global Tension Index is a
descriptive measure of conflict fatalities and disasters, not a predictor.

The notebook (`notebook/tensionindex.ipynb`) holds the whole pipeline code, stage by stage, with its results.

## Data

ACLED and EM-DAT need an account to refresh; the rest are public.

Prices
- Brent crude, daily: [FRED DCOILBRENTEU](https://fred.stlouisfed.org/series/DCOILBRENTEU)
- Wheat (US SRW) and European natural gas, monthly: [World Bank Pink Sheet](https://www.worldbank.org/en/research/commodity-markets)
- Henry Hub gas, monthly: [FRED MHHNGSP](https://fred.stlouisfed.org/series/MHHNGSP)
- Daily futures for the month-end features: [CBOT wheat ZW=F](https://finance.yahoo.com/quote/ZW=F) and [Dutch TTF=F](https://finance.yahoo.com/quote/TTF=F) (Yahoo Finance)

Conflict and disasters
- Conflict events: [ACLED](https://acleddata.com), plus its public monthly aggregates on [HDX](https://data.humdata.org/organization/acled)
- Natural disasters: [EM-DAT](https://www.emdat.be)

Risk, markets and weather
- Geopolitical risk, global and by country: [GPR index](https://www.matteoiacoviello.com/gpr.htm)
- Global economic policy uncertainty: [GEPU](https://www.policyuncertainty.com/global_monthly.html)
- Equity volatility: [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS)
- El Nino (Nino 3.4): [NOAA PSL](https://psl.noaa.gov/data/correlation/nina34.data)
- Food prices: [FAO Food Price Index](https://www.fao.org/worldfoodsituation/foodpricesindex/en/)
- US crude inventories: [EIA Weekly Petroleum Status Report](https://www.eia.gov/petroleum/supply/weekly/)
- Rig counts: [Baker Hughes](https://rigcount.bakerhughes.com)
- EU gas storage: [GIE AGSI](https://agsi.gie.eu)
- Wheat supply and demand: [USDA ERS Wheat Data](https://www.ers.usda.gov/data-products/wheat-data/)

## References

Published results the classifiers are compared against (a paper counts as beaten only on the same
metric):
- Zhang & Hamori (2020), crude oil crashes, Energies 13(10):2440. [doi:10.3390/en13102440](https://doi.org/10.3390/en13102440)
- Zhang & Hamori (2020), natural gas crises, Energies 13(9):2371. [doi:10.3390/en13092371](https://doi.org/10.3390/en13092371)
- Gundu (2026), next-day Brent direction, [QuantInsti EPAT project](https://www.quantinsti.com/articles/market-direction-prediction-machine-learning-epat-project/)
- Lu et al. (2021), ARMA oil forecasts, Energy Informatics 4:47. [doi:10.1186/s42162-021-00166-4](https://doi.org/10.1186/s42162-021-00166-4)
- Khan, Ben Abid & Abu Jahed (2026), farm price shocks, Discover Artificial Intelligence 6:1425. [doi:10.1007/s44163-026-01805-z](https://doi.org/10.1007/s44163-026-01805-z)
- Zelingher, Makowski & Brunelle (2021), maize price direction, Frontiers in Sustainable Food Systems 5:655206. [doi:10.3389/fsufs.2021.655206](https://doi.org/10.3389/fsufs.2021.655206)
- Dias & Rocha (2019), wheat ARIMA, LNCS 11621:167-182. [doi:10.1007/978-3-030-24302-9_13](https://doi.org/10.1007/978-3-030-24302-9_13)
- Castaneda et al. (2021), TTF trend prediction, Journal of Energy Markets 14(4):89-107. [doi:10.21314/JEM.2021.005](https://doi.org/10.21314/JEM.2021.005)

Reported results that are not comparable (random splits, very small samples, or detecting events
already under way):
- Ben Jabeur, Khalfaoui & Ben Arfi (2021), Journal of Environmental Management 298:113511
- Ghali et al. (2025), [arXiv:2508.06497](https://arxiv.org/abs/2508.06497)
- Xu & Fryzlewicz (2026), [arXiv:2609.00402](https://arxiv.org/abs/2609.00402)

Forecasting and method:
- Working (1960), the monthly-average effect behind the month-end features, Econometrica 28(4):916-918. [doi:10.2307/1907574](https://doi.org/10.2307/1907574)
- Conlon, Cotter & Eyiah-Donkor (2024), Journal of Commodity Markets 33:100378. [doi:10.1016/j.jcomm.2023.100378](https://doi.org/10.1016/j.jcomm.2023.100378)
- Benmoussa, Ellwanger & Snudden (2020), The new benchmark for forecasts of the real price of crude oil, [Bank of Canada Staff Working Paper 2020-39](https://ideas.repec.org/p/bca/bocawp/20-39.html)
- Baumeister, Huber, Lee & Ravazzolo (2025), Forecasting natural gas prices in real time, Journal of Applied Econometrics. [doi:10.1002/jae.70018](https://doi.org/10.1002/jae.70018)
- Alquist, Kilian & Vigfusson (2013), Forecasting the price of oil, Handbook of Economic Forecasting 2:427-507. [Working paper version](https://www.federalreserve.gov/econres/ifdp/forecasting-the-price-of-oil.htm)
- Kwas & Rubaszek (2021), Forecasting commodity prices: looking for a benchmark, Forecasting. [Author page](https://e-web.sgh.waw.pl/mkwas/research.php)
- Gao, Hou & Nguyen (2021), Forecasting natural gas prices using highly flexible time-varying parameter models, Economic Modelling 105:105652. [doi:10.1016/j.econmod.2021.105652](https://doi.org/10.1016/j.econmod.2021.105652)
- Chatfield (1993), Calculating interval forecasts, Journal of Business & Economic Statistics 11(2):121-135. [doi:10.1080/07350015.1993.10509938](https://doi.org/10.1080/07350015.1993.10509938)
- Lee & Scholtes (2014), Empirical prediction intervals revisited, International Journal of Forecasting 30(2):217-234. [RePEc](https://ideas.repec.org/a/eee/intfor/v30y2014i2p217-234.html)

Data:
- Raleigh et al. (2010), Introducing ACLED, Journal of Peace Research 47(5):651-660. [doi:10.1177/0022343310378914](https://doi.org/10.1177/0022343310378914)
- Caldara & Iacoviello (2022), Measuring geopolitical risk, American Economic Review 112(4):1194-1225. [doi:10.1257/aer.20191823](https://doi.org/10.1257/aer.20191823)
- Davis (2016), An index of global economic policy uncertainty, [NBER Working Paper 22740](https://www.nber.org/papers/w22740)

## Layout

```
src/tensionindex/        pipeline package (data, features, forecasting, causality, gti, classify, export, pipeline, cli)
tests/                   unit tests (synthetic data, < 1 min) and realdata integration tests
notebook/                the full pipeline as one notebook
apps/api/                FastAPI service (:8000)
apps/server/             Express data server (:3001)
apps/web/                Vue 3 + Vite dashboard (:5173)
data/ models/ outputs/   raw and processed data, model bundles, metrics, predictions, figures
environment.yml          the single Python dependency file (conda env "tensionindex")
package.json             pnpm workspace scripts (pnpm-workspace.yaml lists apps/web and apps/server)
```
