"""
Equity Premium Puzzle: Phase 2 analysis (final paper)

Builds on Phase 1 (../phase1/equity_premium.py). New in Phase 2:
  1. Bootstrap confidence intervals for the premium and the risk aversion (gamma) the model needs
  2. T-bill timing robustness (monthly-average vs end-of-month yield, Yahoo ^IRX)
  3. Long-run benchmark, 1927-2025, from Ken French's data library
  4. The risk-free rate puzzle (Weil 1989)
  5. Quarterly and nondurables+services consumption (BEA NIPA tables)
  6. Out-of-sample forecasts a la Saxena (2025): ARIMA and GARCH vs the historical mean
  7. Myopic loss aversion (Benartzi & Thaler 1995): which evaluation period makes the premium "fair"?
  8. Rare disasters calibration (Barro 2006)

Run:  python analysis.py
Needs: pandas, numpy, matplotlib, yfinance, statsmodels, arch
FRED series (T-bill, 10Y, CPI, annual consumption) are read from the Phase 1 output, pulled from FRED on Dec 10, 2026.
Quarterly consumption comes from the BEA NIPA flat file.
"""
import io
import os
import urllib.request
import zipfile
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
import statsmodels
import arch
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "..", "phase1", "output")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)
RNG = np.random.default_rng(2026)
NBOOT = 10_000

plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
C_STOCK, C_BOND, C_BILL, C_GRAY, C_GREEN = "#1f4e79", "#c55a11", "#7f7f7f", "#bfbfbf", "#548235"
results = {}          # headline numbers for the paper


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


# ===================================================================== 0. DATA
m = pd.read_csv(os.path.join(P1, "monthly_returns.csv"), index_col=0)
m.index = pd.PeriodIndex(m.index, freq="M")
a = pd.read_csv(os.path.join(P1, "annual_returns.csv"), index_col=0)

# Ken French: monthly and annual market excess return and 1-month T-bill, 1926-2025
ff_zip = os.path.join(DATA, "F-F_Research_Data_Factors_CSV.zip")
if not os.path.exists(ff_zip):
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
    urllib.request.urlretrieve(url, ff_zip)
raw = zipfile.ZipFile(ff_zip).read("F-F_Research_Data_Factors.csv").decode("latin-1").splitlines()
i_ann = next(i for i, l in enumerate(raw) if "Annual Factors" in l)


def ff_block(lines):
    rows = [l.split(",") for l in lines if l.strip()[:4].isdigit()]
    df = pd.DataFrame([[float(x) for x in r[1:]] for r in rows], index=[r[0].strip() for r in rows],
                      columns=["mkt_rf", "smb", "hml", "rf"]) / 100
    return df


ffm = ff_block(raw[:i_ann]); ffm.index = pd.PeriodIndex(ffm.index, freq="M")
ffa = ff_block(raw[i_ann:]); ffa.index = ffa.index.astype(int)
ffm = ffm[ffm.index.year <= 2025]; ffa = ffa.loc[1927:2025]

# ===================================================================== 1. BOOTSTRAP CIs (annual, 1990-2025)
s = a.dropna(subset=["cons_growth"]).copy()
re_, dc = s.excess_bill.values, np.log(1 + s.cons_growth.values)


def stats(re, dc):
    cov = np.cov(re, dc)[0, 1]
    return re.mean(), re.mean() / re.std(ddof=1) / dc.std(ddof=1), re.mean() / cov, np.corrcoef(re, dc)[0, 1]


point = stats(re_, dc)
draws = np.array([stats(re_[ix], dc[ix]) for ix in RNG.integers(0, len(re_), (NBOOT, len(re_)))])
ci = lambda x: np.percentile(x, [2.5, 97.5])
boot = pd.DataFrame({
    "estimate": point,
    "ci_low": [ci(draws[:, k])[0] for k in range(4)],
    "ci_high": [ci(draws[:, k])[1] for k in range(4)],
}, index=["premium", "gamma_HJ", "gamma_ccapm", "corr"])
boot.loc["gamma_ccapm", ["ci_low", "ci_high"]] = np.nan              # undefined when cov crosses zero
results["share_boot_cov_negative"] = (draws[:, 3] < 0).mean()
results["share_boot_HJ_below10"] = (draws[:, 1] < 10).mean()
boot.to_csv(os.path.join(OUT, "t1_bootstrap.csv"))

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(draws[:, 1], bins=80, color=C_STOCK, alpha=.85)
ax.set_ylim(0, ax.get_ylim()[1] * 1.15); top = ax.get_ylim()[1]
ax.axvline(10, color=C_BOND, lw=2, ls="--"); ax.text(9, top * .95, "plausible\nceiling γ = 10", color=C_BOND, ha="right", va="top", fontsize=9)
ax.axvline(point[1], color="black", lw=1.5); ax.text(point[1] + 1, top * .95, f"estimate {point[1]:.0f}", va="top", fontsize=9)
ax.set_xlabel("Minimum risk aversion γ (Hansen-Jagannathan bound)"); ax.set_ylabel("Bootstrap draws")
ax.set_title(f"Only {results['share_boot_HJ_below10']*100:.1f}% of 10,000 resamples put the bound below 10", loc="left")
ax.set_xlim(0, np.percentile(draws[:, 1], 99.5))
save(fig, "f1_bootstrap_gamma.png")

# ===================================================================== 2. T-BILL TIMING ROBUSTNESS
irx = yf.download("^IRX", start="1989-12-01", end="2026-01-01", progress=False, auto_adjust=False)["Close"].squeeze()
irx_eom = irx.resample("ME").last(); irx_eom.index = irx_eom.index.to_period("M")
irx_avg = irx.resample("ME").mean(); irx_avg.index = irx_avg.index.to_period("M")
alt = pd.DataFrame({"fred_avg_lag": m.bill,
                    "yahoo_avg_lag": irx_avg.shift(1).reindex(m.index) / 100 / 12,
                    "yahoo_eom_lag": irx_eom.shift(1).reindex(m.index) / 100 / 12}).dropna()
rob = []
for k in alt:
    ann_bill = (1 + alt[k]).groupby(alt.index.year).prod() - 1
    ex = a.stock.loc[ann_bill.index] - ann_bill
    rob.append({"t_bill_measure": k, "mean_bill": ann_bill.mean(), "premium": ex.mean(),
                "gamma_HJ": ex.mean() / ex.std() / np.log(1 + a.cons_growth.loc[ann_bill.index]).std()})
# Ken French 1-month bill and his market portfolio, as an independent cross-check
ff9 = ffa.loc[1990:2025]
rob.append({"t_bill_measure": "ken_french_1m_bill_crsp_market", "mean_bill": ff9.rf.mean(), "premium": ff9.mkt_rf.mean(),
            "gamma_HJ": ff9.mkt_rf.mean() / ff9.mkt_rf.std() / np.log(1 + a.cons_growth.loc[1990:2025]).std()})
rob = pd.DataFrame(rob).set_index("t_bill_measure")
rob.to_csv(os.path.join(OUT, "t2_tbill_robustness.csv"))

# ===================================================================== 3. LONG-RUN BENCHMARK 1927-2025
periods = {"1927-2025": (1927, 2025), "1927-1978 (Mehra-Prescott era)": (1927, 1978),
           "1979-2025": (1979, 2025), "1990-2025 (this paper)": (1990, 2025)}
lr = []
for k, (y0, y1) in periods.items():
    x = ffa.loc[y0:y1]
    lr.append({"period": k, "years": len(x), "premium": x.mkt_rf.mean(), "se": x.mkt_rf.std() / np.sqrt(len(x)),
               "sd": x.mkt_rf.std(), "sharpe": x.mkt_rf.mean() / x.mkt_rf.std(), "mean_bill_nominal": x.rf.mean()})
lr = pd.DataFrame(lr).set_index("period")
lr.to_csv(os.path.join(OUT, "t3_long_run.csv"))

roll = ffa.mkt_rf.rolling(30).mean().dropna()
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(roll.index, roll * 100, color=C_STOCK, lw=2)
ax.axhline(ffa.mkt_rf.mean() * 100, color="black", ls="--", lw=1)
ax.text(1957, ffa.mkt_rf.mean() * 100 + .4, f"1927-2025 average {ffa.mkt_rf.mean()*100:.1f}%", fontsize=9)
cap = 10 * np.log(1 + a.cons_growth.loc[1990:2025]).std() * a.excess_bill.loc[1990:2025].std()
results["max_premium_gamma10_perfect_corr"] = cap
ax.fill_between(roll.index, 0, cap * 100, color=C_GREEN, alpha=.25, label=f"most the model allows: γ = 10, perfect correlation ({cap*100:.1f}%)")
ax.set_ylim(0, None); ax.set_ylabel("Premium over T-bills (% a year)")
ax.set_xlabel("Last year of 30-year window"); ax.legend(frameon=False, loc="lower right")
ax.set_title("Every 30-year premium since 1927 exceeds the most the model allows", loc="left")
save(fig, "f2_rolling_premium.png")

# ===================================================================== 4. RISK-FREE RATE PUZZLE
g, sc = dc.mean(), dc.std(ddof=1)
actual_rf = a.bill_real.loc[1990:2025].mean()
gam_hj = point[1]
rfp = []
for gam in [1, 2, 5, 10, round(gam_hj)]:
    rf_pred = -np.log(0.99) + gam * g - 0.5 * gam ** 2 * sc ** 2
    beta_needed = np.exp(-(np.log(1 + actual_rf) - gam * g + 0.5 * gam ** 2 * sc ** 2))
    rfp.append({"gamma": gam, "predicted_real_rf_beta0.99": rf_pred, "beta_needed_to_match": beta_needed})
rfp = pd.DataFrame(rfp).set_index("gamma")
rfp.to_csv(os.path.join(OUT, "t4_riskfree_puzzle.csv"))
results.update(actual_real_rf=actual_rf, g=g, sc=sc)

# ===================================================================== 5. QUARTERLY CONSUMPTION (needs FRED CSVs)


# BEA NIPA quarterly flat file (no API key): https://apps.bea.gov/national/Release/TXT/NipaDataQ.txt
bea_file = os.path.join(DATA, "NipaDataQ.txt")
if not os.path.exists(bea_file):
    urllib.request.urlretrieve("https://apps.bea.gov/national/Release/TXT/NipaDataQ.txt", bea_file)
bea = pd.read_csv(bea_file, thousands=",")
bea.columns = ["code", "period", "value"]


def nipa(code):
    x = bea[bea.code == code].set_index("period").value.astype(float)
    x.index = pd.PeriodIndex(x.index, freq="Q")
    return x


qcons = nipa("A794RX")                                             # real PCE per capita (chained 2017 $)
# real nondurables + services: nominal spending deflated by each category's own price index
nd = nipa("DNDGRC") / nipa("DNDGRD") * 100
sv = nipa("DSERRC") / nipa("DSERRD") * 100
pop = nipa("B230RC")                                               # population (thousands)
qrows = []
if qcons is not None:
    q = m.copy(); q.index = q.index.asfreq("Q", how="end")
    qret = (1 + m).groupby(m.index.asfreq("Q")).prod() - 1
    qret["excess"] = qret.stock - qret.bill
    series = {"Total PCE per capita": qcons}
    if nd is not None and sv is not None and pop is not None:
        series["Nondurables + services per capita"] = (nd + sv) / pop
    for lab, c in series.items():
        dcq = np.log(c).diff()
        for tim, sh in [("same quarter", 0), ("next quarter", -1)]:
            d = pd.concat([qret.excess, dcq.shift(sh)], axis=1, keys=["re", "dc"]).dropna().loc["1990Q1":"2025Q4"]
            cov = np.cov(d.re, d.dc)[0, 1]
            qrows.append({"consumption": lab, "timing": tim, "quarters": len(d), "premium_ann": 4 * d.re.mean(),
                          "sd_dc_ann": 2 * d.dc.std(), "corr": d.re.corr(d.dc),
                          "gamma_HJ": d.re.mean() / d.re.std() / d.dc.std(), "gamma_ccapm": d.re.mean() / cov})
            if lab.startswith("Total") and tim == "same quarter":
                dx = d.drop([p for p in d.index if p.year in (2020, 2021)])
                qrows.append({"consumption": lab, "timing": "same quarter, excl. 2020-21", "quarters": len(dx),
                              "premium_ann": 4 * dx.re.mean(), "sd_dc_ann": 2 * dx.dc.std(), "corr": dx.re.corr(dx.dc),
                              "gamma_HJ": dx.re.mean() / dx.re.std() / dx.dc.std(), "gamma_ccapm": dx.re.mean() / np.cov(dx.re, dx.dc)[0, 1]})
    pd.DataFrame(qrows).to_csv(os.path.join(OUT, "t5_quarterly.csv"), index=False)
results["quarterly_available"] = qcons is not None

# ===================================================================== 6. FORECASTS (Saxena replication + test)
ex_m = (m.stock - m.bill)                            # monthly excess return, 1990-2025
logp = np.log((1 + m.stock_price_only).cumprod())    # log S&P price level, what Saxena modelled
split = pd.Period("2012-12", "M")
train, test = ex_m[ex_m.index <= split], ex_m[ex_m.index > split]

# (a) Saxena-style: fit once on 1990-2012, forecast 2013-2025 in one shot
ar_lvl = ARIMA(logp[logp.index <= split].values, order=(1, 1, 0), trend="t").fit()
path = ar_lvl.forecast(len(test))
saxena_price_ann = (np.exp(path[-1] - logp[split]) ** (12 / len(test)) - 1)
g_once = arch_model(train.values * 100, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
garch_mu_ann = (1 + g_once.params["mu"] / 100) ** 12 - 1

# (b) proper out-of-sample test: expanding window, re-estimated each month
hist, arp, gar = [], [], []
for t in test.index:
    y = ex_m[ex_m.index < t].values
    hist.append(y.mean())
    arp.append(ARIMA(y, order=(1, 0, 0), trend="c").fit().forecast(1)[0])
    if t.month == 1 or not gar:          # re-fit GARCH yearly to keep runtime low
        gm = arch_model(y * 100, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
    gar.append(gm.params["mu"] / 100)
fc = pd.DataFrame({"actual": test.values, "hist_mean": hist, "arima": arp, "garch_mean": gar}, index=test.index)
oos = []
for k in ["hist_mean", "arima", "garch_mean"]:
    mse = ((fc.actual - fc[k]) ** 2).mean()
    oos.append({"model": k, "rmse_monthly": np.sqrt(mse),
                "oos_r2_vs_hist": 1 - mse / ((fc.actual - fc.hist_mean) ** 2).mean(),
                "oos_r2_vs_zero": 1 - mse / (fc.actual ** 2).mean(),
                "mean_forecast_ann": 12 * fc[k].mean()})
oos = pd.DataFrame(oos).set_index("model")
oos.to_csv(os.path.join(OUT, "t6_forecasts.csv"))
results.update(saxena_style_price_forecast_ann=saxena_price_ann, garch_mu_ann_2012=garch_mu_ann,
               realized_premium_2013_2025=12 * test.mean(), realized_price_ret_2013_2025=(np.exp(logp.iloc[-1] - logp[split]) ** (12 / len(test)) - 1))

# GARCH conditional volatility on the full sample + risk-return check
gfull = arch_model(ex_m.values * 100, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
cvol = pd.Series(gfull.conditional_volatility * np.sqrt(12), index=ex_m.index)
results["garch_params"] = gfull.params.to_dict()
import statsmodels.api as sm
rr = sm.OLS(ex_m.values[1:] * 12, sm.add_constant((cvol.values[1:] / 100) ** 2)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
results.update(rr_slope=rr.params[1], rr_t=rr.tvalues[1])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.plot(fc.index.to_timestamp(), (fc.hist_mean * 12 * 100), color=C_BILL, lw=2, label="Historical mean")
ax.plot(fc.index.to_timestamp(), (fc.arima * 12 * 100), color=C_BOND, lw=1, label="ARIMA (AR(1))")
ax.plot(fc.index.to_timestamp(), (fc.garch_mean * 12 * 100), color=C_GREEN, lw=2, label="GARCH mean")
ax.axhline(12 * test.mean() * 100, color=C_STOCK, ls="--", lw=1.5, label=f"Realized 2013-25 ({12*test.mean()*100:.1f}%)")
ax.set_ylabel("Forecast premium (% a year)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Out-of-sample forecasts, 2013-2025", loc="left")
ax = axs[1]
ax.plot(cvol.index.to_timestamp(), cvol, color=C_STOCK, lw=1.2)
for lab, d in [("2008", "2008-11-01"), ("COVID", "2020-04-01"), ("2002", "2002-09-01")]:
    ax.annotate(lab, (pd.Timestamp(d), cvol.loc[pd.Period(d[:7], 'M')]), xytext=(4, 0), textcoords="offset points", fontsize=9)
ax.set_ylabel("Annualized volatility (%)"); ax.set_title("GARCH(1,1) volatility: risk clusters", loc="left")
save(fig, "f3_forecasts_garch.png")

# ===================================================================== 7. MYOPIC LOSS AVERSION (Benartzi-Thaler)
ALPHA, LAM = 0.88, 2.25                 # Tversky-Kahneman (1992) value function


def pt_value(x):
    return np.where(x >= 0, np.abs(x) ** ALPHA, -LAM * np.abs(x) ** ALPHA).mean()


def mla(stock, bill, months=range(1, 61)):
    """Prospect value of holding stocks minus bills, for each evaluation period (overlapping windows)."""
    ls, lb = np.log(1 + stock), np.log(1 + bill)
    out = []
    for h in months:
        rs = np.exp(ls.rolling(h).sum().dropna()) - 1
        rb = np.exp(lb.rolling(h).sum().dropna()) - 1
        out.append({"months": h, "V_stocks": pt_value(rs.values), "V_bills": pt_value(rb.values)})
    out = pd.DataFrame(out).set_index("months")
    out["diff"] = out.V_stocks - out.V_bills
    return out


ff_stock = ffm.mkt_rf + ffm.rf
mla_long = mla(ff_stock.loc["1927-01":], ffm.rf.loc["1927-01":])
mla_modern = mla(m.stock, m.bill)


def crossing(df):
    d = df["diff"]
    pos = d[d > 0]
    if pos.empty:
        return np.nan
    h = pos.index[0]
    if h == d.index[0]:
        return float(h)
    d0, d1 = d.loc[h - 1], d.loc[h]
    return (h - 1) + (-d0) / (d1 - d0)


results.update(mla_cross_long=crossing(mla_long), mla_cross_modern=crossing(mla_modern))


def fair_premium(stock, bill, h):
    """Premium (per year) at which a loss-averse investor with evaluation period h is indifferent."""
    lo, hi = -0.15, 0.25
    for _ in range(40):
        mid = (lo + hi) / 2
        shifted = (1 + stock) / (1 + mid) ** (1 / 12) - 1
        d = mla(shifted, bill, [h])["diff"].iloc[0]
        lo, hi = (lo, mid) if d < 0 else (mid, hi)
    return (stock - bill).mean() * 12 - mid


fp = pd.DataFrame({"months": [1, 3, 6, 12, 24, 60],
                   "fair_premium_1927_2025": [fair_premium(ff_stock.loc["1927-01":], ffm.rf.loc["1927-01":], h) for h in [1, 3, 6, 12, 24, 60]]}).set_index("months")
fp.to_csv(os.path.join(OUT, "t7_loss_aversion_fair_premium.csv"))
pd.concat({"1927-2025": mla_long, "1990-2025": mla_modern}, axis=1).to_csv(os.path.join(OUT, "t7_loss_aversion_values.csv"))

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(mla_long.index, mla_long["diff"], color=C_STOCK, lw=2, label="1927-2025 (Ken French)")
ax.plot(mla_modern.index, mla_modern["diff"], color=C_BOND, lw=2, label="1990-2025 (this paper)")
ax.axhline(0, color="black", lw=.8)
ax.axvline(12, color=C_GRAY, ls=":"); ax.text(12.5, ax.get_ylim()[0] * .8, "1 year", color=C_BILL, fontsize=9)
ax.set_xlabel("Evaluation period (months between portfolio check-ups)")
ax.set_ylabel("Prospect value: stocks minus bills")
ax.set_title("Loss-averse investors prefer stocks only if they look rarely", loc="left")
ax.legend(frameon=False)
save(fig, "f4_loss_aversion.png")

# ===================================================================== 8. RARE DISASTERS (Barro 2006)
# premium ~= gamma*sigma_c^2 + p * E[(1-b)^(-gamma) * b]  (unlevered equity, i.i.d. disasters)
# Barro's disaster sizes: 35 events with mean contraction 0.29, range 0.15-0.64. We use a uniform grid on that range
b = np.linspace(0.15, 0.64, 50)
w = np.exp(-(b - 0.15) / 0.14); w /= w.sum()       # skewed toward small disasters, mean ~0.29
p_dis = 0.017
dis = []
for gam in [2, 3, 4, 5]:
    dis.append({"gamma": gam, "normal_times": gam * sc ** 2,
                "disaster_part": p_dis * np.sum(w * (1 - b) ** (-gam) * b),
                })
dis = pd.DataFrame(dis).set_index("gamma"); dis["total"] = dis.sum(axis=1)
results["barro_mean_b"] = float(np.sum(w * b))
dis.to_csv(os.path.join(OUT, "t8_rare_disasters.csv"))

# ===================================================================== summary
pd.Series({k: v for k, v in results.items() if not isinstance(v, dict)}).to_csv(os.path.join(OUT, "headline_numbers.csv"))
pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)
for name, t in [("bootstrap", boot), ("t-bill robustness", rob), ("long run", lr), ("risk-free puzzle", rfp),
                ("forecasts", oos), ("fair premium by eval period", fp), ("rare disasters", dis)]:
    print(f"\n== {name}\n", t)
if qrows:
    print("\n== quarterly\n", pd.DataFrame(qrows))
print("\n", results)
