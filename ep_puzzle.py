"""
Equity Premium Puzzle: Analysis using CCAPM model
Data: Yahoo Finance (S&P 500 total return) + FRED (T-bills, 10Y Treasury, CPI, real consumption)
Outputs:
    - real growth of $1 invested 1990-2025(log scale)
    - annual eequity premium(1990-2025)
    - consumption model vs data (annual equity premium)
    - longer holding periods(premium | loss)
    - consumption movement across varying equity premium
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
from pandas_datareader import data as pdr

START, END = "1989-01-01", "2025-12-31"   # pull 1989 so 1990 has a prior month
YEARS = (1990, 2025)
SUBPERIODS = {"1990-2025": (1990, 2025), "1990-2012": (1990, 2012), "2013-2025": (2013, 2025)}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. DATA
px = yf.download(["^SP500TR", "^GSPC"], start=START, end=END, interval="1mo",
                 auto_adjust=False, progress=False)["Adj Close"]
px.index = px.index.to_period("M")

fred = pdr.DataReader(["DGS3MO", "DGS10", "CPIAUCSL", "A794RX0Q048SBEA"], "fred", START, END)
daily = fred[["DGS3MO", "DGS10"]].resample("MS").mean()          # monthly average yield (%)
daily.index = daily.index.to_period("M")
cpi = fred["CPIAUCSL"].dropna(); cpi.index = cpi.index.to_period("M")
cons = fred["A794RX0Q048SBEA"].dropna()                          # real PCE per capita, quarterly

m = pd.DataFrame(index=px.index)
m["stock"] = px["^SP500TR"].pct_change()                         # total return (dividends included)
m["stock_price_only"] = px["^GSPC"].pct_change()                 # what Saxena (2025) used
m["bill"] = daily["DGS3MO"].shift(1) / 100 / 12                  # yield known at start of month


def par_bond_return(y0, y1, n=10, f=2):
    """1-month return on a 10Y par bond bought at yield y0, priced a month later at y1."""
    c = y0 / f
    t = np.arange(1, n * f + 1) / f - 1 / 12                    # remaining coupon times
    price = np.sum(c / (1 + y1 / f) ** (t * f)) + 1 / (1 + y1 / f) ** (t[-1] * f)
    return price - 1   # dirty price, so the month of coupon accrual is included


y = daily["DGS10"] / 100
m["bond"] = pd.Series([np.nan] + [par_bond_return(y.iloc[i - 1], y.iloc[i]) for i in range(1, len(y))],
                      index=y.index)
m["infl"] = cpi.pct_change()
m = m.dropna()
m = m[(m.index.year >= YEARS[0]) & (m.index.year <= YEARS[1])]
m.to_csv(os.path.join(OUT, "monthly_returns.csv"))

# annual (calendar-year) compounded returns, nominal and real
a = (1 + m).groupby(m.index.year).prod() - 1
for k in ["stock", "stock_price_only", "bill", "bond"]:
    a[k + "_real"] = (1 + a[k]) / (1 + a["infl"]) - 1
a["excess_bill"] = a["stock"] - a["bill"]
a["excess_bond"] = a["stock"] - a["bond"]
cons_a = cons.groupby(cons.index.year).mean()
a["cons_growth"] = cons_a.pct_change().reindex(a.index)
a.to_csv(os.path.join(OUT, "annual_returns.csv"))

# ---------------------------------------------------------------- 2. PREMIUM TABLE
def geo(x):
    return (np.prod(1 + x)) ** (1 / len(x)) - 1


rows = []
for name, (y0, y1) in SUBPERIODS.items():
    s = a.loc[y0:y1]
    rows.append({
        "period": name, "years": len(s),
        "stock_real_mean": s.stock_real.mean(), "stock_real_sd": s.stock_real.std(),
        "bill_real_mean": s.bill_real.mean(), "bond_real_mean": s.bond_real.mean(),
        "premium_vs_bill_arith": s.excess_bill.mean(),
        "premium_vs_bill_geo": geo(s.stock) - geo(s.bill),
        "premium_vs_bill_se": s.excess_bill.std() / np.sqrt(len(s)),
        "premium_vs_bond_arith": s.excess_bond.mean(),
        "sharpe": s.excess_bill.mean() / s.excess_bill.std(),
        "dividend_gap(TR - price only)": s.stock.mean() - s.stock_price_only.mean(),
    })
prem = pd.DataFrame(rows).set_index("period")
prem.to_csv(os.path.join(OUT, "table1_premium.csv"))

# ---------------------------------------------------------------- 3. MEHRA-PRESCOTT TEST
# Consumption CAPM (log-normal approx):  E[Re] ~= gamma * cov(Re, dc)
# Hansen-Jagannathan bound:              gamma >= Sharpe / sd(dc)
def mp_test(s):
    s = s.dropna(subset=["cons_growth"])
    dc = np.log(1 + s.cons_growth)
    re = s.excess_bill
    cov = np.cov(re, dc)[0, 1]
    return {
        "mean_cons_growth": dc.mean(), "sd_cons_growth": dc.std(),
        "corr(Re,dc)": np.corrcoef(re, dc)[0, 1], "cov(Re,dc)": cov,
        "gamma_implied_ccapm": re.mean() / cov,
        "gamma_HJ_bound": (re.mean() / re.std()) / dc.std(),
        "predicted_premium_gamma2": 2 * cov, "predicted_premium_gamma10": 10 * cov,
        "actual_premium": re.mean(),
    }


mp = pd.DataFrame({k: mp_test(a.loc[y0:y1]) for k, (y0, y1) in SUBPERIODS.items()}).T
mp.to_csv(os.path.join(OUT, "table2_mehra_prescott.csv"))

# ---------------------------------------------------------------- 4. HORIZON TEST (Siegel-Thaler)
logm = np.log(1 + m[["stock", "bill", "bond", "infl"]])
horizons = {"1 month": 1, "1 year": 12, "5 years": 60, "10 years": 120, "20 years": 240}
hz = []
for lab, h in horizons.items():
    r = logm.rolling(h).sum().dropna()
    hz.append({"horizon": lab, "windows": len(r),
               "P(stocks beat bills)": (r.stock > r.bill).mean(),
               "P(stocks beat bonds)": (r.stock > r.bond).mean(),
               "P(real stock loss)": (r.stock - r.infl < 0).mean(),
               "sd annualized stock": (r.stock / (h / 12)).std(),
               "sd annualized bill": (r.bill / (h / 12)).std()})
hz = pd.DataFrame(hz).set_index("horizon")
hz.to_csv(os.path.join(OUT, "table3_horizon.csv"))

# ---------------------------------------------------------------- 5. CHARTS
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 11})
C_STOCK, C_BOND, C_BILL, C_GRAY = "#1f4e79", "#c55a11", "#7f7f7f", "#bfbfbf"

# Fig 1: growth of $1 (real)
real = (1 + m[["stock", "bond", "bill"]]).div(1 + m["infl"], axis=0).cumprod()
fig, ax = plt.subplots(figsize=(8, 4.5))
ts = real.index.to_timestamp()
for k, c, lab in [("stock", C_STOCK, "S&P 500 (total return)"), ("bond", C_BOND, "10Y Treasury"),
                  ("bill", C_BILL, "3M T-bill")]:
    ax.plot(ts, real[k], color=c, lw=2)
    ax.annotate(f"{lab}  ${real[k].iloc[-1]:.2f}", (ts[-1], real[k].iloc[-1]),
                xytext=(5, 0), textcoords="offset points", color=c, va="center", fontsize=9)
ax.set_yscale("log"); ax.set_title("Real growth of $1 invested in Jan 1990 (log scale)", loc="left")
ax.set_xlim(ts[0], ts[-1] + pd.Timedelta(days=365 * 9))
ax.set_xticks(pd.to_datetime([f"{yr}-01-01" for yr in range(1990, 2026, 5)]), range(1990, 2026, 5))
ax.set_yticks([1, 2, 5, 10, 15], ["$1", "$2", "$5", "$10", "$15"]); ax.minorticks_off()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_growth.png")); plt.close(fig)

# Fig 2: annual excess return over bills
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(a.index, a.excess_bill * 100, color=[C_STOCK if v > 0 else C_BOND for v in a.excess_bill])
ax.axhline(a.excess_bill.mean() * 100, color="black", ls="--", lw=1)
ax.text(a.index[0], a.excess_bill.mean() * 100 + 2, f"mean = {a.excess_bill.mean()*100:.1f}%", fontsize=9)
ax.set_ylabel("Stock return minus T-bill (%)"); ax.set_title("Annual equity premium, 1990-2025", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_annual_premium.png")); plt.close(fig)

# Fig 3: predicted vs actual premium
full = mp.loc["1990-2025"]
gam = [1, 2, 5, 10]
fig, ax = plt.subplots(figsize=(8, 4.5))
vals = [g * full["cov(Re,dc)"] * 100 for g in gam] + [full.actual_premium * 100]
labels = [f"Model\nγ={g}" for g in gam] + ["Actual\n(data)"]
bars = ax.bar(labels, vals, color=[C_GRAY] * len(gam) + [C_STOCK])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}%", ha="center", fontsize=10)
ax.set_ylabel("Annual equity premium (%)")
ax.set_title(f"Consumption model vs. data: matching needs γ ≈ {full.gamma_implied_ccapm:.0f}", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_predicted_vs_actual.png")); plt.close(fig)

# Fig 4: horizon
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(hz))
ax.plot(x, hz["P(stocks beat bills)"] * 100, "o-", color=C_STOCK, lw=2, label="Stocks beat T-bills")
ax.plot(x, hz["P(real stock loss)"] * 100, "o-", color=C_BOND, lw=2, label="Stocks lose money (real)")
ax.set_xticks(x, hz.index); ax.set_ylim(0, 105); ax.set_ylabel("% of rolling windows")
ax.set_title("Longer holding periods: stocks win more, lose less", loc="left"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_horizon.png")); plt.close(fig)

# Fig 5: consumption growth vs excess return
s = a.dropna(subset=["cons_growth"])
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(s.cons_growth * 100, s.excess_bill * 100, color=C_STOCK)
for yr in [2008, 2020, 2021, 2022]:
    if yr in s.index:
        ax.annotate(str(yr), (s.cons_growth[yr] * 100, s.excess_bill[yr] * 100), xytext=(4, 4),
                    textcoords="offset points", fontsize=9)
ax.set_xlabel("Real per-capita consumption growth (%)"); ax.set_ylabel("Equity premium (%)")
ax.set_title(f"Consumption barely moves (sd {full.sd_cons_growth*100:.1f}%), stocks swing a lot", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_consumption.png")); plt.close(fig)

pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)
print(prem.T, "\n\n", mp.T, "\n\n", hz)
