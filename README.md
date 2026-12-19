# Equity Premium Puzzle: code

## Setup
    pip install -r requirements.txt
You need LaTeX (with the AEA class files `AEA.cls` and `aea.bst`) and pandoc only for the paper steps.

## Phase 1: class presentation
    cd phase1
    python equity_premium.py   # downloads Yahoo Finance and FRED data; writes output/*.csv and charts
    python build_deck.py       # builds Equity_Premium_Puzzle_Phase1.pptx from template.pptx
`script.py` holds the speaker notes that `build_deck.py` puts in the deck.
The CSVs in `phase1/output/` are included, so Phase 2 runs without downloading FRED data again.

## Phase 2: final paper
    cd phase2
    python analysis.py         # about 10 seconds; writes the tables and figures to output/
- Reads `../phase1/output/` (the FRED and Yahoo data from Phase 1).
- Uses Ken French's data (included in `data/`) and downloads the BEA quarterly national accounts
  file (`NipaDataQ.txt`, about 35 MB) on the first run.
- The paper uses tables t1 (bootstrap), t5 (quarterly), t6 (forecasts) and t7 (loss aversion).
  The script also writes t2, t3, t4 and t8 (T-bill timing, 1927 benchmark, risk-free rate, rare
  disasters). Those analyses were cut from the final paper.

To build the paper:
1. Copy the figures into `latex/`: from `output/`, copy `f1_bootstrap_gamma.png` to `BootstrapGamma.png`,
   `f3_forecasts_garch.png` to `ForecastsGARCH.png` and `f4_loss_aversion.png` to `LossAversion.png`.
   From `../phase1/output/`, copy `fig1_growth.png` to `GrowthOfDollar.png`,
   `fig3_predicted_vs_actual.png` to `PredictedVsActual.png` and `fig4_horizon.png` to `Horizon.png`.
2. Compile `latex/Equity_Premium_Paper.tex` with pdflatex and bibtex (this needs the AEA class files).
3. For a Word version: `python latex_to_word.py latex` (this uses the compiled .aux file and pandoc).
