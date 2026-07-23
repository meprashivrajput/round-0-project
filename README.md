
Future upgrade i am planing for this 

# Hyperliquid Sentiment Analysis

An end-to-end pipeline that studies how trader behavior on Hyperliquid relates to Bitcoin market sentiment (Fear & Greed Index). It cleans both raw datasets, merges them on date, runs statistical tests, generates EDA visuals, and produces a Markdown report — all from a single command.

## What it does

1. **Load** raw trade fills and the daily Fear & Greed Index.
2. **Clean** both datasets (types, duplicates, malformed rows).
3. **Merge** trades to same-day sentiment classification and print a merge-quality report (match rate, coverage).
4. **Engineer features** (win/loss flag, sentiment buckets, daily aggregates, etc.).
5. **Explore** the data and save charts to `figures/`.
6. **Test statistically** (e.g. Welch's t-test, confidence intervals) and save results to `results/statistics.csv`.
7. **Model** relationships between sentiment and PnL/behavior.
8. **Report** everything as a Markdown file in `reports/`.

## Project structure

```
Hyperliquid-Sentiment-Analysis/
├── assets/                  # static assets
├── data/                    # raw input CSVs
├── figures/                 # generated charts (01_sentiment_distribution.png, etc.)
├── logs/                    # run logs
├── notebook/                # exploratory notebooks
├── reports/                 # generated statistical_report.md
├── results/                 # cleaned CSVs + merge_summary.json + statistics.csv
├── src/
│   ├── loader.py            # reads raw CSVs
│   ├── preprocess.py        # cleaning / type coercion
│   ├── merger.py            # date-join trades <> sentiment, merge-quality report
│   ├── feature_engineering.py
│   ├── eda.py                # exploratory charts
│   ├── statistics.py        # hypothesis tests, confidence intervals, generate_report()
│   ├── visualization.py     # plotting helpers
│   ├── modeling.py          # statistical / predictive models
│   ├── reporting.py         # assembles the final Markdown report
│   ├── dashboard.py         # optional interactive dashboard
│   └── utils.py
├── tests/                   # unit tests
├── config.py                # paths, thresholds, constants
├── main.py                  # runs the full pipeline end-to-end
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the full pipeline:

```bash
python main.py
```

This will clean both datasets, merge them, print a merge-quality report to the terminal, generate EDA charts into `figures/`, run statistical tests into `results/statistics.csv`, and write the final report to `reports/statistical_report.md`.

Run a single stage during development, e.g.:

```bash
python -m src.eda
python -m src.statistics
```

## Automating this with AI 

This pipeline is intentionally modular (one file per stage) so an AI coding agent can operate it directly instead of you running each command by hand. With **[Ai Code](https://Ai.com/product/Ai-code)** installed in this repo, you can hand off work like:

- **Run the pipeline and summarize results:**
  > "Run `main.py`, then read `reports/statistical_report.md` and give me the 3 most important findings."
- **Investigate a metric:**
  > "Coverage is only 87.24% — find out which trades in `data/` aren't matching a sentiment date in `merger.py` and fix it."
- **Extend the analysis:**
  > "Add a new stage to `statistics.py` that computes win rate by sentiment bucket with a chi-square test, save it to `results/`, and include it in the generated report."
- **Keep the report current:**
  > "Every time `data/` changes, re-run the pipeline and update `reports/statistical_report.md`."
- **Debug a failing stage:**
  > "`python main.py` is failing at Stage 5 — find the bug in `statistics.py` and fix it, then re-run to confirm."

### Suggested setup for agentic automation

1. **Give the agent the whole repo as context.** Ai Code reads `src/`, `config.py`, and `main.py` directly, so it can trace a bug or add a feature across files without you pointing it to each one.
2. **Add a `Ai.md`** at the repo root with project-specific conventions (e.g. "charts go in `figures/` numbered sequentially", "all new stats go through `statistics.generate_report()`") so the agent follows your existing structure instead of inventing its own.
3. **Wire it into CI (optional).** A scheduled GitHub Action can invoke Ai Code headlessly to re-run `main.py` whenever `data/` is updated, open a PR with refreshed `figures/`, `results/`, and `reports/`, and flag any stage that fails.
4. **Use it for review, not just generation.** Ask it to sanity-check `merger.py`'s join logic or `statistics.py`'s test assumptions before you trust the numbers in the report — an agent is as useful for auditing existing pipeline code as for writing new stages.

## Requirements

- Python 3.13
- pandas, numpy, scipy, matplotlib/seaborn (see `requirements.txt`)

## License

See `LICENSE`.
