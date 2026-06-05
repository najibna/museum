# Museum Visitor Analysis

Python pipeline for the IVADO Labs data engineering assignment: retrieve high-traffic museums from Wikipedia, join city population data from the Kaggle World Cities Database, and model the relationship between city population and museum attendance using linear regression.

## Objective

A new international museum organization includes institutions with **more than 2,000,000 annual visitors**. This project:

1. Retrieves and stores the museum list programmatically (name, city, visits)
2. Joins each museum with its city population from the [MaxMind World Cities Database](https://www.kaggle.com/datasets/max-mind/world-cities-database)
3. Trains a linear regression model to correlate population and visitor influx
4. Produces a regression plot and saved outputs for review

**Data sources**

| Source | URL | Usage |
|--------|-----|--------|
| Wikipedia | [List of most-visited museums](https://en.wikipedia.org/wiki/List_of_most-visited_museums) | Museum names, cities, visitor counts |
| Kaggle | [World Cities Database](https://www.kaggle.com/datasets/max-mind/world-cities-database) | City populations (`worldcitiespop.csv`) |

## Pipeline

```
Wikipedia  ──►  museums.csv
                    │
worldcitiespop.csv ─┴──►  joined_data.csv  ──►  linear regression  ──►  final_with_predictions.csv
                                                                               regression_plot.png
```

## Requirements

- Python 3.9+
- Dependencies listed in `requirements.txt`: pandas, matplotlib, scikit-learn, lxml, pytest

## Setup

```bash
cd museum_assignment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place `worldcitiespop.csv` in the project root. This file comes from the Kaggle dataset above. If only the zip archive is available (`archive (1).zip`), the application extracts the CSV automatically on first run.

## Usage

Run the full pipeline:

```bash
./run_app.sh
```

Or manually:

```bash
source .venv/bin/activate
python app.py
```

Run the test suite (40 tests, real Wikipedia and Kaggle data):

```bash
./run_tests.sh
```

The first test run downloads live data from Wikipedia and typically completes in 30–60 seconds.

## Outputs

| File | Description |
|------|-------------|
| `museums.csv` | Filtered museum list (visits > 2,000,000) |
| `output/joined_data.csv` | Museums joined with city population |
| `output/final_with_predictions.csv` | Joined data with regression predictions |
| `output/regression_plot.png` | Scatter plot of visits vs population with fitted line |

## Design notes

**Museum filter** — Only museums strictly above 2,000,000 annual visitors are retained, per assignment criteria.

**Wikipedia parsing** — HTML tables are parsed with pandas. Column detection handles naming variations (`museum` / `name`, `visit` / `attendance`). Visitor counts are normalized by removing commas and footnote markers.

**City matching** — Wikipedia and Kaggle use different city naming conventions. The join uses normalized lookup keys with explicit aliases where required:

| Wikipedia (museum) | Kaggle lookup key |
|--------------------|-------------------|
| New York City | new york |
| Mexico City | mexico |
| Beijing | peking |
| Vatican City | rome |

For duplicate city names in the Kaggle dataset, the row with the highest reported population is selected.

**Regression** — scikit-learn `LinearRegression` with population as the sole predictor and annual visits as the target. R² score is reported alongside the fitted equation.

## Project structure

```
museum_assignment/
├── app.py                 # Main application
├── test_app.py            # End-to-end tests (40)
├── requirements.txt       # Python dependencies
├── worldcitiespop.csv     # Kaggle city population data
├── run_app.sh             # Run pipeline
├── run_tests.sh           # Run tests
└── output/                # Generated results
```

## Troubleshooting (macOS)

**`pyexpat` / Symbol not found** — Some Homebrew Python installations require:

```bash
export DYLD_LIBRARY_PATH="/opt/homebrew/opt/expat/lib:$DYLD_LIBRARY_PATH"
```

The provided shell scripts set this automatically when applicable.

**Broken virtual environment** — Recreate if Python fails to start:

```bash
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data attribution

City data is sourced from the [MaxMind World Cities Database](https://www.kaggle.com/datasets/max-mind/world-cities-database) (see `LICENSE.txt` in the Kaggle archive). Museum data is sourced from Wikipedia at runtime.
