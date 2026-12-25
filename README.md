# Bank Marketing Prediction

An end-to-end machine learning project that predicts whether a bank client will subscribe to a term deposit.

## Setup

```powershell
cd C:\Users\Asus\Desktop\dataset
python -m pip install -r requirements.txt
```

Place a bank marketing CSV in this folder, for example `bank.csv` or `bank-full.csv`, then train:

```powershell
python .\Bank_Marketing_prediction.py --data .\bank.csv
```

The training program can also find `bank-additional-full.csv` inside nested
folders under this project:

```powershell
python .\Bank_Marketing_prediction.py --data .\bank+marketing\bank-additional\bank-additional\bank-additional-full.csv
```

Common UCI-style columns include `age`, `job`, `marital`, `education`, `balance`, `housing`, `loan`, `contact`, `campaign`, `pdays`, `previous`, `poutcome`, and `y`.

To avoid using `duration`, a field known only after a call has ended:

```powershell
python .\Bank_Marketing_prediction.py --data .\bank.csv --exclude-duration
```

## Run the web app

```powershell
python -m streamlit run app.py
```

The app requires a trained model in `models/bank_marketing_model.joblib`.

## Data quality and EDA (Phase 1)

Generate the data quality report and graphs:

```powershell
python .\eda.py
```

The script searches nested project folders when `--data` is omitted. Reports
are written to `outputs/data_quality_report.json` and
`outputs/eda_summary.md`; graphs are written to `outputs/graphs/`.

Exact duplicate rows are not changed in the original CSV. Copies used for
EDA and future training remove duplicates with `keep="first"`. The
`unknown` text in categorical fields is preserved as an actual category rather
than silently converted to missing.

This supplied `bank-additional-full.csv` dataset has no `balance` column, so
it is not possible to create a genuine balance-distribution graph from this
file. The report records this rather than substituting unrelated data.
