# Bank Marketing Subscription Prediction — Set E

A reproducible binary-classification project to estimate whether a customer may subscribe to a bank term deposit (`y=yes/no`) before a marketing call.

## Dataset

Use the exact 4,119-row `bank-additional.csv` file required by the assessment. Download `bank-additional.zip` from the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), extract it, and copy:

`bank-additional/bank-additional.csv` → `data/bank-additional.csv`

The CSV is semicolon-delimited. This project does not include the dataset; download it from UCI and respect its CC BY 4.0 licence. Cite: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.

## Setup

Python 3.10 or later is required.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

pip install -r requirements.txt
```

## Train and evaluate

```bash
python train.py
```

The script checks the data, reports data types, missing values, target balance, unknown-category counts and numeric ranges; saves EDA plots in `figures/`; makes the required stratified 80/20 split (`random_state=42`); and performs 5-fold stratified CV on training data (`shuffle=True`, `random_state=42`).

It compares:
- DummyClassifier (most-frequent baseline)
- Logistic Regression (balanced class weights)
- Random Forest (balanced class weights)

The model with the highest mean cross-validation average precision is selected, refitted on all training data, and evaluated once on the held-out test set. The complete fitted preprocessing + model pipeline is saved to `artifacts/model.joblib`. Metrics are saved to `artifacts/metrics.json`.

## Make a prediction

```bash
python predict.py
```

Or supply another JSON record:

```bash
python predict.py --input my_customer.json --threshold 0.40
```

The input must contain the 19 allowed pre-call features. `duration` is deliberately excluded. Unseen categories are handled by `OneHotEncoder(handle_unknown="ignore")`.

## Feature and leakage decisions

`duration` is excluded because it is only known after the call has taken place. It would make a pre-call prediction unrealistic and introduce post-event leakage. The model keeps all preprocessing inside a scikit-learn Pipeline and ColumnTransformer so imputers, scaling and category encoding are fitted only on each training fold during cross-validation.

The string value `unknown` appears in categorical columns and is retained as a category rather than silently converted to a blank. Numeric missing values, if present, are median-imputed; categorical blanks are most-frequent-imputed.

## Imbalance and business interpretation

The positive `yes` class is expected to be the minority. Accuracy alone can therefore be misleading: a model predicting `no` for every customer can look accurate while identifying no potential subscribers. Precision answers how many predicted positives were truly positive; recall answers how many actual subscribers were found; F1 balances precision and recall; average precision summarizes the precision-recall trade-off.

A lower decision threshold generally increases recall and the number of customers sent to outreach, usually at the cost of lower precision. A higher threshold generally reduces outreach volume but may miss more subscribers. The operational threshold should be selected with campaign capacity and contact cost in mind.

## Special reasoning question

A feature correlated with the target has a statistical relationship with the outcome. That does not automatically make it invalid: it can be useful if it is available when the prediction is made. A feature unavailable at prediction time cannot legitimately be used in a real deployment, even if it is highly correlated with the target. For example, call `duration` may be strongly associated with subscription, but it is only known after the call; using it to decide whom to call is leakage.

## Limitations

- This is historical data from a Portuguese bank campaign, not a guarantee of performance on current customers or another bank.
- The dataset contains categorical `unknown` values; they are treated as categories.
- The default classification threshold is 0.50. It is a starting point, not a business-optimal threshold.
- The script reports actual results when run; do not invent or claim metrics before training on the supplied dataset.
- The model estimates patterns in historical data and should be monitored for drift, fairness and changing campaign conditions.

## Submission checklist

After running `train.py`, include:
- `train.py`, `predict.py`, `requirements.txt`, `README.md`, `sample_input.json`
- `artifacts/model.joblib`, `artifacts/metrics.json`, `artifacts/feature_columns.json`
- EDA and evaluation PNGs from `figures/`
- the original dataset only if permitted by your submission instructions; otherwise provide the UCI source link.
