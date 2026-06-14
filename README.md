# Emirates Recommendation Predictor

A Streamlit app that trains a **LightGBM** classifier to predict whether a passenger
recommends Emirates, based on the `Emirates Airways Reviews.csv` dataset. The dashboard
shows model performance metrics and charts, lets you explore the data, and includes an
interactive simulator for live predictions.

## Dashboard

Run locally with `streamlit run app.py` and open the dashboard at
[http://localhost:8501](http://localhost:8501) (Streamlit's default port).

## Features

- End-to-end `scikit-learn` pipeline: median imputation + scaling for numeric ratings,
  most-frequent imputation + one-hot encoding for categorical features, feeding into a
  `LGBMClassifier`.
- Stratified 80/20 train/test split with Accuracy, Precision, Recall, and F1 metrics.
- Confusion matrix, ROC curve, and feature importance charts.
- Exploratory charts: recommendation rate by travel class/type, and rating
  distributions by recommendation outcome.
- **Prediction Simulator** sidebar — adjust feature values and see the live
  recommendation probability.
- **File uploader** — upload an updated CSV to automatically retrain the model and
  refresh all charts and metrics.

## Setup

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Data

Place `Emirates Airways Reviews.csv` in this directory (already included), with at
least the following columns:

- Numeric ratings: `Seating Comfort`, `Staff Service`, `Food Quality`, `Entertainment`,
  `WiFi`, `Ground Service`, `Value for Money`
- Categorical: `Travel Type`, `Travel Class`, `Status`, `Aircraft`
- Target: `Recommended` (`yes`/`no`)
