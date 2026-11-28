# StayWise — NYC Airbnb Price Intelligence

![StayWise NYC homepage preview captured from the live website](assets/staywise-homepage-preview.jpeg)

This project estimates the historical nightly asking price of an Airbnb listing in New York City from the 2019 public listing dataset. It is a learning project; estimates describe historical listings and are not current pricing advice.

## Project sequence

1. Define the price-estimation problem and review the dataset.
2. Clean missing values and invalid non-positive prices; inspect, but do not automatically clip, extreme values.
3. Explore price distributions, locations, room types, and numerical relationships.
4. Split the data before fitting preprocessing. Compare a median-price benchmark with Linear Regression, Random Forest, and Gradient Boosting pipelines.
5. Tune the regressors using the same three shuffled cross-validation folds, select by validation MAE, then evaluate once on the untouched test set.
6. Explain the selected model with SHAP global and per-listing explanations.
7. Use the saved pipeline in StayWise, with Home, Price Prediction, Market Insights, Explainable AI, and About pages.

## Run the project

Install the packages in `requirements.txt` with `python -m pip install -r requirements.txt`, then run every cell in `Notebook.ipynb` from top to bottom. The scikit-learn version is pinned to match the saved model. This regenerates the model and explanation files required by the app.

The app calculates MAE, RMSE, and R² from the saved model and held-out test files when they are present. Re-run the notebook after changing the cleaning, split, or model so the saved pipeline, test files, and explanation artifacts all describe the same run.

Start the application from this folder:

```bash
streamlit run app.py
```

## Latest model results

The current notebook run selected the tuned Gradient Boosting pipeline using the lowest mean MAE across the three cross-validation folds. On the untouched test set, it achieved:

| Metric | Test result |
| --- | ---: |
| MAE | $65.09 |
| RMSE | $182.72 |
| R² | 0.1661 |

The approximate 90th-percentile absolute cross-validation error is $123.62. It is a historical estimate of error, not a guaranteed prediction interval. The R² score is modest, so individual estimates should be interpreted with care.

## Live demo

[Open StayWise NYC](https://staywise-nyc.vercel.app/)

StayWise has a compact Home page and a full-width navigation bar that wraps on narrow screens. Price Prediction uses a clickable neighbourhood map or area selector; coordinates come from the selected neighbourhood’s listing median. The result shows a local property profile, a comparison with listings in the same neighbourhood and room type, and an approximate range based on the 90th-percentile cross-validation error. An optional form compares a second property with the same fitted model. Market Insights summarizes the current filters, compares boroughs and room types, shows the top five neighbourhoods by median asking price and listing count, and maps sampled listing locations. Explainable AI shows the three strongest local factors, baseline-to-estimate SHAP contributions when additive, and global feature importance. If SHAP is unavailable, the app labels its one-feature sensitivity fallback. Model and data files are cached for the running session; startup shows a spinner and a clear missing-file message. All prices and comparisons use historical 2019 asking prices, not current quotes or completed bookings. Home photos are responsive Unsplash context images and do not represent specific dataset rows. The app expects AB_NYC_2019.csv, final_airbnb_price_pipeline.pkl, explanation_background.csv, global_shap_importance.csv, and prediction_error_band.json; held-out test metrics also use X_test_processed.npz and y_test.csv.

## Data source and limits

The dataset is distributed through [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data), which attributes it to [Inside Airbnb](https://insideairbnb.com/get-the-data/) and lists the dataset license as CC0. The records are historical listing snapshots: they contain asking prices rather than completed booking prices, cover one city and period, and may contain collection errors or bias.
