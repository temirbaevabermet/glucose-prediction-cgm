# Blood Glucose Prediction from CGM Data Using Deep Learning

Bachelor's thesis, Ala-Too International University, 2026–2027
Author: Bermet Temirbaeva
Supervisor: Azhar Kazakbaeva

## Goal
Forecast glucose 30 and 60 minutes ahead from CGM data.

## Research questions
- RQ1: How much do LSTM and TCN reduce RMSE and MAE compared with
  persistence, ridge regression and gradient boosting?
- RQ2: How well does a model trained on type 1 diabetes data transfer
  to Asian patients with type 2 diabetes, and does fine-tuning help?
- RQ3: How reliably and how early is hypoglycemia detected, and what
  share of forecasts falls in Clarke and Parkes zones A and B?

## Structure
- data/ – datasets (not uploaded)
- notebooks/ – data exploration and experiments
- src/ – preprocessing, models, metrics
- app/ – prototype
- docs/ – diagrams and report materials

## Data
T1D-UOM, ShanghaiT2DM. OhioT1DM: access requested.

## Status
Work in progress. Research prototype, not a medical device.