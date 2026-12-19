# Blood Glucose Prediction from CGM Data Using Deep Learning

Bachelor's thesis, Ala-Too International University, 2026–2027
Author: Bermet Temirbaeva
Supervisor: Azhar Kazakbaeva

## Goal
Forecast glucose 30 and 60 minutes ahead from CGM data in people with
type 1 and type 2 diabetes.

## Research questions
- RQ1: How much do deep learning models (LSTM and TCN) improve over
  statistical and classical machine-learning baselines?
- RQ2: Do insulin, carbohydrate, activity and time-of-day inputs improve
  the prediction compared with CGM-only input?
- RQ3: How well do the models generalize to unseen patients, and does
  fine-tuning on a small amount of their data help?

## Structure
- data/ – datasets (not uploaded)
- src/data.py – loading, cleaning, 15-minute grid, splitting by time
- src/models.py – baselines, LSTM, TCN
- notebooks/01–03 – data exploration and sensor check
- notebooks/04_rq1_compare.py – experiment for RQ1
- docs/ – tables, figures, AI usage log

## How to run
1. `py -m pip install -r requirements.txt`
2. Put T1D-UOM into `data/t1d_uom/Glucose Data` and ShanghaiT2DM into
   `data/shanghai/Shanghai_T2DM`
3. `py notebooks/04_rq1_compare.py t1d`
4. `py notebooks/04_rq1_compare.py t2d`

## Data
- T1D-UOM (type 1): https://zenodo.org/records/15806142
- ShanghaiT2DM (type 2): https://doi.org/10.6084/m9.figshare.c.6310860

## Status
Work in progress. Research prototype, not a medical device.
