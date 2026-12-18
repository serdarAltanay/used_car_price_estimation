# Used Car Price Prediction with Artificial Neural Networks and Random Forest

Semester project for the Artificial Neural Networks course, Fall 2026-2027.

The project predicts the asking price of used cars in the UK from their features. Two MLP
configurations are compared with a Random Forest and a Linear Regression baseline. All models
use the same train/validation/test split.

## Data

Source: [100,000 UK Used Car Data set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes)
(Kaggle, CC0). Only the nine brand files are used: Audi, BMW, Ford, Hyundai, Mercedes, Skoda,
Toyota, Vauxhall and Volkswagen (99,187 listings). `cclass.csv`, `focus.csv` and the two
"unclean" files are not used because they contain the same Mercedes and Ford cars.

- Inputs: brand, model, age (2020 - year; the data was collected in 2020), mileage,
  transmission, fuel type, road tax, mpg and engine size.
- Target: price in GBP. The models are trained on log(price).

### Cleaning

The data has no empty cells, but some values are wrong. The rules below use fixed thresholds
and learn nothing from the data, so they are applied before the split (`prepare_data.py`,
counts in `results/data_report.md`).

| Rule | Rows removed |
|---|---:|
| Duplicate listings (so no car is in two parts of the split) | 1,475 |
| Year after 2020 or before 1990 | 3 |
| Engine size 0 for a non-electric car (engine size missing) | 265 |
| mpg below 15 (impossible values such as 0.3 mpg) | 34 |
| Total | 1,777 (1.8%) |

97,410 cars are left. Extreme but real values are kept: very expensive cars, cars more than
20 years old, plug-in hybrids with a very high mpg and cars with £0 road tax.

### Split and preprocessing

- 70/15/15 train/validation/test split, stratified by brand, seed 42: 68,187 / 14,611 /
  14,612 cars.
- log(1 + mileage), because mileage is very skewed.
- One-hot encoding for brand, model, transmission and fuel type. Categories with fewer than
  10 cars in the training set share one "infrequent" column. Car models that are not in the
  training set also go to this column.
- StandardScaler for the numeric inputs.
- The encoder and the scaler are fitted on the training set only. For the MLPs the target is
  also standardized with the mean and standard deviation of the training set.
- Predictions are converted back to GBP with exp() before the metrics (MAE, RMSE, MAPE, R²)
  are computed.
- The validation set is used for early stopping and tuning. The test set was used once, at
  the end.

## Models

| Model | Structure | Parameters |
|---|---|---:|
| MLP-A | 175 inputs, one hidden layer of 32 (ReLU), linear output | 5,665 |
| MLP-B | 175 inputs, hidden layers of 128, 64 and 32 (ReLU, dropout 0.2), linear output | 32,897 |
| Random Forest | 300 trees, max_features 0.2 (35 of the 175 inputs), min_samples_leaf 1 | - |
| Linear Regression | least squares on the same inputs | - |

Both MLPs use MSE loss and Adam. Training stops when the validation loss has not improved for
20 epochs, and the best weights are kept. MLP-A uses learning rate 0.001 and batch size 256,
MLP-B 0.0003 and 128. The MLPs and the Random Forest are trained with 5 seeds; the tables show
mean ± standard deviation.

## Tuning

`tune.py` tries the grid below and keeps the setting with the lowest validation loss (MSE of
log price). Each MLP setting is trained with 3 seeds. For the MLPs only the learning rate and
the batch size are tuned; the two architectures are the ones from the project proposal. When
the best value was the smallest one in the grid, a smaller value was added and the search was
run again.

| Model | Grid | Chosen |
|---|---|---|
| MLP-A | learning rate 0.0003, 0.001, 0.003; batch size 128, 256, 512 | 0.001, 256 |
| MLP-B | learning rate 0.0001, 0.0003, 0.001, 0.003; batch size 128, 256, 512 | 0.0003, 128 |
| Random Forest | max_features 0.1, 0.2, 0.33, 0.5, 1.0; min_samples_leaf 1, 3, 5 | 0.2, 1 |

The settings made little difference: all nine MLP-A settings gave 7.38-7.43% validation MAPE.
All results are in `results/tuning/summary.md`.

## Test results

The test set (14,612 cars) was used once, after all settings were fixed.

| Model | MAE (£) | RMSE (£) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| MLP-A | 1,236 ± 11 | 2,174 ± 22 | 7.42 ± 0.06 | 0.9527 |
| MLP-B | 1,177 ± 8 | 2,106 ± 26 | 7.05 ± 0.03 | 0.9556 |
| Random Forest | 1,154 ± 0 | 2,129 ± 7 | 7.15 ± 0.00 | 0.9546 |
| Linear Regression | 1,788 | 3,197 | 10.68 | 0.8977 |

Differences between models, with 95% intervals from a paired bootstrap over the test cars
(2,000 samples). A negative value means the first model has the smaller error.

| Comparison | MAE (£) | MAPE (points) |
|---|---:|---:|
| MLP-B vs MLP-A | -59 (-67 to -51) | -0.37 (-0.41 to -0.32) |
| MLP-B vs Random Forest | +24 (+7 to +41) | -0.10 (-0.19 to -0.01) |
| MLP-A vs Random Forest | +83 (+64 to +101) | +0.27 (+0.17 to +0.37) |

- MLP-B is clearly better than MLP-A.
- MLP-B and the Random Forest are close. The Random Forest has the lower MAE, MLP-B the lower
  MAPE. The Random Forest is better for new cars and cars between £20k and £50k, MLP-B for
  cheap and old cars.
- For every model the test MAPE is about 0.05 points higher than the validation MAPE, also
  for Linear Regression, which was not tuned. So the validation results hold.
- A few rare, expensive cars cause a large part of the RMSE. The largest error is a 2011
  Mercedes SL with a 6.0 litre engine, listed at £149,948 and predicted at about £35,000. No
  SL in the training set has this engine.
- Cars older than 10 years are the hardest: MAPE 19.7% for MLP-B and 28.7% for the Random
  Forest (only 161 test cars).

Errors by brand, car age and price range are in `results/summary_test.md`, figures in
`results/figures/test_*.png`.

## Validation results

| Model | MAE (£) | RMSE (£) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| MLP-A | 1,211 ± 10 | 1,975 ± 16 | 7.37 ± 0.05 | 0.9570 |
| MLP-B | 1,160 ± 8 | 1,920 ± 13 | 6.99 ± 0.02 | 0.9594 |
| Random Forest | 1,130 ± 1 | 1,934 ± 2 | 7.10 ± 0.01 | 0.9588 |
| Linear Regression | 1,767 | 2,982 | 10.64 | 0.9020 |

- Tuning lowered the validation MAPE of MLP-B from 7.11% to 6.99% and of the Random Forest
  from 7.19% to 7.10%. MLP-A kept its first settings.
- The Random Forest fits the training set much better than the validation set (MAPE 2.6% vs
  7.1%). For the MLPs the gap is small (MLP-B: 6.6% vs 7.0%).

More tables: `results/summary_val.md`.

## How to run

Python 3.14 with the packages in `requirements.txt`.

```powershell
py -3.14 -m pip install -r requirements.txt
py -3.14 download_data.py              # data -> data/raw/
py -3.14 prepare_data.py               # cleaning and split
py -3.14 tune.py                       # tuning, about 40 min
py -3.14 train_baselines.py            # Linear Regression and Random Forest
py -3.14 train_mlps.py                 # MLP-A and MLP-B, about 5 min
py -3.14 make_report.py                # validation tables and figures
py -3.14 evaluate_test.py              # test evaluation, run once
py -3.14 make_report.py --split test   # test tables and figures
```

All settings are in `src/config.py`. The values found by `tune.py` were copied there by hand.
`evaluate_test.py` trains the models again with the same settings and seeds and checks that
their validation results match the saved ones before it uses the test set. The MLPs are
trained on the CPU, one thread per run with several runs in parallel. With fixed seeds the
results are the same every time.

## Project structure

```
download_data.py         download the data from Kaggle
prepare_data.py          merge, clean and split the data
tune.py                  tuning on the validation set
train_baselines.py       Linear Regression and Random Forest
train_mlps.py            MLP-A and MLP-B (PyTorch)
make_report.py           tables and figures
evaluate_test.py         final evaluation on the test set
src/config.py            all settings
src/data.py              loading, cleaning, split, preprocessing
src/models.py            MLP, training loop, baseline models
src/experiment.py        MLP training runs in parallel
src/evaluate.py          metrics and errors by group
results/                 metrics, predictions, loss curves, figures
results/tuning/          tuning results
results/interim_week11/  Week 11 progress report results (before tuning)
```

## Limitations

- The prices are asking prices, not sale prices.
- Only UK listings from one period (2020).
- No information on trim, condition or accidents.
- Very old and very expensive cars are rare, so their errors are large.

Future work: an MLP with embedding layers for brand and model (MLP-C in the proposal), data
with trim and condition information, other countries and years.
