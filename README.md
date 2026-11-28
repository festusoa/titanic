# Spaceship Titanic Survival Prediction

This project predicts whether passengers in the Kaggle **Spaceship Titanic** competition were transported to another dimension.

The script in `solve.py`:

1. Reads the training and test data.
2. Creates useful features from columns such as `Cabin`, `PassengerId`, and `Name`.
3. Trains three machine-learning models.
4. Uses five-fold cross-validation to measure performance.
5. Writes predictions to `submission.csv`.

This guide is written for beginners. No prior machine-learning experience is required.

## Problem

In `train.csv`, each row represents one passenger. The `Transported` column tells us whether that passenger was transported:

- `True` means transported
- `False` means not transported

The goal is to predict `Transported` for every passenger in `test.csv`.

The `PassengerId` column in `test.csv` identifies each passenger. The prediction file must use the passenger IDs from `test.csv` and put `True` or `False` in the `Transported` column.

## Data Files

| File | Purpose |
|---|---|
| `train.csv` | Data used to train the models; includes the answer in `Transported` |
| `test.csv` | Data for passengers whose answers must be predicted |
| `sample_submission.csv` | Example format for a Kaggle submission |
| `submission.csv` | Generated predictions ready for submission |
| `solve.py` | Complete training and prediction script |

## What the Script Learns

The script uses the passenger information in `train.csv` to find patterns associated with `Transported`.

For example, it uses:

- `HomePlanet`
- `CryoSleep`
- `Cabin`
- `Destination`
- `Age`
- `VIP`
- Spending at the ship's facilities
- Passenger name and group information

## Feature Engineering

**Feature engineering** means creating new columns that may make patterns easier for a model to learn.

The script creates features such as:

- **Group**: The group number from `PassengerId`, such as `0001` in `0001_01`.
- **GroupSize**: How many people are in the same passenger group.
- **Deck**: The letter in the cabin, such as `A`, `B`, or `C`.
- **CabinNum**: The number from the cabin, such as `0` in `B/0/P`.
- **Side**: The final cabin section, `P` or `S`.
- **Surname**: The passenger's family name.
- **TotalSpend**: Money spent across all five spending categories.
- **NoSpend**: `1` when the passenger spent nothing, otherwise `0`.
- **LuxurySpend**: Spending on `RoomService`, `Spa`, and `VRDeck`.
- **ExtrasSpend**: Spending on `FoodCourt` and `ShoppingMall`.
- **AgeGroup**: Age split into categories such as `Child`, `Teen`, and `Adult`.
- **CabinNumBin**: Cabin number split into larger ranges.
- **FamilySize**: An estimated family size based on surname.
- **Solo**: `1` when the passenger is alone in a group.
- **LargeFamily**: `1` for estimated families of four or more.

Missing values are also handled. For example:

- Numeric spending values are changed to `0`.
- Missing age values are replaced with the median age.
- Missing cabin values are replaced or converted into meaningful categories.
- Missing categorical values are filled with `Missing`.

## Models

The script trains three ensemble models:

### CatBoost

CatBoost can directly learn from category names such as `Earth`, `Europa`, and `Mars`.

### LightGBM

LightGBM is a fast gradient-boosting model. Text categories are converted to numbers before LightGBM is trained.

### XGBoost

XGBoost is another gradient-boosting model. It is also trained with numeric-encoded categories.

Each model produces a probability between `0` and `1` for each passenger. The script uses `0.5` as the decision point:

- Probability at least `0.5` becomes `True`
- Probability below `0.5` becomes `False`

## Cross-Validation

The script uses **5-fold StratifiedKFold** cross-validation:

1. It divides the training data into five parts.
2. It trains on four parts.
3. It validates on the remaining part.
4. It repeats this five times so every row is used for validation once.
5. Stratification keeps the proportion of transported passengers balanced in each fold.

This gives a better estimate of real performance than checking the model on only one train/test split.

The script reports accuracy for each model and for two probability averages called blends. The final `submission.csv` is currently created from the CatBoost probability results.

The console prints one accuracy line for each fold:

```text
Fold 1: Cat 0.8223 LGB 0.8166 XGB 0.8137
Fold 2: Cat 0.8062 LGB 0.8143 XGB 0.8131
Fold 3: Cat 0.8229 LGB 0.8068 XGB 0.8102
Fold 4: Cat 0.8216 LGB 0.8170 XGB 0.8130
Fold 5: Cat 0.8119 LGB 0.7992 XGB 0.8026
```

It then prints the overall cross-validation accuracy for each model and blend:

```text
CatBoost CV: 0.8169791786494881
LightGBM CV: 0.8107672840216266
XGBoost CV: 0.8105372138502244
blend CV: 0.8157137927067756
cat_lgb CV: 0.8157137927067756
```

For example, `CatBoost CV: 0.8169791786494881` means CatBoost correctly predicted about 81.70% of the training passengers across the cross-validation process. `Cat`, `LGB`, and `XGB` abbreviate CatBoost, LightGBM, and XGBoost. The exact numbers may change if package versions or the script's settings change.

## Installation

Open PowerShell and change into the project folder:

```powershell
cd C:\Users\USER\Desktop\titanic
```

Create a virtual environment to keep this project's packages separate from other Python projects:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn catboost lightgbm xgboost
```

## Run the Script

With the virtual environment active, run:

```powershell
python solve.py
```

While it runs, the script prints:

- `Fold 1` through `Fold 5`, showing CatBoost, LightGBM, and XGBoost accuracy for each validation fold.
- `CatBoost CV`, `LightGBM CV`, and `XGBoost CV`, showing each model's overall cross-validation accuracy.
- `blend CV` and `cat_lgb CV`, showing averaged model prediction accuracy.

At the end, it creates:

```text
submission.csv
```

## Submission Format

The result should have the same format as `sample_submission.csv`:

```csv
PassengerId,Transported
0013_01,False
0018_01,False
0019_01,True
```

You can upload `submission.csv` to the Kaggle competition page.

## Quick Start Without a Virtual Environment

If you do not need a virtual environment, install the packages globally:

```powershell
python -m pip install pandas numpy scikit-learn catboost lightgbm xgboost
python solve.py
```

Using a virtual environment is recommended because it avoids package conflicts.
