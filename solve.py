import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import ExtraTreesClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

SEED = 42
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
submission = pd.read_csv("sample_submission.csv")

def engineer(df):
    df = df.copy()
    df["Group"] = df["PassengerId"].str.split("_").str[0].astype(int)
    df["GroupSize"] = df.groupby("Group")["PassengerId"].transform("size")

    df["Deck"] = df["Cabin"].str.split("/", expand=True)[0]
    df["CabinNum"] = pd.to_numeric(df["Cabin"].str.split("/", expand=True)[1], errors="coerce")
    df["Side"] = df["Cabin"].str.split("/", expand=True)[2]
    df["Surname"] = df["Name"].str.rsplit(" ", n=1).str[-1]

    spending = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    df["TotalSpend"] = df[spending].sum(axis=1)
    df["NoSpend"] = (df["TotalSpend"] == 0).astype(int)
    df["LuxurySpend"] = df["RoomService"] + df["Spa"] + df["VRDeck"]
    df["ExtrasSpend"] = df["FoodCourt"] + df["ShoppingMall"]

    for col in ["HomePlanet", "Destination", "Deck", "Side", "Surname"]:
        df[col] = df.groupby("Group")[col].transform(
            lambda s: s.fillna(s.mode().iloc[0]) if s.notna().any() else s
        )

    df["VIP"] = df["VIP"].fillna(False)
    df["CryoSleep"] = df["CryoSleep"].fillna(False)
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["CabinNum"] = df["CabinNum"].fillna(df["CabinNum"].median())
    df["GroupSize"] = df["GroupSize"].fillna(1)
    for col in spending:
        df[col] = df[col].fillna(0)

    df["AgeGroup"] = pd.cut(
        df["Age"], [-np.inf, 12, 18, 35, 50, np.inf],
        labels=["Child", "Teen", "Young", "Adult", "Senior"]
    ).astype(object)
    df["CabinNumBin"] = pd.cut(
        df["CabinNum"], [-np.inf, 300, 600, 900, 1200, 1500, 1800, np.inf],
        labels=["0", "300", "600", "900", "1200", "1500", "1800"]
    ).astype(object)
    df["DeckSide"] = df["Deck"].astype(str) + "_" + df["Side"].astype(str)
    df["HomeDeck"] = df["HomePlanet"].astype(str) + "_" + df["Deck"].astype(str)
    df["FamilySize"] = df.groupby("Surname")["PassengerId"].transform("size")
    df["FamilySize"] = df["FamilySize"].fillna(1)
    df["Solo"] = (df["GroupSize"] == 1).astype(int)
    df["LargeFamily"] = (df["FamilySize"] >= 4).astype(int)
    df["CabinNum"] = df["CabinNum"].fillna(-1)
    df["TotalSpend"] = df["TotalSpend"].fillna(0)
    return df

train = engineer(train)
test = engineer(test)

drop = ["PassengerId", "Name", "Surname", "Transported"]
X = train.drop(columns=[c for c in drop if c in train.columns])
y = train["Transported"].astype(int)
X_test = test.drop(columns=[c for c in drop if c in test.columns])

cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
for c in cat_cols:
    X[c] = X[c].fillna("Missing").astype(str)
    X_test[c] = X_test[c].fillna("Missing").astype(str)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_cat = np.zeros(len(X))
pred_cat = np.zeros(len(X_test))
oof_lgb = np.zeros(len(X))
pred_lgb = np.zeros(len(X_test))
oof_xgb = np.zeros(len(X))
pred_xgb = np.zeros(len(X_test))

encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_enc = encoder.fit_transform(X)
X_test_enc = encoder.transform(X_test)

for fold, (tr, va) in enumerate(skf.split(X, y), 1):
    cat = CatBoostClassifier(
        iterations=1800, learning_rate=0.035, depth=6, l2_leaf_reg=4,
        loss_function="Logloss", eval_metric="Accuracy", random_seed=SEED + fold,
        od_type="Iter", od_wait=100, verbose=False, allow_writing_files=False,
        thread_count=-1
    )
    cat.fit(X.iloc[tr], y.iloc[tr], cat_features=cat_cols, eval_set=(X.iloc[va], y.iloc[va]))
    oof_cat[va] = cat.predict_proba(X.iloc[va])[:, 1]
    pred_cat += cat.predict_proba(X_test)[:, 1] / skf.n_splits

    lgb = LGBMClassifier(
        n_estimators=1200, learning_rate=0.03, num_leaves=31,
        max_depth=-1, subsample=0.85, colsample_bytree=0.85,
        reg_lambda=2.0, random_state=SEED + fold, verbosity=-1,
        n_jobs=-1
    )
    lgb.fit(X_enc[tr], y.iloc[tr], eval_set=[(X_enc[va], y.iloc[va])])
    oof_lgb[va] = lgb.predict_proba(X_enc[va])[:, 1]
    pred_lgb += lgb.predict_proba(X_test_enc)[:, 1] / skf.n_splits

    xgb = XGBClassifier(
        n_estimators=1200, learning_rate=0.03, max_depth=5,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2,
        objective="binary:logistic", eval_metric="logloss",
        random_state=SEED + fold, n_jobs=-1
    )
    xgb.fit(X_enc[tr], y.iloc[tr], eval_set=[(X_enc[va], y.iloc[va])], verbose=False)
    oof_xgb[va] = xgb.predict_proba(X_enc[va])[:, 1]
    pred_xgb += xgb.predict_proba(X_test_enc)[:, 1] / skf.n_splits

    print(f"Fold {fold}: Cat {accuracy_score(y.iloc[va], oof_cat[va] >= .5):.4f} "
          f"LGB {accuracy_score(y.iloc[va], oof_lgb[va] >= .5):.4f} "
          f"XGB {accuracy_score(y.iloc[va], oof_xgb[va] >= .5):.4f}")

print("CatBoost CV:", accuracy_score(y, oof_cat >= .5))
print("LightGBM CV:", accuracy_score(y, oof_lgb >= .5))
print("XGBoost CV:", accuracy_score(y, oof_xgb >= .5))

for name, oof, pred in [
    ("blend", (oof_cat + oof_lgb + oof_xgb) / 3,
     (pred_cat + pred_lgb + pred_xgb) / 3),
    ("cat_lgb", (oof_cat + oof_lgb) / 2, (pred_cat + pred_lgb) / 2),
]:
    acc = accuracy_score(y, oof >= .5)
    print(name, "CV:", acc)
    if name == "blend":
        submission["Transported"] = pred_cat >= .5
        submission.to_csv("submission.csv", index=False)
