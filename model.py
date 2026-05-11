"""
Taxi Data Challenge
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb


#####  Config  ##########################################################################

training  = "train_imputed.csv"
testing   = "test_imputed.csv"
output = "predictions.txt"

seed      = 42
n_splits  = 15
np.random.seed(seed)


#####  Data Loading  ####################################################################

train = pd.read_csv(training)
test  = pd.read_csv(testing)

has_weight = "weight" in train.columns


#####  Data Cleaning  ###################################################################

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # setting as Null the identified impossible coordinates
    for prefix in ("pickup", "dropoff"):
        lon, lat = f"{prefix}_longitude", f"{prefix}_latitude"
        zero  = (df[lon] == 0) & (df[lat] == 0)
        out   = (df[lon] < -75) | (df[lon] > -73) | (df[lat] < 40) | (df[lat] > 45)
        df.loc[zero | out, [lon, lat]] = np.nan

    # clipping extreme data 
    # (some results may worsen theoretically, but its not as problematic for MAE)
    df["length_time"]    = df["length_time"].clip(0, 7200)
    df["trip_distance"]  = df["trip_distance"].clip(0, 100)
    df["fare_amount"]    = df["fare_amount"].clip(2.5, 500)
    df["passenger_count"] = df["passenger_count"].clip(1, 6)

    return df


#####  Feature engineering  #############################################################

# --- Geographical Feature Helpers ----

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1r, lon1r, lat2r, lon2r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2r - lat1r, lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

def manhattan_km(lat1, lon1, lat2, lon2):
    return haversine_km(lat1, lon1, lat1, lon2) + haversine_km(lat1, lon1, lat2, lon1)

def bearing(lat1, lon1, lat2, lon2):
    lat1r, lat2r = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    x = np.sin(dlon) * np.cos(lat2r)
    y = np.cos(lat1r) * np.sin(lat2r) - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y))

landmarks = {
    "jfk":      (40.6413, -73.7781),
    "lga":      (40.7769, -73.8740),
    "ewr":      (40.6895, -74.1745),
    "times_sq": (40.7580, -73.9855),
    "wall_st":  (40.7074, -74.0113),
    "grand_ct": (40.7527, -73.9772),
}

# -------------------------------------


# --- Button percentages --------------

# TPEP preset percentages (and a couple bracketing values)
preset_percentages = [0.15, 0.18, 0.20, 0.25, 0.30]

def add_tip_button_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    hour = df["pickup_hour"]

    # Night surcharge: 8pm-6am.
    night_extra = (((hour >= 20) | (hour < 6)).astype(float) * 0.50)

    # pickup_wday convention options
    weekday_sun1 = df["pickup_wday"].between(2, 6) 
    weekday_alt  = ~df["pickup_wday"].isin([6, 7])     

    # Rush hour surcharge: 8pm-6am.
    rush_extra_sun1 = (weekday_sun1 & hour.between(16, 19)).astype(float) * 1.00
    rush_extra_alt  = (weekday_alt  & hour.between(16, 19)).astype(float) * 1.00

    # Known fixed charges: MTA tax + improvement surcharge.
    # This approximates the pre-tip total before unknown tolls.
    fixed_base = df["fare_amount"] + 0.50 + 0.30

    # Different possible bases
    df["pretip_base_no_rush"] = fixed_base + night_extra
    df["pretip_base_sun1"]    = fixed_base + night_extra + rush_extra_sun1
    df["pretip_base_alt"]     = fixed_base + night_extra + rush_extra_alt

    bases = [
        "fare_amount",
        "pretip_base_no_rush",
        "pretip_base_sun1",
        "pretip_base_alt",
    ]

 
    candidate_cols = []

    for base_name in bases:
        for p in preset_percentages:
            tag = f"{int(round(p * 100))}"
            cand = np.round(df[base_name] * p, 2)

            col = f"{base_name}_button_{tag}"
            df[col] = cand

            # Whether that payment-button amount is itself close to a whole dollar.
            df[f"{col}_dollar_gap"] = np.abs(cand - np.round(cand))

            candidate_cols.append(col)

    # Summary features over all candidate button tips.
    cand_mat = df[candidate_cols].to_numpy()
    df["button_tip_mean"] = np.mean(cand_mat, axis=1)
    df["button_tip_min"]  = np.min(cand_mat, axis=1)
    df["button_tip_max"]  = np.max(cand_mat, axis=1)
    df["button_min_dollar_gap"] = np.min(
        np.abs(cand_mat - np.round(cand_mat)),
        axis=1
    )

    return df 

# ----------------------------------


# --- General feature --------------

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Geometry
    df["haversine_km"] = haversine_km(df["pickup_latitude"], df["pickup_longitude"],
                                      df["dropoff_latitude"], df["dropoff_longitude"])
    df["manhattan_km"] = manhattan_km(df["pickup_latitude"], df["pickup_longitude"],
                                      df["dropoff_latitude"], df["dropoff_longitude"])
    df["bearing_deg"]  = bearing(df["pickup_latitude"], df["pickup_longitude"],
                                 df["dropoff_latitude"], df["dropoff_longitude"])
    df["lat_diff"] = df["dropoff_latitude"]  - df["pickup_latitude"]
    df["lon_diff"] = df["dropoff_longitude"] - df["pickup_longitude"]
    df["center_lat"] = (df["pickup_latitude"]  + df["dropoff_latitude"])  / 2
    df["center_lon"] = (df["pickup_longitude"] + df["dropoff_longitude"]) / 2

    for name, (lat, lon) in landmarks.items():
        df[f"pickup_to_{name}"]  = haversine_km(df["pickup_latitude"],  df["pickup_longitude"],  lat, lon)
        df[f"dropoff_to_{name}"] = haversine_km(df["dropoff_latitude"], df["dropoff_longitude"], lat, lon)

    df["is_airport_pickup"]  = ((df["pickup_to_jfk"]  < 2) | (df["pickup_to_lga"]  < 2) | (df["pickup_to_ewr"]  < 2)).astype(int)
    df["is_airport_dropoff"] = ((df["dropoff_to_jfk"] < 2) | (df["dropoff_to_lga"] < 2) | (df["dropoff_to_ewr"] < 2)).astype(int)

    # Time
    df["hour_sin"] = np.sin(2 * np.pi * df["pickup_hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["pickup_hour"] / 24)
    df["wday_sin"] = np.sin(2 * np.pi * df["pickup_wday"] / 7)
    df["wday_cos"] = np.cos(2 * np.pi * df["pickup_wday"] / 7)
    df["doy_sin"]  = np.sin(2 * np.pi * df["pickup_doy"]  / 365)
    df["doy_cos"]  = np.cos(2 * np.pi * df["pickup_doy"]  / 365)
    df["is_weekend"]    = df["pickup_wday"].isin([6, 7]).astype(int)
    df["is_rush_hour"]  = df["pickup_hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
    df["is_late_night"] = df["pickup_hour"].isin([0, 1, 2, 3, 4]).astype(int)
    df["is_morning"]    = df["pickup_hour"].between(5, 11).astype(int)

    # Fare, distance, time
    eps = 1e-3
    df["log_fare"]        = np.log1p(df["fare_amount"])
    df["log_distance"]    = np.log1p(df["trip_distance"])
    df["log_time"]        = np.log1p(df["length_time"])
    df["fare_per_mile"]   = df["fare_amount"]   / (df["trip_distance"] + eps)
    df["fare_per_minute"] = df["fare_amount"]   / (df["length_time"] / 60 + eps)
    df["dist_per_minute"] = df["trip_distance"] / (df["length_time"] / 60 + eps)
    df["speed_mph"]       = (df["trip_distance"] / (df["length_time"] / 3600 + eps)).clip(0, 100)
    df["fare_minus_base"] = (df["fare_amount"] - 2.5).clip(lower=0)
    df["dist_ratio"]      = df["trip_distance"] / (df["haversine_km"] * 0.621371 + eps)

    df["same_boro"] = (df["pickup_BoroCode"] == df["dropoff_BoroCode"]).astype(int)
    df["same_nta"]  = (df["pickup_NTACode"]  == df["dropoff_NTACode"]).astype(int)


    # ---- integer-aware features ----------------------------------------
    # TPEP preset button outputs: model can match observed tip to these
    for p in preset_percentages:
        tag = f"{int(p*100)}"
        df[f"tip_pct_{tag}"]       = df["fare_amount"] * p
        df[f"tip_pct_{tag}_round"] = np.round(df["fare_amount"] * p)

    # Distance to nearest integer if you tipped at the standard 20% button
    # (Repetition of above variable)
    pct20 = df["fare_amount"] * 0.20
    df["pct20_dist_to_int"] = np.abs(pct20 - np.round(pct20))

    # Fare brackets where customers tend to pick specific integer tips
    df["fare_bin"] = pd.cut(
        df["fare_amount"],
        bins=[0, 6, 10, 15, 20, 30, 50, 1000],
        labels=False, include_lowest=True,
    ).astype(float)

    # Vendor x fare interactions (Verifone/CMT preset differences)
    df["vendor_x_fare"] = df["vendor_id"] * df["fare_amount"]
    df["vendor_x_logfare"] = df["vendor_id"] * df["log_fare"]

    return df


train = clean_data(train); test = clean_data(test)
train = add_features(train); test = add_features(test)

train = add_tip_button_features(train); test = add_tip_button_features(test)


#####  Target Encoding  #################################################################

def kfold_target_encode(train_df, test_df, col, target, n_splits=5, smoothing=20, seed=seed):
    global_mean = train_df[target].mean()
    agg = train_df.groupby(col)[target].agg(["mean", "count"])
    agg["smoothed"] = (agg["count"] * agg["mean"] + smoothing * global_mean) \
                    / (agg["count"] + smoothing)
    test_enc = test_df[col].map(agg["smoothed"]).fillna(global_mean).values

    train_enc = np.full(len(train_df), global_mean, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, val_idx in kf.split(train_df):
        a = train_df.iloc[tr_idx].groupby(col)[target].agg(["mean", "count"])
        a["smoothed"] = (a["count"] * a["mean"] + smoothing * global_mean) \
                      / (a["count"] + smoothing)
        train_enc[val_idx] = train_df.iloc[val_idx][col].map(a["smoothed"]).fillna(global_mean).values
    return train_enc, test_enc


te_columns = ["pair", "pickup_NTACode", "dropoff_NTACode"]
for col in te_columns:
    if col in train.columns:
        tr_enc, te_enc = kfold_target_encode(train, test, col, target="response")
        train[f"{col}_te"], test[f"{col}_te"] = tr_enc, te_enc
        freq = train[col].value_counts(normalize=True).to_dict()
        train[f"{col}_freq"] = train[col].map(freq).fillna(0)
        test[f"{col}_freq"]  = test[col].map(freq).fillna(0)


#####  Feature Matrix  ##################################################################

drop_cols = {"response", "weight"} | set(te_columns)
features = [c for c in train.columns if c not in drop_cols and c in test.columns]

X = train[features].astype(float).values
y = train["response"].astype(float).values
weights = train["weight"].astype(float).values if has_weight else np.ones(len(y))
X_test = test[features].astype(float).values

# Auxiliary targets
fare_train = train["fare_amount"].astype(float).values
fare_test = test["fare_amount"].astype(float).values
y_pct = np.clip(y / np.maximum(fare_train, 2.5), 0.0, 0.5)         # tip-as-fraction-of-fare, capped 50%
y_isint = (np.abs(y - np.round(y)) < 1e-6).astype(int)             # boolean determining if the tip an exact integer


#####  Training  ########################################################################

# ==================================================================
# Train three 5-fold models
#    A) direct MAE regressor      -> preds_direct
#    B) tip-pct MAE regressor     -> preds_pct (multiply by fare)
#    C) integer-tip classifier    -> p_integer
# ==================================================================
params_reg = {
    "objective":        "regression_l1",
    "metric":           "mae",
    "learning_rate":    0.03,
    "num_leaves":       127,
    "min_data_in_leaf": 80,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "lambda_l1":        0.1,
    "lambda_l2":        0.1,
    "verbose":          -1,
    "n_jobs":           -1,
    "seed":             seed,
}
params_clf = {
    "objective":        "binary",
    "metric":           "binary_logloss",
    "learning_rate":    0.03,
    "num_leaves":       127,
    "min_data_in_leaf": 80,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "lambda_l1":        0.1,
    "lambda_l2":        0.1,
    "verbose":          -1,
    "n_jobs":           -1,
    "seed":             seed,
}

oof_direct  = np.zeros(len(y))
oof_pct     = np.zeros(len(y))
oof_isint   = np.zeros(len(y))
preds_direct = np.zeros(len(X_test))
preds_pct    = np.zeros(len(X_test))
preds_isint  = np.zeros(len(X_test))

kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

for fold, (tr_idx, val_idx) in enumerate(kf.split(X), 1):
    # --- A) direct ---
    ds_tr  = lgb.Dataset(X[tr_idx],  label=y[tr_idx],  weight=weights[tr_idx])
    ds_val = lgb.Dataset(X[val_idx], label=y[val_idx], weight=weights[val_idx], reference=ds_tr)
    m_direct = lgb.train(params_reg, ds_tr, num_boost_round=8000,
                         valid_sets=[ds_val], valid_names=["val"],
                         callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)])
    oof_direct[val_idx] = m_direct.predict(X[val_idx], num_iteration=m_direct.best_iteration)
    preds_direct       += m_direct.predict(X_test,    num_iteration=m_direct.best_iteration) / n_splits

    # --- B) tip-pct ---
    ds_tr  = lgb.Dataset(X[tr_idx],  label=y_pct[tr_idx],  weight=weights[tr_idx])
    ds_val = lgb.Dataset(X[val_idx], label=y_pct[val_idx], weight=weights[val_idx], reference=ds_tr)
    m_pct = lgb.train(params_reg, ds_tr, num_boost_round=8000,
                      valid_sets=[ds_val], valid_names=["val"],
                      callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)])
    oof_pct[val_idx] = m_pct.predict(X[val_idx], num_iteration=m_pct.best_iteration) * fare_train[val_idx]
    preds_pct       += (m_pct.predict(X_test,   num_iteration=m_pct.best_iteration) * fare_test) / n_splits

    # --- C) integer classifier ---
    ds_tr  = lgb.Dataset(X[tr_idx],  label=y_isint[tr_idx],  weight=weights[tr_idx])
    ds_val = lgb.Dataset(X[val_idx], label=y_isint[val_idx], weight=weights[val_idx], reference=ds_tr)
    m_clf = lgb.train(params_clf, ds_tr, num_boost_round=4000,
                      valid_sets=[ds_val], valid_names=["val"],
                      callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)])
    oof_isint[val_idx] = m_clf.predict(X[val_idx], num_iteration=m_clf.best_iteration)
    preds_isint       += m_clf.predict(X_test,    num_iteration=m_clf.best_iteration) / n_splits

    mae_d = mean_absolute_error(y[val_idx], oof_direct[val_idx], sample_weight=weights[val_idx])
    mae_p = mean_absolute_error(y[val_idx], oof_pct[val_idx],    sample_weight=weights[val_idx])
    print(f"  fold {fold}: direct MAE={mae_d:.5f}  pct MAE={mae_p:.5f}")


#####  Blend & integer snap  ############################################################

def evaluate(preds, y, w):
    return mean_absolute_error(y, preds, sample_weight=w)

oof_direct_clip = np.clip(oof_direct, 0, None)
oof_pct_clip    = np.clip(oof_pct,    0, None)

print("\n-- OOF MAE breakdown --")
print(f"  direct       : {evaluate(oof_direct_clip, y, weights):.5f}")
print(f"  pct (x fare) : {evaluate(oof_pct_clip,    y, weights):.5f}")

# Median-blend the two regressors (MAE-robust)
oof_blend = (oof_direct_clip + oof_pct_clip) / 2  # for two estimators, mean = median
print(f"  mean blend   : {evaluate(oof_blend, y, weights):.5f}")

# Search for best linear blend weight on OOF
best_w, best_mae = 0.5, evaluate(oof_blend, y, weights)
for w_d in np.linspace(0, 1, 21):
    cand = w_d * oof_direct_clip + (1 - w_d) * oof_pct_clip
    m = evaluate(cand, y, weights)
    if m < best_mae:
        best_mae, best_w = m, w_d
print(f"  best blend   : w_direct={best_w:.2f}  MAE={best_mae:.5f}")

oof_final = best_w * oof_direct_clip + (1 - best_w) * oof_pct_clip

# Integer snap: search best confidence threshold on OOF
print("\n-- Integer-snap threshold search --")
best_thr, best_thr_mae = 1.01, best_mae   # 1.01 = no snap
for thr in np.linspace(0.40, 0.95, 12):
    snapped = oof_final.copy()
    mask = oof_isint >= thr
    snapped[mask] = np.round(snapped[mask])
    m = evaluate(np.clip(snapped, 0, None), y, weights)
    flag = "  <-- best" if m < best_thr_mae else ""
    print(f"  thr={thr:.2f}  snap_rate={mask.mean():.3f}  MAE={m:.5f}{flag}")
    if m < best_thr_mae:
        best_thr_mae, best_thr = m, thr

print(f"\nFinal OOF MAE: {best_thr_mae:.5f} "
      f"(blend w_direct={best_w:.2f}, snap_thr={best_thr:.2f})")


#####  Run on test predictions  #########################################################

preds_direct = np.clip(preds_direct, 0, None)
preds_pct    = np.clip(preds_pct,    0, None)
preds_blend  = best_w * preds_direct + (1 - best_w) * preds_pct

snap_mask = preds_isint >= best_thr
preds_final = preds_blend.copy()
preds_final[snap_mask] = np.round(preds_final[snap_mask])
preds_final = np.clip(preds_final, 0, None)
preds_final = np.round(preds_final, 2)            

print(f"\nTest snap rate: {snap_mask.mean():.3f}")

pd.DataFrame(preds_final).to_csv(output, index=False, header=False)
print(f"Saved {len(preds_final)} predictions to {output}")
