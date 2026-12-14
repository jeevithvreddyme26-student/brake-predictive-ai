from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from features import CORE_FEATURE_COLS, TARGET_COLS, add_physics_features, prepare_splits
import pandas as pd


def evaluate_slice(y_true_df, y_pred_arr, mask, label: str):
    """Evaluate MAE, RMSE, and R2 on a subset of rows."""
    sub_true = y_true_df.loc[mask]
    sub_pred = np.clip(y_pred_arr[mask], 0.0, None)
    print(f"  [{label}] (n={len(sub_true)})")
    for idx, col in enumerate(TARGET_COLS):
        mae = mean_absolute_error(sub_true[col], sub_pred[:, idx])
        rmse = root_mean_squared_error(sub_true[col], sub_pred[:, idx])
        r2 = r2_score(sub_true[col], sub_pred[:, idx])
        print(f"    {col:20s} -> MAE: {mae:7.3f} | RMSE: {rmse:7.3f} | R2: {r2:.4f}")


def run_group_cv(df_feat: pd.DataFrame, feature_cols: list[str], n_splits: int = 5):
    """Run 5-fold GroupKFold cross-validation grouped by vehicle_id."""
    gkf = GroupKFold(n_splits=n_splits)
    X = df_feat[feature_cols]
    y = df_feat[TARGET_COLS]
    groups = df_feat["vehicle_id"]

    rf_maes_dist, rf_maes_wear = [], []
    xgb_maes_dist, xgb_maes_wear = [], []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

        rf = MultiOutputRegressor(
            RandomForestRegressor(n_estimators=200, max_depth=16, random_state=42, n_jobs=-1)
        )
        rf.fit(X_tr, y_tr)
        rf_pred = np.clip(rf.predict(X_va), 0.0, None)

        xgb_d = XGBRegressor(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
        )
        xgb_w = XGBRegressor(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
        )
        xgb_d.fit(X_tr, y_tr["stopping_distance_m"])
        xgb_w.fit(X_tr, y_tr["pad_wear_um"])
        xgb_pred = np.column_stack(
            [
                np.clip(xgb_d.predict(X_va), 0.0, None),
                np.clip(xgb_w.predict(X_va), 0.0, None),
            ]
        )

        rf_maes_dist.append(mean_absolute_error(y_va["stopping_distance_m"], rf_pred[:, 0]))
        rf_maes_wear.append(mean_absolute_error(y_va["pad_wear_um"], rf_pred[:, 1]))
        xgb_maes_dist.append(mean_absolute_error(y_va["stopping_distance_m"], xgb_pred[:, 0]))
        xgb_maes_wear.append(mean_absolute_error(y_va["pad_wear_um"], xgb_pred[:, 1]))
        print(
            f"  Fold {fold} | RF Dist MAE: {rf_maes_dist[-1]:.3f}m, Wear MAE: {rf_maes_wear[-1]:.4f}um | "
            f"XGB Dist MAE: {xgb_maes_dist[-1]:.3f}m, Wear MAE: {xgb_maes_wear[-1]:.4f}um"
        )

    print("\n=== 5-Fold GroupKFold Mean MAE (Without Ideal-Dist Shortcut) ===")
    print(f"  Random Forest -> Stopping Dist MAE: {np.mean(rf_maes_dist):.3f} m | Pad Wear MAE: {np.mean(rf_maes_wear):.4f} µm")
    print(f"  XGBoost       -> Stopping Dist MAE: {np.mean(xgb_maes_dist):.3f} m | Pad Wear MAE: {np.mean(xgb_maes_wear):.4f} µm")


def main():
    csv_path = "data/processed/braking_dataset.csv"
    df_feat = add_physics_features(pd.read_csv(csv_path))

    print("Running 5-fold GroupKFold cross-validation on core physics features...")
    run_group_cv(df_feat, CORE_FEATURE_COLS, n_splits=5)

    # Fit final models on holdout train split using CORE_FEATURE_COLS
    X_train, X_test, y_train, y_test, _, test_df, active_cols = prepare_splits(
        csv_path, use_ideal_dist=False
    )

    rf_model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=250, max_depth=16, random_state=42, n_jobs=-1)
    )
    rf_model.fit(X_train, y_train)
    rf_test_pred = rf_model.predict(X_test)

    xgb_dist = XGBRegressor(
        n_estimators=350,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
    )
    xgb_wear = XGBRegressor(
        n_estimators=350,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
    )
    xgb_dist.fit(X_train, y_train["stopping_distance_m"])
    xgb_wear.fit(X_train, y_train["pad_wear_um"])
    xgb_dist_q95 = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=0.95,
        n_estimators=350,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
    )
    xgb_dist_q95.fit(X_train, y_train["stopping_distance_m"])

    # Verify empirical coverage on holdout test set (target ~95%)
    q95_test_pred = np.clip(xgb_dist_q95.predict(X_test), 0.0, None)
    coverage = np.mean(y_test["stopping_distance_m"].to_numpy() <= q95_test_pred) * 100.0
    print(f"\n95th-Percentile Quantile Model Holdout Coverage: {coverage:.1f}%")
    xgb_test_pred = np.column_stack([xgb_dist.predict(X_test), xgb_wear.predict(X_test)])
    high_risk_mask = (test_df["initial_speed_kmh"] > 90.0) | (test_df["road_mu"] < 0.45)
    print("\n=== Holdout Test Evaluation: High-Risk Stops (Speed > 90 km/h OR road_mu < 0.45) ===")
    evaluate_slice(y_test, rf_test_pred, high_risk_mask.to_numpy(), "Random Forest High-Risk")
    evaluate_slice(y_test, xgb_test_pred, high_risk_mask.to_numpy(), "XGBoost High-Risk")

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, models_dir / "random_forest_dual.joblib")
    joblib.dump(xgb_dist, models_dir / "xgb_stopping_dist.joblib")
    joblib.dump(xgb_wear, models_dir / "xgb_pad_wear.joblib")
    joblib.dump(active_cols, models_dir / "feature_cols.joblib")
    joblib.dump(xgb_dist_q95, models_dir / "xgb_stopping_dist_q95.joblib")
    print(f"\nSaved updated models and feature list to {models_dir.resolve()}")


if __name__ == "__main__":
    main()