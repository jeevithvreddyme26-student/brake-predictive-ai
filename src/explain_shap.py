from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap

from features import prepare_splits


def main():
    models_dir = Path("models")
    dist_model_path = models_dir / "xgb_stopping_dist.joblib"
    wear_model_path = models_dir / "xgb_pad_wear.joblib"
    feat_cols_path = models_dir / "feature_cols.joblib"

    if not (dist_model_path.exists() and wear_model_path.exists() and feat_cols_path.exists()):
        raise FileNotFoundError("Run src/train_models.py first so models and feature_cols.joblib exist.")

    feature_cols = joblib.load(feat_cols_path)
    _, X_test, _, _, _, _, _ = prepare_splits(
        "data/processed/braking_dataset.csv", use_ideal_dist=False
    )
    X_test = X_test[feature_cols]

    X_sample = X_test.sample(n=min(400, len(X_test)), random_state=42)

    xgb_dist = joblib.load(dist_model_path)
    xgb_wear = joblib.load(wear_model_path)

    explainer_dist = shap.TreeExplainer(xgb_dist)
    shap_values_dist = explainer_dist.shap_values(X_sample)

    mean_abs_shap = np.abs(shap_values_dist).mean(axis=0)
    ranked_idx = np.argsort(mean_abs_shap)[::-1]

    print("Top drivers of stopping_distance_m (mean |SHAP|, noisy core features):")
    for rank, idx in enumerate(ranked_idx[:6], start=1):
        print(f"  {rank}. {feature_cols[idx]:24s}: {mean_abs_shap[idx]:.4f} m")

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    shap.summary_plot(shap_values_dist, X_sample, plot_type="bar", show=False)
    plt.tight_layout()
    plot_path = out_dir / "shap_stopping_distance_bar.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nSaved updated SHAP chart to {plot_path}")

    explainer_wear = shap.TreeExplainer(xgb_wear)
    shap_values_wear = explainer_wear.shap_values(X_sample)
    wear_ranked = np.argsort(np.abs(shap_values_wear).mean(axis=0))[::-1]
    print("\nTop driver of pad_wear_um:", feature_cols[wear_ranked[0]])


if __name__ == "__main__":
    main()