import pandas as pd


def get_feature_names(fitted_pipeline):
    """Output feature names of a fitted pipeline's preprocessor (one-hot columns expanded)."""
    return list(fitted_pipeline.named_steps["preprocessor"].get_feature_names_out())


def get_feature_importance(fitted_pipeline):
    """Feature importances of a tree-based pipeline, sorted descending (empty if unsupported)."""
    estimator = fitted_pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["Feature", "Importance"])
    return pd.DataFrame({
        "Feature": get_feature_names(fitted_pipeline),
        "Importance": estimator.feature_importances_,
    }).sort_values("Importance", ascending=False)


def save_shap_summary(fitted_pipeline, X_explain, output_path):
    """Save a SHAP summary plot for a tree-based pipeline."""
    import matplotlib.pyplot as plt
    import shap

    transformed = fitted_pipeline.named_steps["preprocessor"].transform(X_explain)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    explainer = shap.TreeExplainer(fitted_pipeline.named_steps["model"])
    values = explainer.shap_values(transformed)
    shap.summary_plot(values, transformed, feature_names=get_feature_names(fitted_pipeline), show=False)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
