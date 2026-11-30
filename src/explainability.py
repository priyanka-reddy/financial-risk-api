import numpy as np
import pandas as pd

def get_feature_names_from_column_transformer(column_transformer):
    output_features = []
    for name, transformer, cols in column_transformer.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "named_steps"):
            last_step = list(transformer.named_steps.values())[-1]
            if hasattr(last_step, "get_feature_names_out"):
                names = last_step.get_feature_names_out(cols)
            else:
                names = cols
        elif hasattr(transformer, "get_feature_names_out"):
            names = transformer.get_feature_names_out(cols)
        else:
            names = cols
        output_features.extend(names)
    return output_features


def get_feature_importance(fitted_pipeline):
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]
    feature_names = get_feature_names_from_column_transformer(preprocessor)
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["Feature", "Importance"])
    return pd.DataFrame({
        "Feature": feature_names,
        "Importance": estimator.feature_importances_
    }).sort_values("Importance", ascending=False)


def save_shap_summary(fitted_pipeline, X_background, X_explain, output_path):
    """Create a SHAP summary plot for tree-based estimators."""
    import matplotlib.pyplot as plt
    import shap
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]
    feature_names = get_feature_names_from_column_transformer(preprocessor)
    transformed = preprocessor.transform(X_explain)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(transformed)
    shap.summary_plot(values, transformed, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
