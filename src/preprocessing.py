from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

TARGET = "Faulty_Report"
DROP_COLUMNS = ["Report_ID", "Report_Name", "Fault_Risk_Score", "Fault_Probability", TARGET]

def prepare_features(model_df, test_size=0.2, random_state=42):
    X = model_df.drop(columns=DROP_COLUMNS)
    y = model_df[TARGET]
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X, y, X_train, X_test, y_train, y_test, numeric_cols, categorical_cols


def build_preprocessors(numeric_cols, categorical_cols):
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    numeric_lr = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    numeric_tree = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    preprocessor_lr = ColumnTransformer([
        ("num", numeric_lr, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])
    preprocessor_tree = ColumnTransformer([
        ("num", numeric_tree, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])
    return preprocessor_lr, preprocessor_tree
