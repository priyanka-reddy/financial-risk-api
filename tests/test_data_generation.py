import pandas as pd
import pytest

from src.config import SOURCE_FILES, ProjectPaths
from src.data_generation import REPORT_CATALOGUE, generate_source_data
from src.data_generation.reports import FREQ_SLA, generate_report_master
from src.feature_engineering import build_features
from src.pipeline import run_pipeline
from src.target_creation import create_fault_target


@pytest.fixture(scope="module")
def generated_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("generated") / "data" / "raw"
    generate_source_data(out)
    return out


@pytest.fixture(scope="module")
def generated(generated_dir):
    return tuple(pd.read_csv(generated_dir / SOURCE_FILES[k]) for k in ("reports", "applications", "dependencies"))


def test_catalogue_has_150_unique_reports():
    catalogue = pd.read_csv(REPORT_CATALOGUE)
    assert len(catalogue) == 150 and catalogue["Report_ID"].is_unique


def test_generated_shapes_and_ids(generated):
    reports, apps, deps = generated
    assert (len(reports), len(apps), len(deps)) == (150, 500, 1350)
    assert reports["Report_ID"].tolist() == pd.read_csv(REPORT_CATALOGUE)["Report_ID"].tolist()
    assert apps["Application_ID"].tolist() == [f"A{i:03d}" for i in range(1, 501)]
    assert deps["Dependency_ID"].tolist() == [f"D{i:04d}" for i in range(1, 1351)]


def test_generation_is_reproducible(generated_dir, tmp_path):
    generate_source_data(tmp_path)
    for filename in SOURCE_FILES.values():
        assert (tmp_path / filename).read_bytes() == (generated_dir / filename).read_bytes()


def test_report_values_follow_rules(generated):
    reports = generated[0]
    assert reports.apply(lambda r: FREQ_SLA[r.Frequency][0] <= r.SLA_Hours <= FREQ_SLA[r.Frequency][1], axis=1).all()
    assert reports["Historical_Fault_Rate"].between(0.005, 0.15).all()


def test_dependency_rules(generated):
    _, apps, deps = generated
    joined = deps.merge(apps, on="Application_ID")
    is_reporting = joined["Dependency_Type"] == "Reporting"
    assert (is_reporting == (joined["Application_Type"] == "Regulatory Reporting")).all()
    assert not deps.duplicated(["Report_ID", "Application_ID"]).any()
    per_report = deps.groupby("Report_ID").size()
    assert per_report.min() >= 3 and per_report.max() <= 18
    assert joined.groupby("Report_ID")["Application_Type"].apply(lambda s: (s == "Regulatory Reporting").any()).all()


def test_unknown_catalogue_domain_is_rejected():
    catalogue = pd.read_csv(REPORT_CATALOGUE).head(2).assign(Domain="Unknown Domain")
    with pytest.raises(ValueError, match="Unknown Domain"):
        generate_report_master(catalogue)


def test_generated_data_trains_end_to_end(generated, generated_dir, tmp_path):
    model_df = create_fault_target(build_features(*generated))
    assert not model_df["Fault_Probability"].isna().any()

    paths = ProjectPaths.from_root(data_dir=generated_dir.parent, output_dir=tmp_path / "outputs")
    result = run_pipeline(paths)
    assert result.selected_model in {"LogisticRegression", "RandomForest", "XGBoost"}
