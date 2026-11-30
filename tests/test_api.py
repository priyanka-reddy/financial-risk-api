import pytest
from fastapi.testclient import TestClient

from conftest import make_source_data
from main import create_app
from src.config import SOURCE_FILES, ProjectPaths
from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def source_frames():
    return make_source_data()


@pytest.fixture(scope="module")
def trained_paths(tmp_path_factory, source_frames):
    root = tmp_path_factory.mktemp("project")
    paths = ProjectPaths.from_root(data_dir=root / "data", output_dir=root / "outputs")
    paths.raw_data.mkdir(parents=True)
    for df, key in zip(source_frames, ("reports", "applications", "dependencies")):
        df.to_csv(paths.raw_data / SOURCE_FILES[key], index=False)
    run_pipeline(paths)
    return paths


@pytest.fixture(scope="module")
def client(trained_paths):
    return TestClient(create_app(trained_paths))


def report_payload(source_frames, report_id):
    """Request body for a report taken from the synthetic source data."""
    reports, _, deps = source_frames
    report = reports.set_index("Report_ID").loc[report_id]
    return {
        "report_id": report_id,
        "report_name": report["Report_Name"],
        "domain": report["Domain"],
        "frequency": report["Frequency"],
        "criticality": report["Criticality"],
        "sla_hours": float(report["SLA_Hours"]),
        "number_of_data_elements": int(report["Number_of_Data_Elements"]),
        "historical_fault_rate": float(report["Historical_Fault_Rate"]),
        "dependencies": [
            {
                "application_id": row.Application_ID,
                "dependency_type": row.Dependency_Type,
                "transformation_count": int(row.Transformation_Count),
                "reconciliation_checks": int(row.Reconciliation_Checks),
                "manual_touchpoints": int(row.Manual_Touchpoints),
            }
            for row in deps[deps["Report_ID"] == report_id].itertuples()
        ],
    }


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_health_reports_loaded_model(client, trained_paths):
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model"] in {"LogisticRegression", "RandomForest", "XGBoost"}


def test_valid_report(client, source_frames):
    response = client.post("/report", json=report_payload(source_frames, "R001"))
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fault_probability"] <= 1
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["report_name"] == "Report 1"


def test_posted_features_match_training_features(client, source_frames):
    """Rebuilding features from the request must give the same prediction as the stored training row."""
    for report_id in ["R000", "R007", "R042"]:
        posted = client.post("/report", json=report_payload(source_frames, report_id)).json()
        stored = client.get(f"/reports/{report_id}/risk").json()
        assert posted["fault_probability"] == pytest.approx(stored["fault_probability"], abs=1e-4)
        assert posted["risk_level"] == stored["risk_level"]


def test_optional_report_fields_accepted(client, source_frames):
    payload = report_payload(source_frames, "R001") | {"regulator": "RBI", "business_segment": "Retail Bank"}
    assert client.post("/report", json=payload).status_code == 200


def test_unknown_report_id_returns_404(client):
    assert client.get("/reports/R999/risk").status_code == 404


def test_unknown_application_returns_422(client, source_frames):
    payload = report_payload(source_frames, "R001")
    payload["dependencies"][0]["application_id"] = "A_DOES_NOT_EXIST"
    response = client.post("/report", json=payload)
    assert response.status_code == 422
    assert "A_DOES_NOT_EXIST" in response.json()["detail"]


@pytest.mark.parametrize("field, value", [
    ("frequency", "Hourly"),
    ("criticality", "Extreme"),
    ("historical_fault_rate", 1.5),
    ("sla_hours", 0),
    ("dependencies", []),
])
def test_invalid_report_fields_return_422(client, source_frames, field, value):
    payload = report_payload(source_frames, "R001") | {field: value}
    assert client.post("/report", json=payload).status_code == 422


def test_negative_dependency_count_returns_422(client, source_frames):
    payload = report_payload(source_frames, "R001")
    payload["dependencies"][0]["manual_touchpoints"] = -1
    assert client.post("/report", json=payload).status_code == 422


def test_missing_model_returns_503(tmp_path, source_frames):
    client = TestClient(create_app(ProjectPaths.from_root(root=tmp_path)))
    health = client.get("/health").json()
    assert health["status"] == "degraded" and health["model_loaded"] is False
    assert "run_pipeline.py" in health["detail"]
    assert client.post("/report", json=report_payload(source_frames, "R001")).status_code == 503
    assert client.get("/reports/R001/risk").status_code == 503
