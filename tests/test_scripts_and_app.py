"""End-to-end tests for train.py, predict.py and the Streamlit dashboard."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import predict
import train
from src import config

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Dashboard Overview", "Dataset Explorer", "Cluster Analysis",
         "Customer Segments", "Customer Prediction"]


def test_train_script(tmp_path, capsys):
    assert train.main(["--models-dir", str(tmp_path)]) == 0
    for name in ["kmeans_model.joblib", "scaler.joblib", "model_metadata.joblib",
                 "clustered_customers.csv", "plots/elbow.png"]:
        assert (tmp_path / name).exists(), name
    assert "Final Silhouette Score" in capsys.readouterr().out


def test_train_script_bad_path(tmp_path, capsys):
    assert train.main(["--data", str(tmp_path / "missing.csv"), "--no-plots"]) == 1
    assert "Dataset not found" in capsys.readouterr().err


def test_predict_script(capsys):
    if not (config.MODEL_PATH.exists()):
        pytest.skip("Run train.py first")
    assert predict.main(["--age", "30", "--income", "60", "--spending", "50"]) == 0
    assert "Segment :" in capsys.readouterr().out
    assert predict.main(["--age", "200", "--income", "60", "--spending", "50"]) == 1


def _app():
    return AppTest.from_file(APP, default_timeout=120)


@pytest.mark.parametrize("page", PAGES)
def test_dashboard_pages_render(page):
    at = _app().run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value == page


def test_dashboard_prediction():
    at = _app().run()
    at.sidebar.radio[0].set_value("Customer Prediction").run()
    at.number_input[0].set_value(32)
    at.number_input[1].set_value(90.0)
    at.number_input[2].set_value(85)
    at.button[0].click().run()
    assert not at.exception
    assert any("Predicted segment" in m.value for m in at.markdown)


def test_dashboard_manual_k():
    at = _app().run()
    at.sidebar.selectbox[0].set_value("4").run()
    at.sidebar.radio[0].set_value("Cluster Analysis").run()
    assert not at.exception
    assert any("k = 4" in c.value for c in at.sidebar.caption)


def test_dashboard_upload_prompt():
    at = _app().run()
    at.sidebar.radio[1].set_value("Upload CSV").run()
    assert not at.exception
    assert at.title[0].value == "Upload your dataset"
