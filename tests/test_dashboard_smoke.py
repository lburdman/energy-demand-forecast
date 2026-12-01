from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_renders_headless_without_exceptions():
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()

    assert not app.exception
    assert "Energy Demand Forecast" in app.title[0].value
    assert any("Model Performance" in h.value for h in app.header)
