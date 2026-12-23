import yaml


def test_render_enables_portfolio_mode():
    with open("render.yaml", encoding="utf-8") as f:
        env = yaml.safe_load(f)["services"][0]["envVars"]
    assert {"key": "PORTFOLIO_MODE", "value": "true"} in env
