from pathlib import Path
import yaml
from app.loader import load_models
from app.predict import two_stage_predict
from app.utils import build_application_from_dict

CONFIG_PATH = Path("config.yaml")
with CONFIG_PATH.open("r") as f:
    config = yaml.safe_load(f)

cls, reg = load_models(config)

def run_cli():
    dependents = int(input("Enter the number of dependents: "))
    data = {
        "no_of_dependents": dependents,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 1200000,
        "loan_amount": 3000000,
        "loan_term": 12,
        "cibil_score": 780,
        "residential_assets_value": 2000000,
        "commercial_assets_value": 2000000,
        "luxury_assets_value": 0,
        "bank_asset_value": 55000,
    }
    df = build_application_from_dict(data, list(cls.feature_names_in_))
    print(two_stage_predict(cls, reg, df))

if __name__ == "__main__":
    run_cli()
