"""导出仅含推理所需参数的 v1 JSON，Node 使用端无需 Python。"""
import argparse
import json
from pathlib import Path
import sys

import joblib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sheet-routing"))
from router import TERMS


def linear(pipeline):
    vectorizer, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    result = {
        "features": vectorizer.get_feature_names_out().tolist(),
        "classes": classifier.classes_.tolist(),
        "weights": classifier.coef_.tolist(),
        "bias": classifier.intercept_.tolist(),
    }
    if hasattr(vectorizer, "idf_"):
        result["idf"] = vectorizer.idf_.tolist()
    return result


def export(path):
    sheets = joblib.load(ROOT / "sheet-routing/sheet-router.joblib")
    fields = joblib.load(ROOT / "import-columns/field-model.joblib")
    bundle = {
        "version": 1, "terms": TERMS, "entity": linear(sheets["entity"]),
        "layout": linear(sheets["layout"]), "threshold": fields["threshold"],
        "fields": {k: linear(p) for k, p in fields["models"].items()},
    }
    path.write_text(json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
