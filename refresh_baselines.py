"""从指定产品版本重新生成规则对照和数据集，仅更新输入数据时运行。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sheet-routing"))
from data import raw_records
from router import signature


def baseline(app, experiment, records):
    result = subprocess.check_output(
        ["node", ROOT / experiment / "rule-baseline.cjs", app],
        input=json.dumps(records, ensure_ascii=False).encode(),
    )
    return json.loads(result)


def columns(app):
    paths = json.loads((app / "apps/api/openapi.json").read_text())["paths"]
    definitions = paths["/api/v1/staff/imports/migration/template"]["get"]["x-import-sheets"]
    schema = {t["key"]: {**{c["header"]: c["field"] for c in t["columns"]},
                         "公寓编号": "apartmentCode"} for t in definitions}
    folder = ROOT / "import-columns"
    sources = json.loads((folder / "headers.json").read_text())
    tables = [
        {"source": s["id"], "name": t["name"], "target": t["target"], "headers": list(t["columns"])}
        for s in sources for t in s["tables"]
    ]
    snapshot = {}
    for table, rules in zip(tables, baseline(app, "import-columns", tables), strict=True):
        if len(table["headers"]) != len(rules):
            raise ValueError(table["name"])
        snapshot.setdefault(table["source"], {})[table["name"]] = {
            "headers": table["headers"], "target": table["target"], "rules": rules
        }
    (folder / "baseline.json").write_text(json.dumps({"schema": schema, "rules": snapshot}, ensure_ascii=False, indent=2) + "\n")


def sheets(app):
    folder = ROOT / "sheet-routing"
    raw = list(raw_records())
    predictions = baseline(app, "sheet-routing", raw)
    records = [{**{k: v for k, v in s.items() if k not in ("rows", "name")},
                "features": signature(s), "baseline": p} for s, p in zip(raw, predictions, strict=True)]
    records.extend(json.loads((folder / "workbook-holdout.json").read_text()))
    records.extend(json.loads(line) for line in (folder / "original-sheets.jsonl").read_text().splitlines())
    (folder / "sheets.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path, help="已构建 API 的 rental-hub 仓库")
    app = parser.parse_args().app.resolve()
    columns(app)
    sheets(app)
