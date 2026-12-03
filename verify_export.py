"""逐样本核对 Node 使用端与 Python 训练端。参数指向待验收的 predict.cjs。"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import joblib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sheet-routing"))
from data import raw_records
from router import predict, signature


def check(consumer):
    spec = importlib.util.spec_from_file_location("columns", ROOT / "import-columns/train.py")
    columns = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(columns)
    field_model = joblib.load(columns.MODEL)
    tables = columns.load_tables(columns.contract_fields())
    columns.score_tables(tables, field_model["models"])
    sheets = list(raw_records())
    model = joblib.load(ROOT / "sheet-routing/sheet-router.joblib")
    expected = predict(model, [signature(s) for s in sheets])
    script = """
      const {predictSheet, predictFields} = require(process.argv[1]);
      const {sheets, tables} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
      console.log(JSON.stringify({
        sheets: sheets.map(s => predictSheet(s.name, s.rows)),
        tables: tables.map(t => predictFields(t.target, t.headers, t.rules))
      }));
    """
    payload = {"sheets": sheets, "tables": tables}
    actual = json.loads(subprocess.check_output(["node", "-e", script, str(consumer.resolve())],
                        input=json.dumps(payload).encode()))
    if actual["sheets"] != expected:
        raise ValueError("工作表预测不一致")
    count = 0
    for table, results in zip(tables, actual["tables"], strict=True):
        selected = columns.predict(table, field_model["threshold"])
        for (field, score), chosen, result in zip(table["top"], selected, results, strict=True):
            if (field or None) != result["model"] or (chosen or None) != result["suggested"] or abs(score - result["score"]) > 1e-12:
                raise ValueError((table["name"], result["header"]))
            count += 1
    print(f"两端预测一致：{len(sheets)} 张工作表、{count} 个字段。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("consumer", type=Path)
    check(parser.parse_args().consumer)
