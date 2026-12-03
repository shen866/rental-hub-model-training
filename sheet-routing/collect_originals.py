"""从已下载并按 SHA256 命名的 Excel 原件生成脱敏快照。原件及客户单元格值不入库。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from router import ROOT, LABELS, signature


def collect(cache, app):
    sources = json.loads((ROOT / "original-sources.json").read_text())
    result = []
    seen_files = set()
    groups = {}
    for book in sources:
        digest = book["sha256"]
        if digest in seen_files or groups.setdefault(book["group"], book["split"]) != book["split"]:
            raise ValueError(f"重复工作簿或同一发布来源跨分区：{book['id']}")
        seen_files.add(digest)
        file = cache / digest
        if hashlib.sha256(file.read_bytes()).hexdigest() != book["sha256"]:
            raise ValueError(f"文件摘要不符：{book['id']}")
        sheets = book["sheets"]
        selected = [s["name"] for s in sheets]
        rows = json.loads(subprocess.check_output(
            ["node", ROOT / "read-original.cjs", app, file, *selected]
        ))
        for label, sheet in zip(sheets, rows, strict=True):
            if sheet["name"] != label["name"] or label["label"] not in LABELS:
                raise ValueError(book["id"])
            result.append({
                "id": book["id"] + "/" + sheet["name"], "group": book["group"],
                "split": book["split"], "kind": "workbook", "label": label["label"],
                "source_kind": book["source_kind"], "book": book["id"],
                "features": signature(sheet), "baseline": sheet["baseline"],
            })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("app", type=Path)
    args = parser.parse_args()
    result = collect(args.cache, args.app)
    (ROOT / "original-sheets.jsonl").write_text("".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in result))
