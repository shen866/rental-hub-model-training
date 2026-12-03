"""Build labelled sheet samples; source family is the indivisible split unit."""
import hashlib
import json
import random

from router import ENTITIES, ROOT

NAMES = ("公寓", "房源", "租赁合同", "收款")


def grid(fields, layout, variant, rng):
    """Vary row count, column order and sheet geometry independently of business entity."""
    fields = rng.sample(fields, rng.randint(min(4, len(fields)), len(fields)))
    # Data cells deliberately contain no person identifiers or domain-specific text.
    def values(labels):
        return [rng.choice(["甲", "乙", 20, 101, "2024-01-12"]) for _ in labels]
    if layout == "list":
        count = [1, 4, 8, 0, 3, 6][variant % 6]
        prefix = [["导出记录"], []] if variant % 3 == 1 else []
        return prefix + [fields] + [values(fields) for _ in range(count)]
    style = variant % 4
    if style == 0:
        return [[f, *values([f])] for f in fields]
    if style == 1:
        return [fields, values(fields)]
    groups = [fields[i:i+2] for i in range(0, len(fields), 2)]
    rows = []
    for group in groups:
        if style == 2:
            rows.extend([["登记项目"], []])
        rows.extend([group, values(group)])
    return rows


def generate_family(family):
    """Materialize independent field families; all derivatives stay with the same source."""
    for idx, raw in enumerate(family["fields"]):
        for layout in ("detail", "list"):
            label = f"{ENTITIES[idx]}.{layout}"
            for v in range(12 if family["split"] == "train" else 6):
                rid = f"{family['id']}/{label}/{v}"
                rng = random.Random(int(hashlib.sha256(rid.encode()).hexdigest(), 16))
                # Both layouts use neutral or entity-only names too, including ambiguous one-row sheets.
                names = ["Sheet1", NAMES[idx] + ("登记卡片" if layout == "detail" else "清单"), "交接资料", NAMES[idx]]
                yield {"id": rid, "group": family["id"], "split": family["split"],
                       "kind": "synthetic", "label": label, "name": names[(v + idx + v // 4) % 4],
                       "rows": grid(raw.split(), layout, v, rng)}


def source_tables():
    """Reconstruct grids only for records with an unambiguous business entity in upstream sources."""
    choices = {
        "techfunway": {"房源导出": "rooms.list", "月度综合账单": "openingBills.list"},
        "openleaseops": {"合同导入模板": "leases.list", "房源经营清单": "rooms.list"},
        "lookhome": {"房间清单": "rooms.list", "合同清单": "leases.list", "账单清单": "openingBills.list",
                     "合同编辑表单": "leases.detail"},
    }
    for src in json.loads((ROOT.parent / "import-columns/headers.json").read_text()):
        for t in src["tables"]:
            label = choices.get(src["id"], {}).get(t["name"])
            if not label:
                continue
            fields = list(t["columns"])
            rows = [[f, "甲"] for f in fields] if label.endswith("detail") else [fields, ["甲"] * len(fields)]
            yield {"id": src["id"] + "/" + t["name"], "group": src["id"], "split": src["split"],
                   "kind": "source_schema", "name": "Sheet1", "label": label, "rows": rows,
                   "origin": src["url"] + t["location"]}


def raw_records():
    for family in json.loads((ROOT / "families.json").read_text()):
        yield from generate_family(family)
    yield from source_tables()
