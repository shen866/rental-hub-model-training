"""Train on sources assigned to train, select C on validation, then evaluate frozen test cohorts."""
import hashlib
import json
from collections import Counter, defaultdict

import joblib
from sklearn.metrics import f1_score

from router import LABELS, ROOT, fit, predict


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def evaluate(records, predictions):
    """Count exact eight-way matches, entity/layout matches, and each incorrect assignment."""
    actual = [r["label"] for r in records]
    predicted = [p or "unassigned" for p in predictions]
    n = len(actual)
    collisions = Counter(zip(actual, predicted))
    support = Counter(actual)
    correct = sum(a == p for a, p in zip(actual, predicted))
    return {
        "sheets": n, "correct": correct, "accuracy": correct / n,
        "macro_f1_present_classes": f1_score(actual, predicted, labels=sorted(support), average="macro", zero_division=0),
        "entity_accuracy": sum(a.partition(".")[0] == p.partition(".")[0] for a, p in zip(actual, predicted)) / n,
        "layout_accuracy": sum(a.partition(".")[2] == p.partition(".")[2] for a, p in zip(actual, predicted)) / n,
        "unassigned": predicted.count("unassigned"),
        "per_class": {label: {"correct": collisions[label, label], "total": support[label]} for label in LABELS},
        "confusion": {label: dict(Counter(p for a, p in zip(actual, predicted) if a == label)) for label in sorted(support)},
        "errors": [{"id": r["id"], "expected": a, "predicted": p} for r, a, p in zip(records, actual, predicted) if a != p],
    }


def load_records(data_file):
    """Validate the frozen input before splitting by source."""
    records = [json.loads(line) for line in data_file.read_text().splitlines()]
    splits = defaultdict(set)
    seen = set()
    signature_splits = {}
    for r in records:
        splits[r["group"]].add(r["split"])
        if r["id"] in seen or r["label"] not in LABELS:
            raise ValueError(r["id"])
        seen.add(r["id"])
        key = json.dumps(r["features"], sort_keys=True)
        if signature_splits.setdefault(key, r["split"]) != r["split"]:
            raise ValueError("相同输入特征跨分区：" + r["id"])
    if any(len(v) != 1 for v in splits.values()):
        raise ValueError("同一来源跨分区")
    return records


def run():
    data_file = ROOT / "sheets.jsonl"
    records = load_records(data_file)
    parts = {k: [r for r in records if r["split"] == k] for k in ("train", "validation", "test")}
    for group in parts.values():
        if set(r["label"] for r in group) != set(LABELS):
            raise ValueError("分区缺少类别")
    validation = parts["validation"]
    scores, best_score, model, best_c = {}, -1, None, None
    for c in (0.3, 1., 3., 10.):
        candidate = fit(parts["train"], c)
        preds = predict(candidate, [r["features"] for r in validation])
        score = f1_score([r["label"] for r in validation], preds, labels=LABELS, average="macro")
        scores[str(c)] = score
        if score > best_score:
            best_score, model, best_c = score, candidate, c
    joblib.dump(model, ROOT / "sheet-router.joblib", compress=3)
    saved = joblib.load(ROOT / "sheet-router.joblib")
    report = {"dataset_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
              "counts": {k: dict(Counter(r["kind"] for r in v)) for k, v in parts.items()},
              "groups": {k: sorted({r["group"] for r in v}) for k, v in parts.items()},
              "validation_macro_f1_by_C": scores, "selected_C": best_c, "test": {}}
    for kind in ("synthetic", "source_schema", "workbook"):
        cohort = [r for r in parts["test"] if r["kind"] == kind]
        feats = [r["features"] for r in cohort]
        preds = predict(saved, feats)
        if preds != predict(model, feats):
            raise RuntimeError("保存后预测不一致")
        report["test"][kind] = {"model": evaluate(cohort, preds),
                                "product_rules": evaluate(cohort, [r["baseline"] for r in cohort])}
    report["test_all"] = evaluate(parts["test"], predict(saved, [r["features"] for r in parts["test"]]))
    write_json(ROOT / "evaluation.json", report)
    print(report["counts"], "C", best_c)
    for k, v in report["test"].items():
        print(k, {method: (m["correct"], m["sheets"]) for method, m in v.items()})


if __name__ == "__main__":
    run()
