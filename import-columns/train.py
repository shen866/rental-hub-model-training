"""训练已选目标工作表内的列分类器，保留规则预测，使用验证集选择补充建议的阈值。"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
UNKNOWN = ""
MODEL = HERE / "field-model.joblib"


def normalize(header):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", header)).lower()


def contract_fields():
    return json.loads((HERE / "baseline.json").read_text())["schema"]


def reviewed_field(review, fields):
    """条件映射和无对应字段都应拒绝直映。资料不足的列保留上下文，不参与监督。"""
    decision = review["decision"]
    if decision == "direct" and review.get("field") in fields:
        return review["field"]
    if "field" not in review:
        if decision in {"unmapped", "conditional"}:
            return UNKNOWN
        if decision == "insufficient":
            return None
    raise ValueError(f"无效的人工标注: {review['id']}")


def load_tables(schema):
    """同一来源只能属于一个分区，标注必须引用现行契约允许的目标字段。"""
    sources = json.loads((HERE / "headers.json").read_text())
    tables = []
    groups = set()
    for source in sources:
        if source["id"] in groups or source["split"] not in {
            "train",
            "validation",
            "test",
        }:
            raise ValueError(source["id"])
        groups.add(source["id"])
        for table in source["tables"]:
            target = table["target"]
            gold = [
                reviewed_field(review, schema[target].values())
                for review in table["columns"].values()
            ]
            tables.append(
                dict(
                    source=source["id"],
                    split=source["split"],
                    name=table["name"],
                    target=target,
                    headers=list(table["columns"]),
                    gold=gold,
                )
            )
    return tables


def fit(schema, train):
    """每个目标表训练一个模型。只使用训练来源和预先存在的目标字段名。"""
    models = {}
    for target, canonical in schema.items():
        pairs = {(normalize(h), f) for h, f in canonical.items()}
        for table in train:
            if table["target"] == target:
                pairs.update(
                    (normalize(h), f)
                    for h, f in zip(table["headers"], table["gold"], strict=True)
                    if f is not None
                )
        headers, labels = zip(*sorted(pairs))
        pipeline = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False),
            LogisticRegression(
                C=10, class_weight="balanced", solver="lbfgs", max_iter=1000
            ),
        )
        models[target] = pipeline.fit(headers, labels)
    return models


def score_tables(tables, models):
    """基线来自后端实际预览逻辑，逐表保留模型最可能的字段及其预测概率。"""
    snapshot = json.loads((HERE / "baseline.json").read_text())["rules"]
    for table in tables:
        entry = snapshot[table["source"]][table["name"]]
        if entry["headers"] != table["headers"] or entry["target"] != table["target"]:
            raise ValueError("字段或台账有变化，请刷新规则基线")
        rules = entry["rules"]
        model = models[table["target"]]
        probs = model.predict_proba([normalize(h) for h in table["headers"]])
        table["rules"] = rules
        table["top"] = [
            (str(model.classes_[row.argmax()]), float(row.max())) for row in probs
        ]


def predict(table, threshold):
    """保留规则已命中列；模型候选的分数、唯一性和与规则的冲突都在表内判断。"""
    rules = table["rules"]
    candidates = [
        f if p >= threshold and not rule else UNKNOWN
        for (f, p), rule in zip(table["top"], rules)
    ]
    counts = Counter(candidates)
    occupied = set(rules)
    return [
        rule or (f if counts[f] == 1 and f not in occupied else UNKNOWN)
        for rule, f in zip(rules, candidates)
    ]


def metrics(tables, method, threshold=None):
    """将正确字段、错误字段、拒识分开计数，分母为零的指标记作空值。"""
    predictions, expected = [], []
    for t in tables:
        if method == "rules":
            pred = t["rules"]
        elif method == "raw_model":
            pred = [f for f, _ in t["top"]]
        else:
            pred = predict(t, threshold)
        for prediction, gold in zip(pred, t["gold"], strict=True):
            if gold is not None:
                predictions.append(prediction)
                expected.append(gold)
    proposed = sum(bool(p) for p in predictions)
    relevant = sum(bool(g) for g in expected)
    correct = sum(bool(p) and p == g for p, g in zip(predictions, expected))
    wrong_unknown = sum(bool(p) and not g for p, g in zip(predictions, expected))
    return dict(
        columns=len(expected),
        relevant=relevant,
        proposed=proposed,
        correct=correct,
        wrong=proposed - correct,
        unknown_proposed=wrong_unknown,
        precision=correct / proposed if proposed else None,
        recall=correct / relevant if relevant else None,
        coverage=proposed / len(expected) if expected else None,
    )


def choose_threshold(validation):
    """验证精确率至少 90% 且不低于规则，再最大化正确建议数。并列取更严格的阈值。"""
    minimum = max(0.90, metrics(validation, "rules")["precision"] or 0)
    best = (0, 1.01)
    for i in range(1, 21):
        threshold = i / 20
        result = metrics(validation, "combined", threshold)
        if (result["precision"] or 0) >= minimum:
            best = max(best, (result["correct"], threshold))
    return best[1]


def train():
    """先拟合再校准，冻结模型后才读取留出组的预测并导出逐列结果。"""
    schema = contract_fields()
    tables = load_tables(schema)
    parts = {
        s: [t for t in tables if t["split"] == s]
        for s in ("train", "validation", "test")
    }
    models = fit(schema, parts["train"])
    score_tables(parts["validation"], models)
    threshold = choose_threshold(parts["validation"])
    artifact = dict(
        models=models,
        threshold=threshold,
        sklearn=sklearn.__version__,
        corpus_sha256=hashlib.sha256((HERE / "headers.json").read_bytes()).hexdigest(),
    )
    joblib.dump(artifact, MODEL, compress=3)
    saved = joblib.load(MODEL)
    score_tables(parts["test"], saved["models"])
    report = dict(
        corpus_sha256=saved["corpus_sha256"],
        threshold=threshold,
        canonical_examples=sum(map(len, schema.values())),
        splits={
            s: dict(
                sources=sorted({t["source"] for t in ts}),
                tables=len(ts),
                columns=sum(len(t["headers"]) for t in ts),
                insufficient=sum(f is None for t in ts for f in t["gold"]),
                positive=sum(bool(f) for t in ts for f in t["gold"]),
            )
            for s, ts in parts.items()
        },
    )
    for split in ("validation", "test"):
        subset = parts[split]
        report[split] = {
            kind: metrics(subset, kind, threshold)
            for kind in ("rules", "raw_model", "combined")
        }
    report["test_by_source"] = {
        s: metrics(
            [t for t in parts["test"] if t["source"] == s], "combined", threshold
        )
        for s in report["splits"]["test"]["sources"]
    }
    report["test_predictions"] = [
        dict(
            source=t["source"],
            table=t["name"],
            target=t["target"],
            header=h,
            expected=g or None,
            scored=g is not None,
            rule=r or None,
            model=f or None,
            score=round(p, 5),
            suggested=chosen or None,
        )
        for t in parts["test"]
        for h, g, r, (f, p), chosen in zip(
            t["headers"], t["gold"], t["rules"], t["top"], predict(t, threshold)
        )
    ]
    (HERE / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "test_predictions"},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    train()
