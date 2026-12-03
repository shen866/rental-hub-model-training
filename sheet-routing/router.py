"""Bounded, CPU-only sheet signatures. Snapshot text contains only the fixed vocabulary."""
import unicodedata
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
ENTITIES = ("apartments", "rooms", "leases", "openingBills")
LABELS = [f"{entity}.{layout}" for entity in ENTITIES for layout in ("detail", "list")]

# Public domain terms, not learnt from document values. Never persist names, addresses or amounts.
TERMS = """
公寓 项目 楼盘 物业 小区 楼宇 管理方 房东 业主 产权人 权属 地址 坐落 拿房 整租 总表 通用
单元 房间 房号 室号 门牌 楼层 楼栋 幢号 楼座 面积 平方 朝向 户型 房型 空置 房态 装修
合同 租客 租户 承租 租赁 租约 起租 退租 入住 到期 期限 押金 保证金 月租 租期 签约 交租
账单 账款 费用 账期 收款 付款 周期 已收 已付 应收 应付 金额 实收 欠款 核销 科目 款项
租金 日期 名称 编号 状态 手机 电话 租住 房源 资产 台账 登记 卡片 明细 汇总 清单 列表 详情
租賃 租約 租金總額 契約 戶型 面積 建物 所有者 間取り 賃貸 物件所在地
""".split()
# Preserve the v1 Node extractor's literal substring matching; case variants are
# vocabulary entries in the released artifact, not publisher or sheet identifiers.
for word in ("project", "development", "property", "building", "owner", "address",
             "portfolio", "unit", "room", "floor", "area", "bedroom", "inspection",
             "lease", "tenancy", "tenant", "landlord", "deposit", "agreement", "term",
             "rent", "due", "paid", "charge", "balance", "invoice", "receipt", "amount",
             "payment", "monthly", "ledger", "period", "date"):
    TERMS.extend((word, word.title(), word.upper()))



def terms(value):
    text = unicodedata.normalize("NFKC", value).strip()
    return [word for word in TERMS if word in text] if len(text) <= 48 else []


def signature(sheet):
    """Extract the same lexical and spatial evidence from original, reconstructed and synthetic sheets."""
    rows = [r[:48] for r in sheet["rows"][:48]]
    types, hits, words = [], [], set()
    for row in rows:
        types.append(tuple("e" if x is None or x == "" else "s" if isinstance(x, str) else "n" for x in row))
        matches = [terms(x) if isinstance(x, str) else [] for x in row]
        hits.append([i for i, labels in enumerate(matches) if labels])
        words.update(word for labels in matches for word in labels)
    active = [r for r in types if any(t != "e" for t in r)]
    height = max(len(active), 1)
    widths = [sum(t != "e" for t in r) for r in active]
    width = max(widths, default=0)
    dense = [r for r in hits if len(r) >= 2]
    shape = {
        "two_col": float(width == 2), "header_only": float(height == 1),
        "long": min(height / 12, 1), "wide": min(width / 10, 1),
        "singleton_fraction": widths.count(1) / height,
        "dense_label_fraction": len(dense) / height,
        "many_field_rows": float(len(dense) >= 2),
        "left_label_fraction": sum(0 in r for r in hits) / height,
        "pair_label_fraction": sum(r == [0] for r in hits) / height,
        "blank_fraction": (len(rows) - len(active)) / max(len(rows), 1),
        "repeated_shape_fraction": sum(a == b for a, b in zip(active, active[1:])) / height,
        "numeric_row_fraction": sum("n" in r for r in active) / height,
    }
    title = terms(sheet["name"])
    for word in ("详情", "卡片", "登记", "汇总", "清单", "列表", "台账"):
        shape["title_" + word] = float(word in title)
    return {"text": " ".join(title + title + sorted(words)) or "空", "shape": shape}


def fit(records, strength, workbook_weight=1):
    """Learn entity from lexical signals and layout from geometry, then combine the two predictions."""
    labels = [r["label"].split(".") for r in records]
    weights = [workbook_weight if r["kind"] == "workbook" else 1 for r in records]
    def head(features, vectorizer, targets):
        return make_pipeline(vectorizer, LogisticRegression(C=strength, class_weight="balanced", max_iter=1500)).fit(features, targets, logisticregression__sample_weight=weights)
    return {
        "entity": head([r["features"]["text"] for r in records], TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False), [s[0] for s in labels]),
        "layout": head([r["features"]["shape"] for r in records], DictVectorizer(), [s[1] for s in labels]),
    }


def predict(model, features):
    entity = model["entity"].predict([f["text"] for f in features])
    layout = model["layout"].predict([f["shape"] for f in features])
    return [f"{a}.{b}" for a, b in zip(entity, layout)]
