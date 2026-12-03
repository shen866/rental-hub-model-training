"""Score frozen coordinate plans without loading models or calling services."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATEGORIES = ("rules", "small", "llm")
METRICS = ("field", "value", "header_coordinate", "value_coordinate", "both_coordinates")


def read(name):
    return json.loads((HERE / name).read_text())


def same_value(left, right):
    """Retain text/number distinction, including leading zeroes in identifiers."""
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    return type(left) is type(right) and left == right


def score(gold, plan, cells):
    target_ok = plan["status"] == "ok" and plan["target"] == gold["target"]
    records = plan["records"]
    expected = gold["records"]
    stats = Counter(sheets=1, count_exact=int(target_ok and len(records) == len(expected)),
                    produced=len(records), expected=len(expected), abstained=int(plan["status"] != "ok"),
                    gold_fields=sum(map(len, expected)), pred_fields=sum(map(len, records)))
    errors = []
    for i in range(max(len(records), len(expected))):
        wanted = expected[i] if i < len(expected) else {}
        found = records[i] if i < len(records) else {}
        for field in sorted(set(wanted) | set(found)):
            answer = wanted.get(field)
            pair = found.get(field)
            pos = pair[1] if pair else None
            if answer and (answer[0] not in cells or not same_value(cells[answer[1]], answer[2])):
                raise ValueError(f"Answer disagrees with sheet: {i} {field} {answer}")
            if pair and any(a not in cells for a in pair):
                raise ValueError(f"Invalid predicted coordinate: {pos}")
            matched = bool(target_ok and answer and pos)
            value_ok = matched and same_value(cells[pos], answer[2])
            label_ok = matched and pair[0] == answer[0]
            coord_ok = matched and pos == answer[1]
            for k, ok in zip(METRICS, (matched, value_ok, label_ok, coord_ok, label_ok and coord_ok), strict=True):
                stats[k] += int(ok)
            if not (label_ok and coord_ok and value_ok):
                errors.append({"record": i + 1, "field": field, "expected": answer,
                               "predicted": [*pair, cells[pos]] if pair else None})
    stats["sheet_exact"] = int(stats["count_exact"] and not errors)
    return stats, errors


def totals(stats):
    result = dict(stats)
    gold, pred = stats["gold_fields"], stats["pred_fields"]
    for key in METRICS:
        n = stats[key]
        result[key] = {"correct": n, "precision": round(n/pred, 4) if pred else None,
                       "recall": round(n/gold, 4) if gold else None,
                       "f1": round(2*n/(gold+pred), 4) if gold+pred else None}
    return result


def main(llm_name, report_name):
    inputs, gold = read("inputs.json"), read("gold.json")
    baseline, llm = read("baselines.json"), read(llm_name)
    if not inputs.keys() == gold.keys() == llm["samples"].keys() == baseline["samples"].keys():
        raise ValueError("Mismatched sheet IDs")
    scores, details = {}, {}
    for key, sheet in inputs.items():
        answer = gold[key]
        group = scores.setdefault(answer["target"], {k: Counter() for k in CATEGORIES})
        case = details[key] = {}
        for k in CATEGORIES:
            plan = llm["samples"][key]["result"] if k == "llm" else baseline["samples"][key][k]
            s, errors = score(answer, plan, sheet["cells"])
            group[k].update(s)
            case[k] = {"scores": totals(s), "errors": errors}
    report = {"sha256": {f: hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                         for f in ("inputs.json","gold.json","baselines.json",llm_name)},
              "by_type": {target: {k: totals(s) for k, s in group.items()}
                          for target, group in scores.items()}, "sheets": details}
    (HERE / report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", action="store_true")
    if parser.parse_args().grid:
        main("grid-results.json", "grid-evaluation.json")
    else:
        main("llm-results.json", "evaluation.json")
