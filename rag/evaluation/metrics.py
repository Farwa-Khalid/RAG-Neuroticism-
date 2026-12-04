"""
Scoring functions for the baseline evaluation. Pure Python: no model, no
API, no files. The runner (run_baseline.py) supplies the outputs to score.
"""

import statistics

from rag.retrieval.passage_filter import DESIGN_TEXT, is_design_text  # noqa: F401


# --------------------------------------------------------------- retrieval
def rank_of(relevant, ranked_ids):
    """1-based rank of the best relevant passage, or None."""

    ranks = [ranked_ids.index(i) + 1 for i in relevant if i in ranked_ids]

    return min(ranks) if ranks else None


def retrieval_row(case, variant, results):
    ranked = [r.get("passage_id") for r in results]
    scores = [r.get("score", 0.0) for r in results]

    return {
        "id": case["id"],
        "style": case["style"],
        "variant": variant,
        "relevant": case["relevant"],
        "top_ids": ranked[:5],
        "top_score": scores[0] if scores else None,
        "rank": rank_of(case["relevant"], ranked) if case["relevant"] else None,
        "design_text_in_top3": sum(is_design_text(i) for i in ranked[:3]),
    }


def summarize_retrieval(rows):
    """Metrics per variant and style. Rows without relevant ids are
    'no answer' queries and only feed the score comparison."""

    summary = {}

    for variant in sorted({r["variant"] for r in rows}):
        chosen = [r for r in rows if r["variant"] == variant]
        answerable = [r for r in chosen if r["relevant"]]
        no_answer = [r for r in chosen if not r["relevant"]]
        groups = {"all": answerable}

        for style in sorted({r["style"] for r in answerable}):
            groups[style] = [r for r in answerable if r["style"] == style]

        block = {}

        for name, group in groups.items():
            total = len(group)

            if not total:
                continue

            ranks = [r["rank"] for r in group]
            block[name] = {
                "n": total,
                "hit@1": sum(1 for k in ranks if k == 1) / total,
                "hit@3": sum(1 for k in ranks if k and k <= 3) / total,
                "hit@5": sum(1 for k in ranks if k and k <= 5) / total,
                "mrr": sum(1 / k for k in ranks if k) / total,
            }

        top = [r["top_score"] for r in answerable if r["top_score"] is not None]
        off = [r["top_score"] for r in no_answer if r["top_score"] is not None]

        block["design_text_share_of_top3"] = (
            sum(r["design_text_in_top3"] for r in chosen)
            / (3 * len(chosen)) if chosen else 0.0
        )
        block["scores"] = {
            "answerable_top1_min": min(top) if top else None,
            "answerable_top1_median": statistics.median(top) if top else None,
            "no_answer_top1_max": max(off) if off else None,
            "separable": bool(top and off and min(top) > max(off)),
        }
        summary[variant] = block

    return summary


# -------------------------------------------------------------- extraction
def _is_positive(value):
    return value not in (False, None)


def known_items(result):
    """{(construct, attribute): value} for confirmed, non-negated evidence."""

    return {
        (i["construct"], i["attribute"]): i.get("value")
        for i in result.get("evidence", [])
        if i.get("evidence_state") == "known" and _is_positive(i.get("value"))
    }


def uncertain_pairs(result):
    return {
        (i["construct"], i["attribute"])
        for i in result.get("evidence", [])
        if i.get("evidence_state") == "uncertain"
    }


def _split(key):
    construct, attribute = key.split(".", 1)
    return construct, attribute


def _value_ok(item, value):
    if "value" in item:
        return value == item["value"]

    if "value_any" in item:
        return any(w in str(value).lower() for w in item["value_any"])

    return True


def score_extraction(case, result):
    """Score one reply against its draft label."""

    known = known_items(result)
    matched_keys = set()
    tp = fn = 0

    for item in case.get("expected", []):
        attributes = item["attribute"]
        attributes = [attributes] if isinstance(attributes, str) else attributes
        hit = None

        for attribute in attributes:
            key = (item["construct"], attribute)

            if key in known and _value_ok(item, known[key]):
                hit = key
                break

            # A mixed answer may honestly be stored as uncertain.
            if item.get("accept_uncertain") and key in uncertain_pairs(result):
                hit = key
                break

        if hit:
            tp += 1
            matched_keys.add(hit)
        else:
            fn += 1

    allowed = {_split(k) for k in case.get("allowed_extra", [])}
    strict_none = case.get("expect_no_evidence", False)
    anything_goes = case.get("allow_any", False)

    extras = []

    if not anything_goes:
        for key in known:
            if key in matched_keys or key in allowed:
                continue

            # Detection of a construct that something else supports is
            # not penalised, except where nothing should be found.
            if key[1] == "detected" and not strict_none:
                continue

            extras.append(f"{key[0]}.{key[1]}")

    violations = [
        k for k in case.get("must_not_be_known", [])
        if _split(k) in known
    ]
    flagged_uncertain = [
        k for k in case.get("expect_uncertain", [])
        if _split(k) in uncertain_pairs(result)
    ]

    valence = case.get("valence")
    valence_ok = None if valence is None else result.get("valence") == valence

    passed = not fn and not extras and not violations

    return {
        "id": case["id"],
        "category": case["category"],
        "tp": tp,
        "fn": fn,
        "fp": len(extras),
        "extras": extras,
        "violations": violations,
        "flagged_uncertain": flagged_uncertain,
        "expected_uncertain": case.get("expect_uncertain", []),
        "valence_expected": valence,
        "valence_got": result.get("valence"),
        "valence_ok": valence_ok,
        "status": result.get("status"),
        "passed": passed,
        "no_evidence_case": strict_none,
        "debatable": case.get("debatable", False),
    }


def _ratio(a, b):
    return a / b if b else None


def summarize_extraction(rows):
    def block(group):
        tp = sum(r["tp"] for r in group)
        fn = sum(r["fn"] for r in group)
        fp = sum(r["fp"] for r in group)
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision and recall else None
        )
        valence = [r for r in group if r["valence_ok"] is not None]

        return {
            "n": len(group),
            "pass_rate": _ratio(sum(r["passed"] for r in group), len(group)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "valence_accuracy": _ratio(
                sum(r["valence_ok"] for r in valence), len(valence)
            ),
        }

    ok = [r for r in rows if r["status"] in {"ok", "no_evidence"}]
    none_cases = [r for r in ok if r["no_evidence_case"]]
    uncertain = [r for r in ok if r["expected_uncertain"]]

    return {
        "overall": block(ok),
        "by_category": {
            c: block([r for r in ok if r["category"] == c])
            for c in sorted({r["category"] for r in ok})
        },
        "service_failures": len(rows) - len(ok),
        "false_positive_rate_on_no_evidence_cases": _ratio(
            sum(1 for r in none_cases if r["fp"]), len(none_cases)
        ),
        "must_not_be_known_violations": sum(len(r["violations"]) for r in ok),
        "uncertain_flagged_as_uncertain": _ratio(
            sum(1 for r in uncertain
                if len(r["flagged_uncertain"]) == len(r["expected_uncertain"])),
            len(uncertain),
        ),
    }
