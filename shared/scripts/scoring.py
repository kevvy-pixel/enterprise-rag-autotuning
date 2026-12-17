import argparse
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_QUALITY_FLAGS = {}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def text(value):
    return unicodedata.normalize("NFKC", str(value)).replace("–", "-").replace("—", "-")


def norm(value):
    return re.sub(r"\s+", " ", text(value).casefold()).strip()


def has(text_value, pattern, flags=re.I):
    return re.search(pattern, text(text_value), flags) is not None


def percentage(value, number):
    return has(value, rf"(?<![\d.]){re.escape(str(number))}(?:\.0+)?\s*%")


def minutes(value, number):
    return has(value, rf"(?<![\d.]){number}\s*(?:minutes?|mins?|m(?![a-z]))")


def greater_than(value, number, unit_pattern):
    return has(value, rf"(?:>|>=|≥|above|over|exceed\w*|more than|greater than|strictly above)\s*(?:of\s*)?(?<![\d.]){number}\s*(?:{unit_pattern})") or has(
        value, rf"(?<![\d.]){number}\s*(?:{unit_pattern})\s*(?:or more|or greater|and above|and over|\+)"
    )


def less_than(value, number, unit_pattern):
    return has(value, rf"(?:<|<=|≤|under|below|less than|fewer than|smaller than)\s*(?:of\s*)?(?<![\d.]){number}\s*(?:{unit_pattern})") or has(
        value, rf"(?<![\d.]){number}\s*(?:{unit_pattern})\s*(?:or less|or fewer|and below|and under)"
    )


def field_latency_and_throughput(value):
    return "latency" in norm(value) and "throughput" in norm(value)


def days_pattern(number):
    return rf"(?<![\d.]){number}(?:\s*(?:business|working)?\s*days?|\s+(?:and|or)\s+\d+\s*(?:business|working)?\s*days?)"


def check_region_days(value, region):
    raw = text(value)
    region_pattern = r"(?:\bUS\b|\bU\.S\.|\bUnited States\b)" if region == "us" else r"(?:EMEA|APAC|other covered regions)"
    days = days_pattern(7 if region == "us" else 14)
    any_region = r"US|U\.S\.|United States|EMEA|APAC|other covered regions"
    between = rf"(?:(?!{any_region})[^,;.!?]){{0,60}}"
    direct = has(raw, rf"{region_pattern}{between}{days}") or has(raw, rf"{days}{between}{region_pattern}")
    if direct:
        return True
    us = re.search(r"\bUS\b|\bU\.S\.|\bUnited States\b", raw, re.I)
    emea = re.search(r"EMEA|APAC|other covered regions", raw, re.I)
    seven = re.search(days_pattern(7), raw, re.I)
    fourteen = re.search(days_pattern(14), raw, re.I)
    if not all((us, emea, seven, fourteen)):
        return False
    us_first = us.start() < emea.start()
    return seven.start() < fourteen.start() if us_first else fourteen.start() < seven.start()


def check_fact(fact_id, value):
    raw = text(value)
    lower = norm(value)
    if fact_id == "F001":
        return "eng sre" in lower
    if fact_id == "F002":
        return greater_than(raw, "200", "ms|milliseconds?") and (
            has(raw, r"(?:15\s*\+|at least\s*15|minimum(?:\s+of)?\s*15|>=\s*15|≥\s*15|15\s*(?:minutes?|mins?)\s*(?:or more|or longer))")
        )
    if fact_id == "F003":
        return has(raw, r"(?:3\s*(?:x|×)|three times|3 times)") and "normal" in lower and minutes(raw, 90)
    if fact_id == "F004":
        return field_latency_and_throughput(raw)
    if fact_id == "F005":
        return has(raw, r"(?:one|1)\s+(?:software\s+)?release(?:\s+cycle)?") or "one release cycle" in lower
    if fact_id == "F006":
        return all(has(raw, pattern) for pattern in (r"python.{0,40}0\.42\.0", r"typescript.{0,40}1\.12\.0", r"\bgo\b.{0,40}1\.7\.3"))
    if fact_id == "F007":
        return percentage(raw, 1) or has(raw, r"(?<![\d.])0\.01(?![\d.])")
    if fact_id == "F008":
        return "rw-tele-lattice" in raw
    if fact_id == "F009":
        ten = re.search(r"(?<![\d.])10\s*%", raw)
        fifty = re.search(r"(?<![\d.])50\s*%", raw[ten.end():], re.I) if ten else None
        fifty_end = ten.end() + fifty.end() if ten and fifty else -1
        all_match = re.search(r"(?:all(?:\s+traffic)?|everyone|100\s*%|full(?:\s+rollout)?)", raw[fifty_end:] if fifty_end >= 0 else "", re.I)
        return bool(ten and fifty and all_match)
    if fact_id == "F010":
        return has(raw, r"\b(?:US|U\.S\.|United States)\b") and "emea" in lower and "apac" in lower
    if fact_id == "F011":
        return "greenhouse" in lower
    if fact_id == "F012":
        return check_region_days(raw, "us") and check_region_days(raw, "emea_apac")
    if fact_id == "F013":
        return "2026-02-12" in raw or has(raw, r"(?:February|Feb)\w*\s+12(?:th)?,?\s+2026")
    if fact_id == "F014":
        return has(raw, r"(?<![\d.])19\s*(?:paging|page|paging alerts?|alerts?)") and minutes(raw, 38)
    if fact_id == "F015":
        return any(phrase in lower for phrase in ("none confirmed", "no confirmed", "no verified", "no customer impact", "no sustained customer", "no correlated sustained", "did not show correlated")) or has(raw, r"\bno\b.{0,50}(?:slowdown|impact|latency increase)")
    if fact_id == "F016":
        return percentage(raw, 30)
    if fact_id == "F017":
        return percentage(raw, 60)
    if fact_id == "F018":
        return has(raw, r"\brevert\w*\s+(?:of\s+)?(?:the\s+)?(?:offending\s+)?pr\b") and "docs-canary-rollback" in raw
    if fact_id == "F019":
        amount = has(raw, r"(?<![\d.])(?:1,000|1000|1\s*k)(?![\d.])")
        return amount and "token" in lower and ("output" in lower or "generated" in lower or "generation" in lower)
    if fact_id == "F020":
        return has(raw, r"\b(?:one|1)\b") and "embedding" in lower and any(word in lower for word in ("invocation", "vector", "request", "call"))
    if fact_id == "F021":
        return has(raw, r"(?:\$\s*(?:12,500|12500)(?!\d|\.\d)|(?:12,500|12500)\s*(?:usd|dollars)|\$\s*12\.5\s*k\b)")
    if fact_id == "F022":
        return percentage(raw, "99.95") and ("month" in lower or "monthly" in lower)
    if fact_id == "F023":
        return less_than(raw, "250", "ms|milliseconds?")
    if fact_id == "F024":
        return has(raw, r"(?<![\d.])365\s*days?")
    if fact_id == "F025":
        return greater_than(raw, "20", "minutes?|mins?|m(?![a-z])") and minutes(raw, 15)
    if fact_id == "F026":
        threshold = greater_than(raw, "5,?000", "ms|milliseconds?") or greater_than(raw, "5", "s(?:econds?)?(?![a-z])")
        return threshold and minutes(raw, 10)
    if fact_id == "F027":
        return less_than(raw, "50", r"(?:usd|dollars)?\s*(?:/|per)\s*(?:day|d)") or has(raw, r"(?:<|under|below|less than)\s*\$\s*50(?:\s*(?:/|per)\s*(?:day|d)|\s*daily)?")
    if fact_id == "F028":
        return "hourly" in lower or has(raw, r"(?:every|once per|each)\s+hour")
    if fact_id == "F029":
        return has(raw, r"(?:hour|hourly).{0,30}partition|partition.{0,30}(?:hour|hourly)|per\s+hour")
    if fact_id == "F030":
        return "dimension guardrails" in lower
    if fact_id == "F031":
        cleaned = re.sub(r"\bnot\s+false\b", "", raw, flags=re.I)
        if any(phrase in norm(cleaned) for phrase in ("no explicit mention", "depends on", "may need", "unclear", "cannot determine")) and not has(cleaned, r"\bfalse\b"):
            return False
        if has(cleaned, r"\btrue\b") and not has(cleaned, r"\bfalse\b"):
            return False
        return has(cleaned, r"\bfalse\b|not allowed|cannot|can't|may not|disabled") or has(cleaned, r"^\s*no(?:[,.!]|\s|$)")
    if fact_id == "F032":
        return "go:1.20" in raw
    if fact_id == "F033":
        return has(raw, r"(?:two|2)[-\s]+weeks?") or has(raw, r"(?<![\d.])14\s+days?")
    if fact_id == "F034":
        return "first_wins" in raw
    if fact_id == "F035":
        priority = re.search(r"priority", raw, re.I)
        timestamp = re.search(r"(?:monotonic\s+)?timestamp", raw[priority.end():], re.I) if priority else None
        return bool(priority and timestamp)
    if fact_id == "F036":
        return percentage(raw, 10)
    if fact_id == "F037":
        return less_than(raw, "4", "kb|kilobytes?")
    if fact_id == "F038":
        return percentage(raw, 18)
    if fact_id == "F039":
        return percentage(raw, 24) and any(word in lower for word in ("reduc", "decreas", "improv", "lower", "drop"))
    if fact_id == "F040":
        return "dequant" in lower and "copy" in lower and ("path" in lower or "fallback" in lower)
    if fact_id == "F041":
        return percentage(raw, 12)
    if fact_id == "F042":
        return "runtime.quant.packed_weight_fallback_count" in raw
    if fact_id == "F043":
        return "exponential moving average" in lower or has(raw, r"\bEMA\b", re.I)
    if fact_id == "F044":
        return "grace_tokens" in raw
    if fact_id == "F045":
        return "X-Redwood-Backpressure" in raw
    raise ValueError(f"No answer grader for {fact_id}")


def grade_required_fields(question, answer):
    fields = question["required_answer_fields"]
    fact_id = question["fact_id"]
    results = {}
    if "answer" in fields:
        results["answer"] = check_fact(fact_id, answer)
    for key in ("python", "typescript", "go"):
        if key in fields:
            expected = re.escape(str(fields[key]))
            pattern = rf"{key}.{{0,40}}{expected}" if key != "go" else rf"\bgo\b.{{0,40}}{expected}"
            results[key] = has(answer, pattern)
    if "p95_increase" in fields:
        results["p95_increase"] = greater_than(answer, "200", "ms|milliseconds?")
    if "sampling_volume" in fields:
        results["sampling_volume"] = has(answer, r"(?:3\s*(?:x|×)|three times|3 times)") and "normal" in norm(answer)
    if "pages" in fields:
        results["pages"] = has(answer, rf"(?<![\d.]){fields['pages']}\s*(?:paging|page|alerts?)")
    if "threshold" in fields or "duration" in fields:
        if fact_id == "F002":
            if "duration" in fields:
                results["duration"] = has(answer, r"(?:15\s*\+|at least\s*15|minimum(?:\s+of)?\s*15|>=\s*15|≥\s*15|15\s*(?:minutes?|mins?)\s*(?:or more|or longer))")
        elif fact_id in {"F025", "F026", "F027"}:
            if "threshold" in fields:
                if fact_id == "F025":
                    results["threshold"] = greater_than(answer, "20", "minutes?|mins?|m(?![a-z])")
                else:
                    results["threshold"] = greater_than(answer, "5,?000", "ms|milliseconds?") or greater_than(answer, "5", "s(?:econds?)?(?![a-z])")
            if "duration" in fields:
                results["duration"] = minutes(answer, 15 if fact_id == "F025" else 10)
    if "duration" in fields and "duration" not in results:
        duration_number = {"F003": 90, "F014": 38}.get(fact_id)
        if duration_number is not None:
            results["duration"] = minutes(answer, duration_number)
    if "ordered_stages" in fields:
        results["ordered_stages"] = check_fact("F009", answer)
    if "acceptable_actions" in fields:
        results["acceptable_actions"] = check_fact("F018", answer)
    if "us" in fields:
        results["us"] = check_region_days(answer, "us")
    if "emea_apac" in fields:
        results["emea_apac"] = check_region_days(answer, "emea_apac")
    missing = set(fields) - {"required_count"} - set(results)
    if missing:
        raise ValueError(f"Ungraded required fields for {question['question_id']}: {sorted(missing)}")
    return results


def evidence_text(value):
    normalized = norm(value).replace("**", "").replace("`", "")
    return re.sub(r"^[-*+]\s+", "", normalized)


def score_record(record, question):
    segments = record.get("ordered_segments") or []
    returned_ids = [segment.get("document_id") for segment in segments]
    gold_ids = question["gold_document_ids"]
    first_rank = next((index + 1 for index, document_id in enumerate(returned_ids) if document_id in gold_ids), None)
    evidence_results = []
    for evidence in question["gold_evidence"]:
        quote = evidence_text(evidence["quote"])
        matches = [segment["position"] for segment in segments if quote in evidence_text(segment.get("content") or "")]
        evidence_results.append({
            "document_id": evidence["document_id"],
            "line": evidence["line"],
            "covered": bool(matches),
            "matched_segment_positions": matches,
        })
    field_results = grade_required_fields(question, record.get("answer") or "") if record.get("sent") else {}
    return {
        "request_id": record["request_id"],
        "config_id": record["config_id"],
        "phase": record["phase"],
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "split": question["split"],
        "fact_id": question["fact_id"],
        "parent_question_id": question.get("parent_question_id"),
        "request_success": record["success"],
        "failure_reason": record.get("failure_reason"),
        "returned_document_ids": returned_ids,
        "gold_document_ids": gold_ids,
        "document_recall": sum(document_id in returned_ids for document_id in gold_ids) / len(gold_ids),
        "document_hit": any(document_id in returned_ids for document_id in gold_ids),
        "first_gold_rank": first_rank,
        "mrr": 1 / first_rank if first_rank else 0,
        "evidence_results": evidence_results,
        "evidence_coverage": sum(row["covered"] for row in evidence_results) / len(evidence_results),
        "evidence_covered": all(row["covered"] for row in evidence_results),
        "required_field_results": field_results,
        "answer_fields_correct": bool(field_results) and all(field_results.values()),
        "reference_answer_correct": check_fact(question["fact_id"], record.get("answer") or "") if record.get("sent") else False,
        "data_quality_flag": DATA_QUALITY_FLAGS.get(question["question_id"]),
        "grader": "deterministic-required-fields-v3; NFKC normalization; exact identifiers; numeric/unit equivalents; Markdown-insensitive evidence containment; F012 region-day pairing; F031 negation review",
    }


def score_file(input_path, questions_path, output_path):
    questions = {row["question_id"]: row for row in load_jsonl(questions_path)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for record in load_jsonl(input_path):
            output.write(json.dumps(score_record(record, questions[record["question_id"]]), ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("requests", type=Path)
    parser.add_argument("--questions", type=Path, default=ROOT / "inputs" / "questions" / "questions-100.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.requests.with_name(args.requests.stem + "-scores.jsonl")
    score_file(args.requests, args.questions, output)
    print(output)


if __name__ == "__main__":
    main()
