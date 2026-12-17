import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from stage3_run import APPS, app_python, dump
from stage3_summarize import rows


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/S0"


def utc(value):
    timestamp = datetime.fromisoformat(value)
    return timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp


def main():
    groups = {p.parent.parent.name: rows(p) for p in sorted((RAW / "formal").glob("*/full/requests.jsonl"))}
    assert len(groups) == 6 and sum(len(group) for group in groups.values()) == 600
    conversation_ids = sorted(r["conversation_id"] for group in groups.values() for r in group if r["success"])
    assert len(conversation_ids) == len(set(conversation_ids))
    request_start = datetime.now(timezone.utc)
    cloud = app_python(f"""
from datetime import datetime, timezone
import json
from sqlalchemy import select, text
from app import app
from extensions.ext_database import db
from models import Message, WorkflowRun
with app.app_context(), db.session() as session:
    db_now = session.scalar(text("SELECT clock_timestamp()"))
    data = session.execute(
        select(Message.conversation_id, Message.created_at.label("message_created_at"),
               WorkflowRun.id.label("workflow_run_id"), WorkflowRun.created_at.label("workflow_created_at"),
               WorkflowRun.finished_at.label("workflow_finished_at"), WorkflowRun.elapsed_time, WorkflowRun.status)
        .join(WorkflowRun, WorkflowRun.id == Message.workflow_run_id)
        .where(Message.app_id == {APPS["candidate"]!r}, Message.conversation_id.in_({conversation_ids!r}))
    ).mappings()
    now = datetime.now(timezone.utc)
    print(json.dumps(dict(api_container_now=now, database_now=db_now,
                          db_timezone=session.scalar(text("SHOW TIME ZONE")),
                          rows=[dict(r) for r in data]), default=str))
""")
    request_end = datetime.now(timezone.utc)
    values = json.loads(cloud.splitlines()[-1])
    clock_ok = all(request_start <= utc(values[name]) <= request_end for name in
                   ("api_container_now", "database_now"))
    matches = defaultdict(list)
    for row in values["rows"]:
        matches[row["conversation_id"]].append(row)
    records = {}
    for label, group in groups.items():
        output = []
        for row in group:
            if not row["success"]:
                continue
            candidates = matches.get(row["conversation_id"], [])
            if len(candidates) != 1:
                continue
            match = candidates[0]
            if match["status"] != "succeeded":
                continue
            server_created = utc(match["workflow_created_at"])
            request_to_server = (server_created - utc(row["started_at"])).total_seconds() * 1000
            send_offset_ms = 1000 * (row["dify_start_monotonic"] - row["start_monotonic"])
            left = request_to_server - send_offset_ms
            right = row["workflow_started_ms"] - request_to_server
            wall_minus_monotonic = (utc(row["ended_at"]) - utc(row["started_at"])).total_seconds() * 1000 - row["complete_ms"]
            output.append(match | {
                "request_id": row["request_id"], "question_id": row["question_id"],
                "dify_send_to_persisted_workflow_start_ms": left,
                "persisted_workflow_start_to_client_event_ms": right,
                "wall_minus_monotonic_ms": wall_minus_monotonic,
                "timing_plausible": clock_ok and abs(wall_minus_monotonic) <= 50 and left >= -5 and right >= -5,
            })
        records[label] = output
    dump(RAW / "evidence/server-workflow-join.json", {
        "clock_check_passed": clock_ok, "app_utc": values["api_container_now"], "db_utc": values["database_now"],
        "db_timezone": values["db_timezone"], "client_before": request_start.isoformat(),
        "client_after": request_end.isoformat(), "groups": records, "expected_success": len(conversation_ids),
    })
    print(json.dumps({"matched": sum(map(len, records.values())), "clock_ok": clock_ok, "unexpected_timing": sum(
        not item["timing_plausible"] for group in records.values() for item in group)}))


if __name__ == "__main__":
    main()
