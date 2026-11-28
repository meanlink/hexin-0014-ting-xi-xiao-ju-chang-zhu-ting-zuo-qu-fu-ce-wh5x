"""Regression: background job results must be JSON-serializable into jobs.result."""
from psycopg.types.json import Jsonb

from tests import sweep_factory as sf
from tests.conftest import add_reading, make_room


def _batch(db, room, bands, prefix, label):
    ids = [add_reading(db, room, f"{prefix}-{i:02d}", row) for i, row in enumerate(bands)]
    batch = db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,%s) RETURNING *",
        (room, label),
    ).fetchone()
    db.execute(
        "INSERT INTO batch_readings(batch_id,reading_id) SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (batch["id"], ids),
    )
    return batch["id"]


def test_training_job_result_persists_as_jsonb(db):
    from domain.tasks import run

    room = make_room(db)
    batch_id = _batch(db, room, sf.incumbent_training(), "inc", "inc batch")
    payload = {"room": room, "revision": 1, "batch_id": batch_id, "label": "inc model"}
    result = run(db, "model_training", payload)
    # The queue worker stores exactly this via Jsonb; emulate it to catch
    # non-serializable values such as datetime.
    stored = db.execute(
        "INSERT INTO jobs(kind,payload,status,result) VALUES ('x','{}'::jsonb,'succeeded',%s) RETURNING result",
        (Jsonb(result),),
    ).fetchone()["result"]
    assert stored["id"] == result["id"]
    assert stored["on_duty"] is True
    assert stored["artifact"]["residual_limit"] > 0


def test_blind_decision_job_result_persists_as_jsonb(db):
    from domain.model_governance import enroll_blind_test, train_model
    from domain.tasks import run

    room = make_room(db)
    first_batch = _batch(db, room, sf.incumbent_training(), "inc", "inc batch")
    incumbent = train_model(db, room, 1, first_batch, "inc model")
    second_batch = _batch(db, room, sf.candidate_training(), "cand", "cand batch")
    candidate = train_model(db, room, 1, second_batch, "cand model")
    blind_ids = [add_reading(db, room, f"blind-{i:02d}", row)
                 for i, row in enumerate(sf.blind_candidate_wins())]
    blind = enroll_blind_test(db, room, 1, "json blind", candidate["id"], blind_ids)
    result = run(db, "blind_test_decision", {"room": room, "blind_id": blind["id"]})
    stored = db.execute(
        "INSERT INTO jobs(kind,payload,status,result) VALUES ('x','{}'::jsonb,'succeeded',%s) RETURNING result",
        (Jsonb(result),),
    ).fetchone()["result"]
    assert stored["decision"] == "promoted"
    assert stored["baseline_model_id"] == incumbent["id"]
    assert isinstance(stored["baseline_false_alarms"], int)
