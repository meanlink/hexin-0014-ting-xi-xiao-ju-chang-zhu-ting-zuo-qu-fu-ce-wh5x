"""Concurrency: the sweep_usage registry is the hard single-purpose guard."""
import threading

import psycopg
import pytest

from core.config import DATABASE_URL
from core.errors import DomainError
from tests import sweep_factory as sf
from tests.conftest import add_reading, make_room


def _conn():
    return psycopg.connect(DATABASE_URL, autocommit=False)


def test_parallel_usage_claims_can_only_win_once(db):
    room = make_room(db)
    ids = [add_reading(db, room, f"r-{i:02d}", bands)
           for i, bands in enumerate(sf.incumbent_training())]
    # Placeholder parents so the sweep_usage foreign keys are satisfiable.
    db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,'p1 batch')", (room,),
    )
    batch_id = db.execute("SELECT id FROM sweep_batches ORDER BY id DESC LIMIT 1").fetchone()["id"]
    db.execute(
        "INSERT INTO acoustic_models(room_code,revision,batch_id,label,artifact,reference_count) "
        "VALUES (%s,1,%s,'m1 model','{}'::jsonb,1)",
        (room, batch_id),
    )
    model_id = db.execute("SELECT id FROM acoustic_models ORDER BY id DESC LIMIT 1").fetchone()["id"]
    db.execute(
        "INSERT INTO blind_tests(room_code,revision,label,candidate_model_id) VALUES (%s,1,'p2 blind',%s)",
        (room, model_id),
    )
    blind_id = db.execute("SELECT id FROM blind_tests ORDER BY id DESC LIMIT 1").fetchone()["id"]
    errors = []

    def claim(claim_model, claim_blind, ready, proceed):
        try:
            with _conn() as conn, conn.transaction():
                conn.execute(
                    "INSERT INTO sweep_usage(reading_id, model_id, blind_test_id) "
                    "SELECT rid, %s, %s FROM unnest(%s::bigint[]) AS rid",
                    (claim_model, claim_blind, ids),
                )
                ready.set()
                proceed.wait(timeout=5)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            ready.set()

    ready1, ready2 = threading.Event(), threading.Event()
    proceed = threading.Event()
    t1 = threading.Thread(target=claim, args=(model_id, None, ready1, proceed))
    t2 = threading.Thread(target=claim, args=(None, blind_id, ready2, proceed))
    t1.start()
    ready1.wait(timeout=5)
    t2.start()
    ready2.wait(timeout=5)
    proceed.set()
    t1.join(); t2.join()

    assert len(errors) == 1
    with _conn() as conn:
        rows = conn.execute(
            "SELECT model_id, blind_test_id, count(*) FROM sweep_usage GROUP BY 1, 2"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][2] == len(ids)


def test_reserve_helper_distinguishes_training_and_blind_conflicts(db):
    room = make_room(db)
    from domain.model_governance import _reserve_usage

    db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,'parent batch')", (room,)
    )
    batch_id = db.execute("SELECT id FROM sweep_batches").fetchone()["id"]
    for label in ("m11 model", "m12 model"):
        db.execute(
            "INSERT INTO acoustic_models(room_code,revision,batch_id,label,artifact,reference_count) "
            "VALUES (%s,1,%s,%s,'{}'::jsonb,1)", (room, batch_id, label),
        )
    m11, m12 = [row["id"] for row in db.execute(
        "SELECT id FROM acoustic_models ORDER BY id").fetchall()]
    for label, candidate in (("b22 blind", m11), ("b23 blind", m12)):
        db.execute(
            "INSERT INTO blind_tests(room_code,revision,label,candidate_model_id) VALUES (%s,1,%s,%s)",
            (room, label, candidate),
        )
    b22, b23 = [row["id"] for row in db.execute("SELECT id FROM blind_tests ORDER BY id").fetchall()]

    ids = [add_reading(db, room, f"r-{i:02d}", bands)
           for i, bands in enumerate(sf.candidate_training()[:10])]
    _reserve_usage(db, ids[:5], model_id=m11)
    _reserve_usage(db, ids[5:], blind_test_id=b22)
    with pytest.raises(DomainError) as train_conflict:
        _reserve_usage(db, [ids[0]], model_id=m12)
    assert "already used to train" in train_conflict.value.detail
    with pytest.raises(DomainError) as blind_conflict:
        _reserve_usage(db, [ids[5]], blind_test_id=b23)
    assert "already enrolled in a blind test" in blind_conflict.value.detail
