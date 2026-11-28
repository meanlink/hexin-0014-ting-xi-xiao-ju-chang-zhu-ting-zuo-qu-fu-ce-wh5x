"""Sweep-batch training, model duty rotation and blind-test governance."""
from psycopg.types.json import Jsonb

from core.errors import DomainError
from domain.acoustic import ArtifactModel, train
from domain.profile_data import BANDS
from domain.rooms import overview

MIN_TRAINING_SWEEPS = 8
MIN_DISTINCT_PATTERNS = 4


# ---------------------------------------------------------------- helpers

def _active_revision(conn, room, *, lock=False):
    return overview(conn, room, lock=lock)["active_revision"]


def _load_readings(conn, reading_ids):
    rows = conn.execute(
        "SELECT * FROM loop_readings WHERE id = ANY(%s)", (list(reading_ids),)
    ).fetchall()
    if len(rows) != len(set(reading_ids)):
        raise DomainError(404, "One or more sweep readings do not exist")
    return rows


def _validate_normal_sweeps(rows, room, revision):
    for row in rows:
        if row["kind"] != "reference":
            raise DomainError(409, "Only normal reference sweeps are accepted")
        if row["room_code"] != room or row["revision"] != revision:
            raise DomainError(409, "Sweep belongs to a different room or layout revision")


def _reserve_usage(conn, reading_ids, *, model_id=None, blind_test_id=None):
    """Register the single allowed purpose of every normal sweep."""
    ids = sorted(set(reading_ids))
    conn.execute(
        "INSERT INTO sweep_usage(reading_id, model_id, blind_test_id) "
        "SELECT rid, %s, %s FROM unnest(%s::bigint[]) AS rid "
        "ON CONFLICT (reading_id) DO NOTHING",
        (model_id, blind_test_id, ids),
    )
    held = conn.execute(
        "SELECT reading_id, model_id, blind_test_id FROM sweep_usage WHERE reading_id = ANY(%s)",
        (ids,),
    ).fetchall()
    blocked = [row for row in held if row["model_id"] != model_id or row["blind_test_id"] != blind_test_id]
    if blocked:
        if any(row["model_id"] is not None for row in blocked):
            raise DomainError(409, "Sweep already used to train an acoustic model")
        raise DomainError(409, "Sweep already enrolled in a blind test")


def _release_blind_usage(conn, blind_test_id):
    conn.execute(
        "DELETE FROM sweep_usage WHERE blind_test_id=%s", (blind_test_id,)
    )


def _latest_duty(conn, room, revision=None, *, lock=False):
    query = (
        "SELECT model_duty.*, acoustic_models.artifact, acoustic_models.batch_id, "
        "acoustic_models.label AS model_label, acoustic_models.reference_count "
        "FROM model_duty JOIN acoustic_models ON acoustic_models.id = model_duty.model_id "
        "WHERE model_duty.room_code=%s AND model_duty.active"
    )
    params = [room]
    if revision is not None:
        query += " AND model_duty.revision=%s"
        params.append(revision)
    query += " ORDER BY model_duty.installed_at DESC, model_duty.id DESC LIMIT 1"
    if lock:
        query += " FOR UPDATE"
    return conn.execute(query, params).fetchone()


def active_artifact(conn, room, revision):
    duty = _latest_duty(conn, room, revision)
    if duty is None:
        return None
    return duty["model_id"], ArtifactModel(duty["artifact"]), duty


# ---------------------------------------------------------------- batches

def create_batch(conn, room, revision, label, reading_ids):
    current = _active_revision(conn, room, lock=True)
    if revision != current:
        raise DomainError(409, "Batch references an obsolete layout")
    ids = sorted(set(reading_ids))
    if len(ids) < MIN_TRAINING_SWEEPS:
        raise DomainError(409, f"A training batch needs at least {MIN_TRAINING_SWEEPS} normal sweeps")
    rows = _load_readings(conn, ids)
    _validate_normal_sweeps(rows, room, revision)
    batch = conn.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,%s,%s) RETURNING *",
        (room, revision, label),
    ).fetchone()
    conn.execute(
        "INSERT INTO batch_readings(batch_id,reading_id) SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (batch["id"], ids),
    )
    return get_batch(conn, room, batch["id"])


def list_batches(conn, room):
    return conn.execute(
        """SELECT b.*, count(br.reading_id)::int AS sweep_count,
                  EXISTS(SELECT 1 FROM acoustic_models m WHERE m.batch_id=b.id) AS has_model
           FROM sweep_batches b LEFT JOIN batch_readings br ON br.batch_id=b.id
           WHERE b.room_code=%s GROUP BY b.id ORDER BY b.id DESC""",
        (room,),
    ).fetchall()


def get_batch(conn, room, batch_id):
    row = conn.execute(
        """SELECT b.*, count(br.reading_id)::int AS sweep_count,
                  EXISTS(SELECT 1 FROM acoustic_models m WHERE m.batch_id=b.id) AS has_model,
                  array_agg(br.reading_id ORDER BY br.reading_id) AS reading_ids
           FROM sweep_batches b
           LEFT JOIN batch_readings br ON br.batch_id=b.id
           WHERE b.id=%s AND b.room_code=%s GROUP BY b.id""",
        (batch_id, room),
    ).fetchone()
    if row is None:
        raise DomainError(404, "Sweep batch does not exist")
    return row


# ---------------------------------------------------------------- models

def train_model(conn, room, revision, batch_id, label):
    current = _active_revision(conn, room, lock=True)
    if revision != current:
        raise DomainError(409, "Training request references an obsolete layout")
    batch = conn.execute(
        "SELECT * FROM sweep_batches WHERE id=%s AND room_code=%s FOR UPDATE",
        (batch_id, room),
    ).fetchone()
    if batch is None:
        raise DomainError(404, "Sweep batch does not exist")
    if batch["revision"] != revision:
        raise DomainError(409, "Batch belongs to a different layout revision")
    readings = conn.execute(
        "SELECT r.* FROM batch_readings b JOIN loop_readings r ON r.id=b.reading_id "
        "WHERE b.batch_id=%s ORDER BY r.id", (batch_id,),
    ).fetchall()
    _validate_normal_sweeps(readings, room, revision)
    if len(readings) < MIN_TRAINING_SWEEPS:
        raise DomainError(409, f"Training needs at least {MIN_TRAINING_SWEEPS} normal sweeps")
    if len({tuple(row[band] for band in BANDS) for row in readings}) < MIN_DISTINCT_PATTERNS:
        raise DomainError(409, "Training sweeps lack variation")

    artifact = train(readings)
    model = conn.execute(
        """INSERT INTO acoustic_models(room_code,revision,batch_id,label,artifact,reference_count)
           VALUES (%s,%s,%s,%s,%s,%s) RETURNING id""",
        (room, revision, batch_id, label, Jsonb(artifact), len(readings)),
    ).fetchone()
    model_id = model["id"]
    conn.execute(
        "INSERT INTO model_training_readings(model_id,reading_id) "
        "SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (model_id, artifact["training_reading_ids"]),
    )
    # Reservation is the hard guard: a sweep can train once and never blind-test.
    _reserve_usage(conn, artifact["training_reading_ids"], model_id=model_id)

    first_on_duty = _latest_duty(conn, room, revision) is None
    if first_on_duty:
        # The partial unique index guarantees only one active row per layout
        # even if two training jobs race to install the first model.
        conn.execute(
            "INSERT INTO model_duty(model_id,room_code,revision) VALUES (%s,%s,%s)",
            (model_id, room, revision),
        )
    return {
        "id": model_id,
        "room_code": room,
        "revision": revision,
        "batch_id": batch_id,
        "label": label,
        "reference_count": len(readings),
        "on_duty": first_on_duty,
        "artifact": artifact,
    }


def list_models(conn, room):
    return conn.execute(
        """SELECT m.id, m.room_code, m.revision, m.batch_id, m.label, m.reference_count,
                  m.created_at, d.model_id IS NOT NULL AS on_duty, d.installed_at AS on_duty_since
           FROM acoustic_models m
           LEFT JOIN LATERAL (
               SELECT model_id, installed_at FROM model_duty
               WHERE model_duty.room_code=m.room_code AND model_duty.revision=m.revision
                 AND model_duty.active
               ORDER BY installed_at DESC, id DESC LIMIT 1
           ) d ON d.model_id=m.id
           WHERE m.room_code=%s ORDER BY m.id DESC""",
        (room,),
    ).fetchall()


def get_model(conn, room, model_id):
    row = conn.execute(
        """SELECT m.id, m.room_code, m.revision, m.batch_id, m.label, m.reference_count,
                  m.created_at, m.artifact,
                  array_agg(t.reading_id ORDER BY t.reading_id) AS training_reading_ids,
                  d.model_id IS NOT NULL AS on_duty, d.installed_at AS on_duty_since
           FROM acoustic_models m
           JOIN model_training_readings t ON t.model_id=m.id
           LEFT JOIN LATERAL (
               SELECT model_id, installed_at FROM model_duty
               WHERE model_duty.room_code=m.room_code AND model_duty.revision=m.revision
                 AND model_duty.active
               ORDER BY installed_at DESC, id DESC LIMIT 1
           ) d ON d.model_id=m.id
           WHERE m.id=%s AND m.room_code=%s GROUP BY m.id, d.model_id, d.installed_at""",
        (model_id, room),
    ).fetchone()
    if row is None:
        raise DomainError(404, "Acoustic model does not exist")
    return row


def current_duty(conn, room):
    revision = _active_revision(conn, room)
    duty = _latest_duty(conn, room, revision)
    if duty is None:
        return {"room_code": room, "revision": revision, "on_duty_model": None}
    return {
        "room_code": room,
        "revision": revision,
        "on_duty_model": {
            "model_id": duty["model_id"],
            "label": duty["model_label"],
            "batch_id": duty["batch_id"],
            "reference_count": duty["reference_count"],
            "installed_at": duty["installed_at"],
        },
    }


# ---------------------------------------------------------------- blind tests

def enroll_blind_test(conn, room, revision, label, candidate_model_id, reading_ids):
    current = _active_revision(conn, room, lock=True)
    if revision != current:
        raise DomainError(409, "Blind test references an obsolete layout")
    candidate = conn.execute(
        "SELECT * FROM acoustic_models WHERE id=%s AND room_code=%s",
        (candidate_model_id, room),
    ).fetchone()
    if candidate is None:
        raise DomainError(404, "Candidate acoustic model does not exist")
    if candidate["revision"] != revision:
        raise DomainError(409, "Candidate model belongs to a different layout revision")
    if _latest_duty(conn, room, revision) is None:
        raise DomainError(409, "An on-duty model must be installed before a blind test")

    ids = sorted(set(reading_ids))
    if not ids:
        raise DomainError(409, "A blind test needs at least one normal sweep")
    rows = _load_readings(conn, ids)
    _validate_normal_sweeps(rows, room, revision)

    blind = conn.execute(
        """INSERT INTO blind_tests(room_code,revision,label,candidate_model_id)
           VALUES (%s,%s,%s,%s) RETURNING *""",
        (room, revision, label, candidate_model_id),
    ).fetchone()
    _reserve_usage(conn, ids, blind_test_id=blind["id"])
    conn.execute(
        "INSERT INTO blind_test_readings(blind_test_id,reading_id) "
        "SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (blind["id"], ids),
    )
    return get_blind_test(conn, room, blind["id"])


def list_blind_tests(conn, room):
    return conn.execute(
        """SELECT t.id, t.room_code, t.revision, t.label, t.candidate_model_id,
                  t.baseline_model_id, t.status, t.decision_note, t.created_at, t.decided_at,
                  count(br.reading_id)::int AS sweep_count
           FROM blind_tests t LEFT JOIN blind_test_readings br ON br.blind_test_id=t.id
           WHERE t.room_code=%s GROUP BY t.id ORDER BY t.id DESC""",
        (room,),
    ).fetchall()


def get_blind_test(conn, room, blind_id):
    blind = conn.execute(
        "SELECT * FROM blind_tests WHERE id=%s AND room_code=%s", (blind_id, room)
    ).fetchone()
    if blind is None:
        raise DomainError(404, "Blind test does not exist")
    readings = conn.execute(
        "SELECT reading_id FROM blind_test_readings WHERE blind_test_id=%s ORDER BY reading_id",
        (blind_id,),
    ).fetchall()
    outcome = conn.execute(
        "SELECT * FROM blind_test_outcomes WHERE blind_test_id=%s", (blind_id,)
    ).fetchone()
    return {**blind, "reading_ids": [row["reading_id"] for row in readings], "outcome": outcome}


def _record_outcome(conn, blind, *, decision, baseline_id, base_count, cand_count, note):
    conn.execute(
        """INSERT INTO blind_test_outcomes
           (blind_test_id,baseline_model_id,candidate_model_id,
            baseline_false_alarms,candidate_false_alarms,decision,note)
           VALUES (%s,%s,%s,%s,%s,%s,%s)""",
        (blind["id"], baseline_id, blind["candidate_model_id"],
         base_count, cand_count, decision, note),
    )
    conn.execute(
        "UPDATE blind_tests SET status=%s, baseline_model_id=%s, decided_at=now(), "
        "decision_note=%s WHERE id=%s",
        (decision, baseline_id, note, blind["id"]),
    )


def decide_blind_test(conn, blind_id, room=None):
    blind = conn.execute("SELECT * FROM blind_tests WHERE id=%s FOR UPDATE", (blind_id,)).fetchone()
    if blind is None or (room is not None and blind["room_code"] != room):
        raise DomainError(404, "Blind test does not exist")
    if blind["status"] != "open":
        raise DomainError(409, "Blind test already concluded")
    room, revision = blind["room_code"], blind["revision"]
    # Re-read the current on-duty model at decision time; it may have rotated
    # while the blind test was open.
    incumbent = _latest_duty(conn, room, revision, lock=True)
    candidate = conn.execute(
        "SELECT * FROM acoustic_models WHERE id=%s FOR UPDATE",
        (blind["candidate_model_id"],),
    ).fetchone()
    readings = conn.execute(
        "SELECT r.* FROM blind_test_readings b JOIN loop_readings r ON r.id=b.reading_id "
        "WHERE b.blind_test_id=%s ORDER BY r.id", (blind_id,),
    ).fetchall()
    blind_ids = [row["id"] for row in readings]

    def finish_returned(note):
        outcome = {
            "blind_test_id": blind_id, "decision": "returned",
            "baseline_model_id": incumbent["model_id"] if incumbent else None,
            "candidate_model_id": blind["candidate_model_id"],
            "baseline_false_alarms": None, "candidate_false_alarms": None, "note": note,
        }
        _record_outcome(
            conn, blind, decision="returned",
            baseline_id=outcome["baseline_model_id"], base_count=None, cand_count=None, note=note,
        )
        _release_blind_usage(conn, blind_id)
        return {**outcome, "reading_ids": blind_ids}

    if _active_revision(conn, room, lock=True) != revision:
        return finish_returned("Layout changed before the blind test concluded")
    if incumbent is None:
        return finish_returned("No on-duty model available for comparison")

    trained = {
        row["reading_id"]
        for row in conn.execute(
            "SELECT reading_id FROM model_training_readings WHERE model_id=%s",
            (blind["candidate_model_id"],),
        ).fetchall()
    }
    overlap = trained.intersection(blind_ids)
    if overlap:
        return finish_returned(
            "Blind sweeps were used to train the candidate; samples returned to the pool"
        )

    candidate_alarms, candidate_detail = ArtifactModel(candidate["artifact"]).false_alarms(readings)
    incumbent_alarms, incumbent_detail = ArtifactModel(incumbent["artifact"]).false_alarms(readings)

    if candidate_alarms < incumbent_alarms:
        decision = "promoted"
        note = "Candidate produced fewer false alarms on the blind sweeps"
        # Deactivate the previous duty row, then install the successor. Any
        # failure here aborts the whole transaction, leaving the old model on duty.
        conn.execute(
            "UPDATE model_duty SET active=false WHERE room_code=%s AND revision=%s AND active",
            (room, revision),
        )
        conn.execute(
            "INSERT INTO model_duty(model_id,room_code,revision) VALUES (%s,%s,%s)",
            (candidate["id"], room, revision),
        )
    else:
        decision = "retained"
        if candidate_alarms == incumbent_alarms:
            note = "False alarms tied; incumbent model retained"
        else:
            note = "Incumbent produced fewer false alarms; retained"
    _record_outcome(
        conn, blind, decision=decision, baseline_id=incumbent["model_id"],
        base_count=incumbent_alarms, cand_count=candidate_alarms, note=note,
    )
    if decision == "retained":
        _release_blind_usage(conn, blind_id)
    return {
        "blind_test_id": blind_id,
        "decision": decision,
        "baseline_model_id": incumbent["model_id"],
        "candidate_model_id": candidate["id"],
        "baseline_false_alarms": incumbent_alarms,
        "candidate_false_alarms": candidate_alarms,
        "incumbent_flagged": incumbent_detail,
        "candidate_flagged": candidate_detail,
        "note": note,
        "reading_ids": blind_ids,
    }
