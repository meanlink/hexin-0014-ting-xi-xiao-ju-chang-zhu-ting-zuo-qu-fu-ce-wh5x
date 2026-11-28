"""End-to-end rules for sweep-batch training, duty rotation and blind tests."""
import pytest

from core.errors import DomainError
from tests import sweep_factory as sf
from tests.conftest import add_reading, grid_readings, make_room


def insert_sweeps(db, room, bands_iter, prefix):
    return [add_reading(db, room, f"{prefix}-{i:02d}", bands) for i, bands in enumerate(bands_iter)]


def train_first_model(db, room="oak"):
    ids_a = insert_sweeps(db, room, sf.incumbent_training(), "inc")
    batch = db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,'incumbent batch') RETURNING *",
        (room,),
    ).fetchone()
    db.execute(
        "INSERT INTO batch_readings(batch_id,reading_id) SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (batch["id"], ids_a),
    )
    from domain.model_governance import train_model
    result = train_model(db, room, 1, batch["id"], "incumbent model")
    return result["id"], ids_a


def train_candidate_model(db, room="oak"):
    ids_b = insert_sweeps(db, room, sf.candidate_training(), "cand")
    batch = db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,'candidate batch') RETURNING *",
        (room,),
    ).fetchone()
    db.execute(
        "INSERT INTO batch_readings(batch_id,reading_id) SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (batch["id"], ids_b),
    )
    from domain.model_governance import train_model
    result = train_model(db, room, 1, batch["id"], "candidate model")
    return result["id"], ids_b


def two_models(db, room="oak"):
    incumbent_id, inc_ids = train_first_model(db, room)
    candidate_id, cand_ids = train_candidate_model(db, room)
    return incumbent_id, candidate_id, inc_ids, cand_ids


# ------------------------------------------------------------------ rule 1

def test_first_trained_model_goes_on_duty_automatically(db):
    room = make_room(db)
    model_id, _ = train_first_model(db, room)
    duty = db.execute(
        "SELECT * FROM model_duty WHERE room_code=%s ORDER BY id", (room,)
    ).fetchall()
    assert len(duty) == 1
    assert duty[0]["model_id"] == model_id


def test_second_trained_model_does_not_replace_incumbent(db):
    room = make_room(db)
    incumbent_id, candidate_id, _, _ = two_models(db, room)
    rows = db.execute("SELECT model_id FROM model_duty WHERE room_code=%s ORDER BY id", (room,)).fetchall()
    assert [row["model_id"] for row in rows] == [incumbent_id]
    assert candidate_id != incumbent_id


# ------------------------------------------------------------------ rule 2

def test_training_sweep_cannot_join_another_training(db, assert_rolls_back):
    room = make_room(db)
    _, inc_ids = train_first_model(db, room)
    reused = inc_ids[:8]
    extra = insert_sweeps(db, room, sf.candidate_training()[:8], "extra")
    batch = db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,'reuse') RETURNING *",
        (room,),
    ).fetchone()
    db.execute(
        "INSERT INTO batch_readings(batch_id,reading_id) SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (batch["id"], reused + extra),
    )
    from domain.model_governance import train_model
    assert_rolls_back(lambda: train_model(db, room, 1, batch["id"], "reuse model"))
    assert db.execute("SELECT count(*) AS n FROM acoustic_models").fetchone()["n"] == 1
    assert db.execute("SELECT count(*) AS n FROM model_duty").fetchone()["n"] == 1


def test_training_sweep_cannot_enroll_in_blind_test(db, assert_rolls_back):
    room = make_room(db)
    _, candidate_id, inc_ids, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import enroll_blind_test
    assert_rolls_back(
        lambda: enroll_blind_test(db, room, 1, "tainted", candidate_id, blind_ids + inc_ids[:2])
    )
    assert db.execute("SELECT count(*) AS n FROM blind_tests").fetchone()["n"] == 0
    assert db.execute("SELECT count(*) AS n FROM sweep_usage WHERE blind_test_id IS NOT NULL").fetchone()["n"] == 0


def test_sweep_cannot_be_enrolled_in_two_blind_tests(db):
    room = make_room(db)
    _, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import enroll_blind_test
    enroll_blind_test(db, room, 1, "first", candidate_id, blind_ids)
    with pytest.raises(DomainError) as exc:
        enroll_blind_test(db, room, 1, "second", candidate_id, blind_ids[:4])
    assert exc.value.status == 409


def test_spot_readings_rejected_from_batch_and_blind(db):
    room = make_room(db)
    _, candidate_id, _, _ = two_models(db, room)
    spot_id = add_reading(db, room, "spot-x", [-3, -3, -3, -3], kind="spot")
    refs = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import create_batch, enroll_blind_test
    with pytest.raises(DomainError):
        create_batch(db, room, 1, "spot batch", refs[:7] + [spot_id])
    with pytest.raises(DomainError):
        enroll_blind_test(db, room, 1, "spot blind", candidate_id, refs[:3] + [spot_id])


# ------------------------------------------------------------------ rule 3

def test_blind_test_requires_existing_on_duty_model(db):
    room = make_room(db)
    # Only create a candidate without any incumbent: train first model auto-goes
    # on duty, so instead build a model then remove duty to assert the guard.
    candidate_id, _ = train_first_model(db, room)
    db.execute("DELETE FROM model_duty WHERE room_code=%s", (room,))
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import enroll_blind_test
    with pytest.raises(DomainError) as exc:
        enroll_blind_test(db, room, 1, "no duty", candidate_id, blind_ids)
    assert exc.value.status == 409


def test_profiles_keep_running_with_incumbent_while_blind_open(db):
    room = make_room(db)
    incumbent_id, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import enroll_blind_test
    enroll_blind_test(db, room, 1, "open blind", candidate_id, blind_ids)

    add_reading(db, room, "spot-1", [-4, -4, -4, -4], kind="spot")
    from domain.profiles import measure_profile
    result = measure_profile(db, room, 1)
    assert result["method"] == "on_duty_acoustic_model"
    assert result["model_id"] == incumbent_id
    assert result["zones"][0]["zone"] == "front"


# ------------------------------------------------------------------ rule 4

def test_candidate_with_fewer_false_alarms_takes_over(db):
    room = make_room(db)
    incumbent_id, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import decide_blind_test, enroll_blind_test
    blind = enroll_blind_test(db, room, 1, "promotion", candidate_id, blind_ids)
    outcome = decide_blind_test(db, blind["id"])

    assert outcome["decision"] == "promoted"
    assert outcome["baseline_model_id"] == incumbent_id
    assert outcome["candidate_model_id"] == candidate_id
    assert outcome["candidate_false_alarms"] < outcome["baseline_false_alarms"]
    duty = db.execute(
        "SELECT model_id, active FROM model_duty WHERE room_code=%s ORDER BY id", (room,)
    ).fetchall()
    assert [(row["model_id"], row["active"]) for row in duty] == [
        (incumbent_id, False), (candidate_id, True),
    ]
    stored = db.execute("SELECT * FROM blind_test_outcomes WHERE blind_test_id=%s", (blind["id"],)).fetchone()
    assert stored["decision"] == "promoted"
    assert stored["baseline_false_alarms"] == outcome["baseline_false_alarms"]
    assert stored["candidate_false_alarms"] == outcome["candidate_false_alarms"]
    blind_row = db.execute("SELECT status FROM blind_tests WHERE id=%s", (blind["id"],)).fetchone()
    assert blind_row["status"] == "promoted"
    # Promoted blind samples stay locked.
    assert db.execute(
        "SELECT count(*) AS n FROM sweep_usage WHERE blind_test_id=%s", (blind["id"],)
    ).fetchone()["n"] == len(blind_ids)


def test_equal_false_alarms_keeps_incumbent(db):
    room = make_room(db)
    incumbent_id, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_tie(), "tie")
    from domain.model_governance import decide_blind_test, enroll_blind_test
    blind = enroll_blind_test(db, room, 1, "tie test", candidate_id, blind_ids)
    outcome = decide_blind_test(db, blind["id"])

    assert outcome["decision"] == "retained"
    assert outcome["candidate_false_alarms"] == outcome["baseline_false_alarms"]
    duty = db.execute(
        "SELECT model_id FROM model_duty WHERE room_code=%s ORDER BY id DESC LIMIT 1", (room,)
    ).fetchone()
    assert duty["model_id"] == incumbent_id
    assert db.execute(
        "SELECT status FROM blind_tests WHERE id=%s", (blind["id"],)
    ).fetchone()["status"] == "retained"
    # Retained blind samples are released and can be re-enrolled.
    assert db.execute(
        "SELECT count(*) AS n FROM sweep_usage WHERE blind_test_id=%s", (blind["id"],)
    ).fetchone()["n"] == 0


def test_incumbent_with_fewer_false_alarms_stays(db):
    room = make_room(db)
    incumbent_id, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_incumbent_wins(), "inc-win")
    from domain.model_governance import decide_blind_test, enroll_blind_test
    blind = enroll_blind_test(db, room, 1, "incumbent wins", candidate_id, blind_ids)
    outcome = decide_blind_test(db, blind["id"])

    assert outcome["decision"] == "retained"
    assert outcome["baseline_false_alarms"] < outcome["candidate_false_alarms"]
    assert db.execute(
        "SELECT model_id FROM model_duty WHERE room_code=%s ORDER BY id DESC LIMIT 1", (room,)
    ).fetchone()["model_id"] == incumbent_id


def test_released_sweeps_can_be_reused_after_retained_conclusion(db):
    room = make_room(db)
    _, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_tie(), "tie")
    from domain.model_governance import decide_blind_test, enroll_blind_test
    first = enroll_blind_test(db, room, 1, "first tie", candidate_id, blind_ids)
    decide_blind_test(db, first["id"])
    second = enroll_blind_test(db, room, 1, "second tie", candidate_id, blind_ids)
    assert second["id"] != first["id"]
    assert second["reading_ids"] == blind_ids


# ------------------------------------------------------------------ rule 5

def test_decision_recompares_against_rotated_incumbent(db):
    room = make_room(db)
    incumbent_a, candidate_b, _, _ = two_models(db, room)
    # Third model that wins on the same blind region; promote it out-of-band
    # while the original blind test stays open.
    ids_c = insert_sweeps(db, room, sf.candidate_training(), "third")
    batch = db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,'third batch') RETURNING *",
        (room,),
    ).fetchone()
    db.execute(
        "INSERT INTO batch_readings(batch_id,reading_id) SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (batch["id"], ids_c),
    )
    from domain.model_governance import (
        decide_blind_test, enroll_blind_test, train_model,
    )
    # The third batch reuses no prior sweep, so training succeeds.
    third = train_model(db, room, 1, batch["id"], "third model")
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    blind = enroll_blind_test(db, room, 1, "rotation blind", candidate_b, blind_ids)
    # Rotate duty through the same mechanism a concluded blind test uses.
    db.execute(
        "UPDATE model_duty SET active=false WHERE room_code=%s AND revision=1 AND active", (room,)
    )
    db.execute(
        "INSERT INTO model_duty(model_id,room_code,revision) VALUES (%s,%s,1)",
        (third["id"], room),
    )
    outcome = decide_blind_test(db, blind["id"])
    # Baseline recorded at decision time is the newly installed third model.
    assert outcome["baseline_model_id"] == third["id"]
    assert incumbent_a != third["id"]
    stored = db.execute("SELECT * FROM blind_test_outcomes WHERE blind_test_id=%s", (blind["id"],)).fetchone()
    assert stored["baseline_model_id"] == third["id"]


def test_conclusion_returns_when_blind_sample_trained_into_candidate(db):
    room = make_room(db)
    incumbent_id, candidate_id, _, cand_ids = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import decide_blind_test, enroll_blind_test
    blind = enroll_blind_test(db, room, 1, "tainted blind", candidate_id, blind_ids)
    # Simulate contamination that bypassed enrollment (defense-in-depth guard).
    db.execute(
        "INSERT INTO model_training_readings(model_id,reading_id) VALUES (%s,%s) ON CONFLICT DO NOTHING",
        (candidate_id, blind_ids[0]),
    )
    outcome = decide_blind_test(db, blind["id"])

    assert outcome["decision"] == "returned"
    assert outcome["baseline_false_alarms"] is None
    assert db.execute(
        "SELECT model_id FROM model_duty WHERE room_code=%s ORDER BY id DESC LIMIT 1", (room,)
    ).fetchone()["model_id"] == incumbent_id
    assert db.execute(
        "SELECT status FROM blind_tests WHERE id=%s", (blind["id"],)
    ).fetchone()["status"] == "returned"
    # Samples are returned to the pool for re-enrollment.
    assert db.execute(
        "SELECT count(*) AS n FROM sweep_usage WHERE blind_test_id=%s", (blind["id"],)
    ).fetchone()["n"] == 0
    again = enroll_blind_test(db, room, 1, "re-enrolled", candidate_id, blind_ids[1:])
    assert again["reading_ids"] == blind_ids[1:]


def test_conclusion_returns_when_layout_revision_changed(db):
    room = make_room(db)
    incumbent_id, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_candidate_wins(), "blind")
    from domain.model_governance import decide_blind_test, enroll_blind_test
    blind = enroll_blind_test(db, room, 1, "layout drift", candidate_id, blind_ids)
    db.execute("INSERT INTO layouts VALUES (%s,2,'new furniture')", (room,))
    db.execute("UPDATE auditoriums SET active_revision=2 WHERE code=%s", (room,))
    outcome = decide_blind_test(db, blind["id"])
    assert outcome["decision"] == "returned"
    assert "Layout changed" in outcome["note"]
    assert db.execute(
        "SELECT model_id FROM model_duty WHERE room_code=%s AND revision=1 ORDER BY id DESC LIMIT 1",
        (room,),
    ).fetchone()["model_id"] == incumbent_id
    assert db.execute(
        "SELECT count(*) AS n FROM sweep_usage WHERE blind_test_id=%s", (blind["id"],)
    ).fetchone()["n"] == 0


def test_open_blind_cannot_be_decided_twice(db):
    room = make_room(db)
    _, candidate_id, _, _ = two_models(db, room)
    blind_ids = insert_sweeps(db, room, sf.blind_tie(), "tie")
    from domain.model_governance import decide_blind_test, enroll_blind_test
    blind = enroll_blind_test(db, room, 1, "once", candidate_id, blind_ids)
    decide_blind_test(db, blind["id"])
    with pytest.raises(DomainError) as exc:
        decide_blind_test(db, blind["id"])
    assert exc.value.status == 409


# ------------------------------------------------------------------ rule 6

def test_training_validation_requires_eight_varied_sweeps(db):
    room = make_room(db)
    too_few = grid_readings(db, room, "few", [-3.0], count=3)  # 3 rows
    batch = db.execute(
        "INSERT INTO sweep_batches(room_code,revision,label) VALUES (%s,1,'small') RETURNING *",
        (room,),
    ).fetchone()
    db.execute(
        "INSERT INTO batch_readings(batch_id,reading_id) SELECT %s, rid FROM unnest(%s::bigint[]) AS rid",
        (batch["id"], too_few),
    )
    from domain.model_governance import train_model
    with pytest.raises(DomainError):
        train_model(db, room, 1, batch["id"], "small model")


def test_revision_guards_reject_stale_layout_requests(db):
    room = make_room(db)
    db.execute("INSERT INTO layouts VALUES (%s,2,'next')", (room,))
    db.execute("UPDATE auditoriums SET active_revision=2 WHERE code=%s", (room,))
    refs = grid_readings(db, room, "old", [-3.0, -4.0])
    from domain.model_governance import create_batch
    with pytest.raises(DomainError) as exc:
        create_batch(db, room, 1, "stale", refs)
    assert exc.value.status == 409
