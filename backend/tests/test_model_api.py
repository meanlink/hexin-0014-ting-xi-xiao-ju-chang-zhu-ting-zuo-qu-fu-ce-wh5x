"""HTTP-level coverage: roles, job queue, audit and the legacy profile path."""
from tests import sweep_factory as sf
from tests.conftest import add_reading, auth, make_room


def post_job(client, role, path, payload):
    response = client.post(path, json=payload, headers=auth(client, role))
    assert response.status_code == 200, response.text
    job = response.json()
    assert job["status"] == "queued"
    return job["id"]


def wait_job(db, job_id):
    from domain import tasks
    row = db.execute("SELECT kind, payload FROM jobs WHERE id=%s", (job_id,)).fetchone()
    return tasks.run(db, row["kind"], row["payload"])


def seed_readings(client, role, room, bands, prefix):
    ids = []
    for i, bands_row in enumerate(bands):
        payload = {
            "revision": 1, "zone": "front", "meter_ref": f"{prefix}-{i:02d}",
            "kind": "reference",
            "hz100": bands_row[0], "hz500": bands_row[1],
            "hz1000": bands_row[2], "hz5000": bands_row[3], "noise": -45.0,
        }
        r = client.post(f"/auditoriums/{room}/readings", json=payload, headers=auth(client, role))
        assert r.status_code == 200, r.text
        ids.append(r.json()["id"])
    return ids


def full_pipeline(client, db, room, blind_factory):
    inc = seed_readings(client, "operator", room, sf.incumbent_training(), "inc")
    r = client.post(f"/auditoriums/{room}/sweep-batches",
                    json={"revision": 1, "label": "inc batch", "reading_ids": inc},
                    headers=auth(client, "operator"))
    assert r.status_code == 200, r.text
    batch_a = r.json()["id"]
    job_id = post_job(client, "operator", f"/auditoriums/{room}/models/train",
                      {"revision": 1, "batch_id": batch_a, "label": "inc model"})
    incumbent = wait_job(db, job_id)

    cand = seed_readings(client, "operator", room, sf.candidate_training(), "cand")
    r = client.post(f"/auditoriums/{room}/sweep-batches",
                    json={"revision": 1, "label": "cand batch", "reading_ids": cand},
                    headers=auth(client, "operator"))
    batch_b = r.json()["id"]
    job_id = post_job(client, "operator", f"/auditoriums/{room}/models/train",
                      {"revision": 1, "batch_id": batch_b, "label": "cand model"})
    candidate = wait_job(db, job_id)

    blind = seed_readings(client, "operator", room, blind_factory(), "blind")
    r = client.post(f"/auditoriums/{room}/blind-tests",
                    json={"revision": 1, "label": "http blind",
                          "candidate_model_id": candidate["id"], "reading_ids": blind},
                    headers=auth(client, "operator"))
    assert r.status_code == 200, r.text
    blind_id = r.json()["id"]
    job_id = post_job(client, "operator", f"/auditoriums/{room}/blind-tests/{blind_id}/decision", {})
    return incumbent, candidate, blind_id, wait_job(db, job_id)


def test_full_promotion_flow_over_http(client, db):
    room = make_room(db)
    incumbent, candidate, blind_id, outcome = full_pipeline(client, db, room, sf.blind_candidate_wins)
    assert outcome["decision"] == "promoted"
    assert outcome["candidate_false_alarms"] < outcome["baseline_false_alarms"]

    r = client.get(f"/auditoriums/{room}/models/duty", headers=auth(client, "viewer"))
    assert r.status_code == 200
    assert r.json()["on_duty_model"]["model_id"] == candidate["id"]

    r = client.get(f"/auditoriums/{room}/blind-tests/{blind_id}", headers=auth(client, "viewer"))
    body = r.json()
    assert body["status"] == "promoted"
    assert body["outcome"]["baseline_model_id"] == incumbent["id"]
    assert body["outcome"]["candidate_model_id"] == candidate["id"]
    assert isinstance(body["outcome"]["baseline_false_alarms"], int)
    assert isinstance(body["outcome"]["candidate_false_alarms"], int)


def test_full_retained_flow_over_http(client, db):
    room = make_room(db)
    incumbent, candidate, blind_id, outcome = full_pipeline(client, db, room, sf.blind_tie)
    assert outcome["decision"] == "retained"
    r = client.get(f"/auditoriums/{room}/models/duty", headers=auth(client, "viewer"))
    assert r.json()["on_duty_model"]["model_id"] == incumbent["id"]


def test_viewer_cannot_write_and_anonymous_rejected(client, db):
    room = make_room(db)
    payload = {"revision": 1, "label": "x" * 4, "reading_ids": [1]}
    r = client.post(f"/auditoriums/{room}/sweep-batches", json=payload,
                    headers=auth(client, "viewer"))
    assert r.status_code == 403
    r = client.post(f"/auditoriums/{room}/sweep-batches", json=payload)
    assert r.status_code == 401
    r = client.get(f"/auditoriums/{room}/models", headers=auth(client, "viewer"))
    assert r.status_code == 200


def test_double_dip_rejected_over_http(client, db):
    room = make_room(db)
    incumbent, candidate, _, _ = full_pipeline(client, db, room, sf.blind_tie)
    # Take a training sweep and try to enroll it blind.
    trained = db.execute(
        "SELECT reading_id FROM model_training_readings WHERE model_id=%s LIMIT 1",
        (incumbent["id"],),
    ).fetchone()["reading_id"]
    r = client.post(f"/auditoriums/{room}/blind-tests",
                    json={"revision": 1, "label": "double dip",
                          "candidate_model_id": candidate["id"], "reading_ids": [trained]},
                    headers=auth(client, "admin"))
    assert r.status_code == 409
    assert "already used to train" in r.json()["detail"]


def test_write_actions_are_audited(client, db):
    room = make_room(db)
    ids = seed_readings(client, "admin", room, sf.incumbent_training()[:8], "aud")
    client.post(f"/auditoriums/{room}/sweep-batches",
                json={"revision": 1, "label": "audited batch", "reading_ids": ids},
                headers=auth(client, "admin"))
    events = db.execute(
        "SELECT path FROM audit_events WHERE actor='admin' AND method='POST' "
        "AND path='/auditoriums/{room}/sweep-batches'"
    ).fetchall()
    assert len(events) == 1


def test_profile_without_model_uses_legacy_fit(client, db):
    room = make_room(db)
    # Eight varied references plus a spot, no model trained.
    seed_readings(client, "operator", room, sf.incumbent_training()[:8], "ref")
    add_reading(db, room, "spot-1", [-4, -4, -4, -4], kind="spot")
    job_id = post_job(client, "operator", f"/auditoriums/{room}/profiles", {"revision": 1})
    result = wait_job(db, job_id)
    assert result["method"] == "RobustScaler/PCA"
    assert "model_id" not in result


def test_profile_uses_on_duty_model_after_training(client, db):
    room = make_room(db)
    ids = seed_readings(client, "operator", room, sf.incumbent_training(), "ref")
    r = client.post(f"/auditoriums/{room}/sweep-batches",
                    json={"revision": 1, "label": "duty batch", "reading_ids": ids},
                    headers=auth(client, "operator"))
    job_id = post_job(client, "operator", f"/auditoriums/{room}/models/train",
                      {"revision": 1, "batch_id": r.json()["id"], "label": "duty"})
    model = wait_job(db, job_id)
    add_reading(db, room, "spot-1", [-4, -4, -4, -4], kind="spot")
    job_id = post_job(client, "operator", f"/auditoriums/{room}/profiles", {"revision": 1})
    result = wait_job(db, job_id)
    assert result["method"] == "on_duty_acoustic_model"
    assert result["model_id"] == model["id"]


def test_decision_endpoint_rejects_concluded_blind_test(client, db):
    room = make_room(db)
    _, _, blind_id, outcome = full_pipeline(client, db, room, sf.blind_tie)
    r = client.post(f"/auditoriums/{room}/blind-tests/{blind_id}/decision",
                    json={}, headers=auth(client, "operator"))
    assert r.status_code == 409
