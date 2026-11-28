import os

os.environ.setdefault("DATABASE_URL", "postgresql://hexin:hexin-test@127.0.0.1:15432/hexin")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("PROJECT_ID", "hexin-test")
os.environ.setdefault("JWT_SECRET", "test-jwt-secret-0123456789abcdef-0123456789")
os.environ["SEED_DEMO"] = "false"

import fakeredis
import pytest
from fastapi.testclient import TestClient

import core.readiness as readiness
from core.access import issue
from core.bootstrap import migrate
from core.db import transaction
from core.passwords import encode_password
from domain import tasks

readiness.cache = fakeredis.FakeRedis()

ROLES = ("admin", "operator", "viewer")


@pytest.fixture(scope="session", autouse=True)
def _schema():
    migrate()
    yield


@pytest.fixture()
def db():
    with transaction() as conn:
        conn.autocommit = True
        for table in (
            "sweep_usage", "blind_test_outcomes", "blind_test_readings", "blind_tests",
            "model_duty", "model_training_readings", "acoustic_models",
            "batch_readings", "sweep_batches", "seat_releases", "loop_profiles",
            "loop_readings", "jobs", "audit_events", "seating_zones", "layouts",
            "auditoriums", "users",
        ):
            conn.execute(f"TRUNCATE TABLE {table} RESTART IDENTITY CASCADE")
        for role in ROLES:
            conn.execute(
                "INSERT INTO users(username,password,role) VALUES (%s,%s,%s)",
                (role, encode_password(f"{role}-pw"), role),
            )
        yield conn


@pytest.fixture()
def tokens(db):
    return {
        role: issue({"id": idx, "username": role, "role": role})
        for idx, role in enumerate(ROLES, start=1)
    }


@pytest.fixture()
def client(tokens):
    from main import app

    with TestClient(app) as test_client:
        test_client.tokens = tokens
        yield test_client


@pytest.fixture()
def run_job(db):
    def _run(job_id):
        row = db.execute("SELECT kind, payload FROM jobs WHERE id=%s", (job_id,)).fetchone()
        return tasks.run(db, row["kind"], row["payload"])

    return _run


# ------------------------------------------------------------------ helpers

def make_room(db, code="oak", revision=1):
    db.execute("INSERT INTO auditoriums(code,title) VALUES (%s,'测试场')", (code,))
    db.execute("INSERT INTO layouts VALUES (%s,%s,'测试布置')", (code, revision))
    db.execute("INSERT INTO seating_zones VALUES (%s,%s,%s)", (code, "front", 10))
    return code


def add_reading(db, room, meter_ref, bands, *, kind="reference", noise=-45.0,
                zone="front", revision=1):
    return db.execute(
        """INSERT INTO loop_readings
           (room_code,revision,zone,meter_ref,kind,hz100,hz500,hz1000,hz5000,noise)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (room, revision, zone, meter_ref, kind, *bands, noise),
    ).fetchone()["id"]


def grid_readings(db, room, prefix, centers, count=4):
    """Deterministic, distinct normal sweeps around the given band centers."""
    ids = []
    idx = 0
    for center in centers:
        for j in range(count):
            bump = (j - 1.5) * 0.08
            bands = [round(center + bump * (k + 1), 3) for k in range(4)]
            ids.append(add_reading(db, room, f"{prefix}-{idx:02d}", bands))
            idx += 1
    return ids


def auth(client, role):
    return {"Authorization": f"Bearer {client.tokens[role]}"}


@pytest.fixture()
def assert_rolls_back(db):
    """Run a failing domain operation inside a real transaction so its writes
    roll back the way the API and worker paths do."""
    from core.errors import DomainError

    def _run(operation, status=409):
        with pytest.raises(DomainError) as exc:
            with db.transaction():
                operation()
        assert exc.value.status == status
        return exc.value

    return _run
