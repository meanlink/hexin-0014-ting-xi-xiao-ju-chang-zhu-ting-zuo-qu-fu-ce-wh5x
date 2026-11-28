from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from core.access import allow
from core.db import transaction
from core.jobs import enqueue
from domain import model_governance as governance

router = APIRouter(prefix="/auditoriums", tags=["模型批次与盲测"])


class BatchRequest(BaseModel):
    revision: int = Field(ge=1)
    label: str = Field(min_length=2, max_length=80)
    reading_ids: list[int] = Field(min_length=1)


class TrainRequest(BaseModel):
    revision: int = Field(ge=1)
    batch_id: int = Field(ge=1)
    label: str = Field(min_length=2, max_length=80)


class BlindTestRequest(BaseModel):
    revision: int = Field(ge=1)
    label: str = Field(min_length=2, max_length=80)
    candidate_model_id: int = Field(ge=1)
    reading_ids: list[int] = Field(min_length=1)


@router.post("/{room}/sweep-batches")
def add_batch(room: str, body: BatchRequest, _member=Depends(allow("admin", "operator"))):
    with transaction() as conn:
        return governance.create_batch(conn, room, body.revision, body.label, body.reading_ids)


@router.get("/{room}/sweep-batches")
def batches(room: str, _member=Depends(allow())):
    with transaction() as conn:
        return {"batches": governance.list_batches(conn, room)}


@router.get("/{room}/sweep-batches/{batch_id}")
def batch_detail(room: str, batch_id: int, _member=Depends(allow())):
    with transaction() as conn:
        return governance.get_batch(conn, room, batch_id)


@router.post("/{room}/models/train")
def train_model(room: str, body: TrainRequest, _member=Depends(allow("admin", "operator"))):
    with transaction() as conn:
        return enqueue(conn, "model_training", {
            "room": room, "revision": body.revision,
            "batch_id": body.batch_id, "label": body.label,
        })


@router.get("/{room}/models/duty")
def duty_model(room: str, _member=Depends(allow())):
    with transaction() as conn:
        return governance.current_duty(conn, room)


@router.get("/{room}/models")
def models(room: str, _member=Depends(allow())):
    with transaction() as conn:
        return {"models": governance.list_models(conn, room)}


@router.get("/{room}/models/{model_id}")
def model_detail(room: str, model_id: int, _member=Depends(allow())):
    with transaction() as conn:
        return governance.get_model(conn, room, model_id)


@router.post("/{room}/blind-tests")
def add_blind_test(room: str, body: BlindTestRequest, _member=Depends(allow("admin", "operator"))):
    with transaction() as conn:
        return governance.enroll_blind_test(
            conn, room, body.revision, body.label, body.candidate_model_id, body.reading_ids
        )


@router.get("/{room}/blind-tests")
def blind_tests(room: str, _member=Depends(allow())):
    with transaction() as conn:
        return {"blind_tests": governance.list_blind_tests(conn, room)}


@router.get("/{room}/blind-tests/{blind_id}")
def blind_test_detail(room: str, blind_id: int, _member=Depends(allow())):
    with transaction() as conn:
        return governance.get_blind_test(conn, room, blind_id)


@router.post("/{room}/blind-tests/{blind_id}/decision")
def decide(room: str, blind_id: int, _member=Depends(allow("admin", "operator"))):
    with transaction() as conn:
        blind = governance.get_blind_test(conn, room, blind_id)
        if blind["status"] != "open":
            from core.errors import DomainError
            raise DomainError(409, "Blind test already concluded")
        return enqueue(conn, "blind_test_decision", {"room": room, "blind_id": blind_id})
