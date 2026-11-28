from core.errors import DomainError
from domain.model_governance import decide_blind_test, train_model
from domain.profiles import measure_profile


def run(conn, kind, payload):
    if kind == "loop_profile":
        return measure_profile(conn, payload["room"], payload["revision"])
    if kind == "model_training":
        return train_model(
            conn, payload["room"], payload["revision"], payload["batch_id"], payload["label"]
        )
    if kind == "blind_test_decision":
        return decide_blind_test(conn, payload["blind_id"], payload.get("room"))
    raise DomainError(400, "Unsupported task kind")
