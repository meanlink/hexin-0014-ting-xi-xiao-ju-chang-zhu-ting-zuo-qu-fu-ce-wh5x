from psycopg.types.json import Jsonb

from core.errors import DomainError
from domain.coverage import grade
from domain.model_governance import active_artifact
from domain.profile_data import assemble, assemble_spots
from domain.projection import fit, matrix, reconstruction
from domain.rooms import overview


def get_profile(conn, room, profile_id):
    record = conn.execute(
        "SELECT * FROM loop_profiles WHERE id=%s AND room_code=%s", (profile_id, room)
    ).fetchone()
    if record is None:
        raise DomainError(404, "Loop profile does not exist")
    return record


def measure_profile(conn, room, expected_revision):
    revision = overview(conn, room, lock=True)["active_revision"]
    if revision != expected_revision:
        raise DomainError(409, "Profile request references an obsolete layout")

    # When an acoustic model is on duty it keeps producing profiles, including
    # while a blind test for a candidate model is still open.
    incumbent = active_artifact(conn, room, revision)
    if incumbent is not None:
        model_id, model, duty = incumbent
        spots, last_reading = assemble_spots(conn, room, revision)
        zones, variance = model.profile_zones(spots)
        report = {
            "method": "on_duty_acoustic_model",
            "model_id": model_id,
            "model_label": duty["model_label"],
            "reference_count": duty["reference_count"],
            "explained_variance": [round(float(ratio), 4) for ratio in variance],
            "residual_limit": round(model.threshold, 4),
            "zones": zones,
        }
    else:
        references, spots, last_reading = assemble(conn, room, revision)
        scaler, reducer, threshold = fit(references)
        coords, residuals = reconstruction(scaler.transform(matrix(spots.values())), reducer)
        report = {
            "method": "RobustScaler/PCA",
            "reference_count": len(references),
            "explained_variance": [round(float(ratio), 4) for ratio in reducer.explained_variance_ratio_],
            "residual_limit": round(threshold, 4),
            "zones": [grade(spot, coords[i], residuals[i], threshold) for i, spot in enumerate(spots.values())],
        }

    profile = conn.execute(
        """INSERT INTO loop_profiles(room_code,revision,last_reading,report) VALUES (%s,%s,%s,%s)
           ON CONFLICT DO NOTHING RETURNING id""", (room, revision, last_reading, Jsonb(report))
    ).fetchone()
    if profile is None:
        profile = conn.execute(
            "SELECT id FROM loop_profiles WHERE room_code=%s AND revision=%s AND last_reading=%s",
            (room, revision, last_reading),
        ).fetchone()
    return {"profile_id": profile["id"], "revision": revision, **report}
