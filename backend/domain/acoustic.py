"""Trained acoustic model artifacts and normal-sweep false alarm scoring."""
from domain.coverage import grade
from domain.projection import fit, matrix, reconstruction

ARTIFACT_VERSION = 1


def train(references):
    """Fit the same robust-scaler/PCA pipeline on one training batch."""
    from sklearn.decomposition import PCA

    scaler, reducer, threshold = fit(references)
    assert isinstance(reducer, PCA)
    return {
        "version": ARTIFACT_VERSION,
        "scaler_center": scaler.center_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "pca_components": reducer.components_.tolist(),
        "pca_mean": reducer.mean_.tolist(),
        "pca_explained_variance": reducer.explained_variance_.tolist(),
        "pca_explained_variance_ratio": [float(r) for r in reducer.explained_variance_ratio_],
        "pca_n_components": int(reducer.n_components_),
        "pca_n_features_in": int(reducer.n_features_in_),
        "residual_limit": float(threshold),
        "training_reading_ids": sorted(row["id"] for row in references),
        "reference_count": len(references),
    }


class ArtifactModel:
    def __init__(self, artifact):
        if artifact.get("version") != ARTIFACT_VERSION:
            raise ValueError("Unsupported acoustic model artifact version")
        self.artifact = artifact
        self.threshold = artifact["residual_limit"]

    def _pipeline(self):
        import numpy as np
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import RobustScaler

        scaler = RobustScaler(quantile_range=(25, 75))
        scaler.center_ = np.asarray(self.artifact["scaler_center"], dtype=float)
        scaler.scale_ = np.asarray(self.artifact["scaler_scale"], dtype=float)
        reducer = PCA(n_components=self.artifact["pca_n_components"])
        reducer.components_ = np.asarray(self.artifact["pca_components"], dtype=float)
        reducer.mean_ = np.asarray(self.artifact["pca_mean"], dtype=float)
        reducer.explained_variance_ = np.asarray(
            self.artifact["pca_explained_variance"], dtype=float
        )
        reducer.explained_variance_ratio_ = np.asarray(
            self.artifact["pca_explained_variance_ratio"], dtype=float
        )
        reducer.n_components_ = self.artifact["pca_n_components"]
        reducer.n_features_in_ = self.artifact["pca_n_features_in"]
        return scaler, reducer

    def false_alarms(self, readings):
        """Flag known-normal sweeps the same way production profiles do."""
        if not readings:
            return 0, []
        scaler, reducer = self._pipeline()
        scaled = scaler.transform(matrix(readings))
        coordinates, residuals = reconstruction(scaled, reducer)
        flagged = []
        for i, reading in enumerate(readings):
            verdict = grade(reading, coordinates[i], residuals[i], self.threshold)
            if verdict["disposition"] == "retest":
                flagged.append({
                    "reading_id": reading["id"],
                    "reasons": verdict["reasons"],
                    "reconstruction_error": verdict["reconstruction_error"],
                })
        return len(flagged), flagged

    def profile_zones(self, spots):
        scaler, reducer = self._pipeline()
        scaled = scaler.transform(matrix(spots.values()))
        coordinates, residuals = reconstruction(scaled, reducer)
        zones = [
            grade(spot, coordinates[i], residuals[i], self.threshold)
            for i, spot in enumerate(spots.values())
        ]
        return zones, self.artifact["pca_explained_variance_ratio"]
