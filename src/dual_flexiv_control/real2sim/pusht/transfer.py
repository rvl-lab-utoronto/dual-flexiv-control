"""Empirical post-placement return distribution for the 15 Hz Jeju protocol."""

import numpy as np


def landmark(iou, y):
    start = np.flatnonzero(iou >= 0.59)
    score = np.where((y >= 0.17) & np.isfinite(iou), iou, 0.0)
    if not len(start):
        return None, len(y) - 1, float(score.max())
    a = start[0]
    b = min(a + 30, len(y) - 1)
    done = np.flatnonzero(score[: b + 1] >= 0.59)
    if len(done):
        return None, int(done[0]), float(score[: done[0] + 1].max())
    obs = iou[a : b + 1]
    # Distances in approximate physical units, fixed before comparison.
    # Early, precise, sustained placements and initial withdrawal motion.
    features = np.array(
        [
            a / 450,
            np.nanmax(obs) / 0.12,
            np.nanmean(obs) / 0.18,
            np.max(y[a : b + 1]) / 0.10,
            (y[b] - y[a]) / 0.10,
        ]
    )
    return features, b, float(score[: b + 1].max())


class Transfer:
    def __init__(self, donors, excluded):
        keep = [d for d in donors if d[0]["family"] not in excluded]
        if not keep:
            raise ValueError("no independent hardware continuations")
        self.ids = [d[0]["episode"] for d in keep]
        self.features = np.stack([d[1] for d in keep])
        self.peaks = np.stack(
            [
                np.pad(d[2][:1500], (0, max(0, 1500 - len(d[2]))), mode="edge")
                for d in keep
            ]
        )

    def save(self, path):
        np.savez_compressed(
            path, version=1, ids=self.ids, features=self.features, peaks=self.peaks
        )

    @classmethod
    def load(cls, path):
        model = cls.__new__(cls)
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != 1:
                raise ValueError("unknown return model version")
            model.ids = z["ids"].tolist()
            model.features = z["features"]
            model.peaks = z["peaks"]
        n = len(model.ids)
        if not n or model.features.shape != (n, 5) or model.peaks.shape != (n, 1500):
            raise ValueError("invalid model dimensions")
        return model

    def estimate(self, iou, y, budget=1500):
        """Expected best return IoU and hardware SR for one simulated trajectory.

        The raw success event is unchanged. Call this separately for prediction.
        The sample at time zero is included in a budget of 1500 transitions.
        """
        iou, y = np.asarray(iou), np.asarray(y)
        if (
            iou.ndim != 1
            or iou.shape != y.shape
            or len(y) == 0
            or len(y) > budget + 1
            or budget < 1
            or budget > 1500
            or not np.isfinite(iou).all()
            or not np.isfinite(y).all()
            or np.min(iou) < 0
            or np.max(iou) > 1
        ):
            raise ValueError("invalid trajectory or budget")
        if len(y) < budget + 1 and not np.any((iou >= 0.59) & (y >= 0.17)):
            raise ValueError("truncated before success")
        x, end, observed = landmark(iou, y)
        remain = budget - end
        if x is None or remain <= 0:
            return observed, float(observed >= 0.59)
        dist = np.sum((self.features - x) ** 2, axis=1)
        weights = np.exp(-0.5 * (dist - dist.min()))
        scores = np.maximum(observed, self.peaks[:, remain - 1])
        return np.average(scores, weights=weights), np.average(
            scores >= 0.59, weights=weights
        )
