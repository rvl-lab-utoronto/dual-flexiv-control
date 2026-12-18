"""Small state-feedback baseline for the offline Jeju environment."""

import numpy as np


def make_policy():
    """Approach, push toward the goal, then withdraw to the left of the table."""
    pushing = False
    returning = False

    def act(obs):
        nonlocal pushing, returning
        center = obs["pose"][:2]
        delta = obs["goal"][:2] - center
        distance = np.linalg.norm(delta)
        r = obs["tip"] - center
        returning |= distance < 0.008
        if returning:
            # Back off radially, then go around the T before moving left (+Y).
            radius = np.linalg.norm(r)
            if obs["tip"][1] >= 0.30 or radius < 1e-6:
                return None
            if radius < 0.17:
                return 0.23 * r / radius
            if r[1] < 0 and abs(r[0]) < 0.17:
                return np.array([0.23 if r[0] >= 0 else -0.23, 0.0])
            return np.array([0.0, 0.23])
        axis = delta / distance
        if r @ axis < -0.125:
            pushing = True
        if r @ axis > 0.02:
            pushing = False
        if pushing:
            move = delta - r
        elif r @ axis > -0.10 and np.linalg.norm(r) < 0.19:
            # Tangent motion around the bounding circle.
            tangent = np.array([-r[1], r[0]])
            move = tangent * (1 if tangent @ axis < 0 else -1)
            move += (0.17 - np.linalg.norm(r)) * r / 0.05
        else:
            move = -axis * 0.165 - r
        return move * min(1 / obs["dt"], 0.23 / max(1e-6, np.linalg.norm(move)))

    return act


def make_rgb_policy():
    """Minimal color-tracking example. Assumes the nominal view and a fixed goal."""
    import cv2

    controller = make_policy()

    def act(obs):
        # Deliberately simple baseline. It loses track under some lighting.
        rgb = obs["rgb"]
        mask = cv2.inRange(rgb, (0, 85, 85), (50, 220, 220))
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        if n < 2 or stats[1:, 4].max() < 100:
            return None
        u, v = centers[1 + stats[1:, 4].argmax()] * 2
        # Coarse nominal camera inverse fit on training anchors (pixel to m).
        xy = np.array([0.000714 * u - 0.000622 * v + 0.2817, -0.000900 * u - 0.000999 * v + 1.0049])
        xy /= 0.0001376 * u + 0.0012045 * v + 0.4426
        return controller(dict(obs, pose=xy, goal=np.array([0.49, 0.0])))

    return act
