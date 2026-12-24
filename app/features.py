import numpy as np

WRIST = 0
MIDDLE_MCP = 9   # base knuckle of the middle finger, used as the "hand size" reference


def landmarks_to_array(hand, w, h):
    """
    hand: list of 21 MediaPipe landmarks (each has .x .y .z)
    w, h: frame width and height in pixels
    returns: float32 array of shape (21, 3) in pixel-like units
    """
    return np.array(
        [[lm.x * w, lm.y * h, lm.z * w] for lm in hand],
        dtype=np.float32,
    )


def normalize_points(points, use_z=False):
    """
    points: (21, 3) array
    returns: flat 1D feature vector, length 42 (use_z=False) or 63 (use_z=True)
    """
    pts = points - points[WRIST]                    # 1. translate: wrist -> origin
                                                    #    (broadcasting: (21,3) - (3,))

    scale = np.linalg.norm(pts[MIDDLE_MCP, :2])     # 2. hand size = 2D length wrist->landmark 9
    scale = max(scale, 1e-6)                        #    guard against divide-by-zero
    pts = pts / scale                               #    scale: size -> 1 unit

    if not use_z:
        pts = pts[:, :2]                            # keep only x, y columns

    return pts.flatten()                            # (21, 2) -> (42,)  or  (21, 3) -> (63,)


def normalize_landmarks(hand, w, h, use_z=False):
    """Convenience: MediaPipe landmark list -> feature vector."""
    return normalize_points(landmarks_to_array(hand, w, h), use_z)