"""Groups of strains and the outcome labels, for the OSS (coop/sim/oss_id.py).

groups(z, f, dist):         strains within dist of each other (single linkage) form a group; (shares, means)
same_groups(a, b, move):    whether two groupings match (the OSS's settled test)
classify(shares, means, z_max): the outcome label of a grouping
"""

import jax.numpy as jnp
import numpy as np

GROUP_DIST = 10.0          # strains within this many sigma of each other (single linkage) form a group
SETTLE_SHARE = 0.01        # settled test: no group share changed by more than this ...
SETTLE_MOVE = 0.25         #   ... and no group mean moved more than this many sigma
MIN_SHARE = 0.01           # classification: smaller groups are ignored
LEAN_TOL = 0.1             # classification: |x1 - x2| / (x1 + x2) below this is near the diagonal
LEVEL_TOL = 0.01           # classification: totals x1 + x2 further apart than this are different levels;
                           #   a total below it is no investment, both goods within it of z_max maximum


def group_labels(z, alive, dist):
    """Each strain's group: the lowest index linked to it by a chain of strains within dist of each other."""
    linked = (jnp.linalg.norm(z[:, None] - z[None], axis=-1) <= dist) & alive[:, None] & alive[None, :]
    for _ in range((len(z) - 1).bit_length()):           # each squaring doubles the chain length covered
        linked = linked | (linked.astype(jnp.float32) @ linked.astype(jnp.float32) > 0)
    return jnp.argmax(linked, axis=1)


def groups(z, f, dist):
    """(shares, frequency-weighted means) of the groups of the strains with f > 0."""
    z, f = np.asarray(z, float), np.asarray(f, float)
    alive = f > 0
    labels = np.asarray(group_labels(jnp.asarray(z), jnp.asarray(alive), dist))
    roots = [k for k in range(len(f)) if alive[k] and labels[k] == k]
    shares = np.array([f[labels == k].sum() for k in roots])
    means = np.array([f[labels == k] @ z[labels == k] for k in roots]).reshape(-1, 2) / shares[:, None]
    return shares, means


def same_groups(a, b, move):
    """Same number of groups, each matched to the nearest one in the other within move and SETTLE_SHARE."""
    (sa, ma), (sb, mb) = a, b
    if len(sa) != len(sb):
        return False
    d = np.linalg.norm(ma[:, None] - mb[None], axis=-1)
    nearest = d.argmin(axis=1)
    return bool(np.all(d.min(axis=1) <= move) and np.all(np.abs(sa - sb[nearest]) <= SETTLE_SHARE))


def middle_name(middle, z_max):
    """Name of a diagonal group by where it sits."""
    if middle.sum() < LEVEL_TOL:
        return "no investment"
    if np.all(middle >= z_max - LEVEL_TOL):
        return "maximum investment"
    return "generalists"


def classify(shares, means, z_max):
    keep = shares >= MIN_SHARE
    means = means[keep]
    total = means.sum(axis=1)
    lean = (means[:, 0] - means[:, 1]) / np.maximum(total, 1e-12)
    diagonal = (np.abs(lean) < LEAN_TOL) | (total < LEVEL_TOL)
    if np.all(total < LEVEL_TOL):
        return "no investment"
    if np.all(means >= z_max - LEVEL_TOL):
        return "maximum investment"
    if np.any(~diagonal & (lean > 0)) and np.any(~diagonal & (lean < 0)):
        if not diagonal.any():
            return "division of labour"
        if diagonal.sum() > 1:
            return "other"
        return "division of labour + " + middle_name(means[diagonal][0], z_max)
    if len(means) == 1:
        return "generalists" if diagonal[0] else "one good"
    if not diagonal.any():
        return "one good"
    if diagonal.sum() == 1 and not diagonal.all():         # groups leaning to one good, one diagonal group
        return "one good + " + middle_name(means[diagonal][0], z_max)
    if diagonal.all() and np.ptp(total) > LEVEL_TOL:
        return "investors + free riders"
    return "other"
