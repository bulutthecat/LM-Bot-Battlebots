"""Tests for the observation encoder.

These pin the meaning of the feature slots.  If a slot silently changes
meaning the network keeps running and just plays worse, so the encoding is
worth testing more carefully than most code.
"""

import numpy as np
import pytest

from battlebots import constants as C
from battlebots import features as F


def board(*centres, dead=()):
    """A board holding exactly the bots given, bot 0 being the observer.

    Every test builds the smallest field it needs; there is no notion of an
    "absent" bot in the encoding, so parking spares off-screen would show up
    as very distant opponents.
    """
    n = len(centres)
    s = blank(n)
    for i, (cx, cy) in enumerate(centres):
        place(s, i, cx, cy)
    for i in dead:
        s["dead"][0, i] = True
    return s


def blank(n):
    """``n`` bots stacked at the origin with no bullets in play."""
    return {
        "x": np.zeros((1, n), np.float32),
        "y": np.zeros((1, n), np.float32),
        "dead": np.zeros((1, n), bool),
        "last_move": np.full((1, n), C.STAY, np.int64),
        "bx": np.zeros((1, n, 4), np.float32),
        "by": np.zeros((1, n, 4), np.float32),
        "bvx": np.zeros((1, n, 4), np.float32),
        "bvy": np.zeros((1, n, 4), np.float32),
        "bactive": np.zeros((1, n, 4), bool),
        "shot_ok": np.ones((1, n), bool),
        "prev_action": np.full((1, n), -1, np.int64),
        "frames_since_shot": np.full((1, n), F.SHOT_CLOCK, np.float32),
    }


def encode(state):
    return F.build_observations(**state)


def place(state, i, cx, cy):
    state["x"][0, i] = cx - C.RADIUS
    state["y"][0, i] = cy - C.RADIUS


def bullet(state, owner, slot, bx, by, vx, vy):
    state["bx"][0, owner, slot] = bx
    state["by"][0, owner, slot] = by
    state["bvx"][0, owner, slot] = vx
    state["bvy"][0, owner, slot] = vy
    state["bactive"][0, owner, slot] = True


def test_dimensions_and_range():
    rng = np.random.default_rng(0)
    centres = [(rng.uniform(C.MIN_CX, C.MAX_CX), rng.uniform(C.MIN_CY, C.MAX_CY))
               for _ in range(C.NUM_BOTS)]
    s = board(*centres, dead=(7, 8))
    bullet(s, 1, 0, 400.0, 400.0, C.BULLET_SPEED, 0.0)
    bullet(s, 2, 1, 500.0, 90.0, 0.0, -C.BULLET_SPEED)
    obs = encode(s)
    assert obs.shape == (1, C.NUM_BOTS, F.OBS_DIM)
    assert np.isfinite(obs).all()
    assert obs.min() >= -1.0 and obs.max() <= 1.0


def test_incoming_bullet_registers_and_outgoing_does_not():
    s = board((500, 400), (900, 90))
    bullet(s, 1, 0, 400.0, 400.0, C.BULLET_SPEED, 0.0)   # coming from the left
    obs = encode(s)[0, 0]
    assert obs[F.OFF_DIR_THREAT + 3] > 0.5, "a bullet travelling right at me"
    assert obs[F.OFF_DIR_THREAT + 2] == 0.0
    assert obs[F.OFF_THREATS + 2] > 0.5

    s = board((500, 400), (900, 90))
    bullet(s, 1, 0, 400.0, 400.0, -C.BULLET_SPEED, 0.0)  # heading away
    obs = encode(s)[0, 0]
    assert obs[F.OFF_DIR_THREAT:F.OFF_DIR_THREAT + 4].max() == 0.0
    assert obs[F.OFF_THREATS:F.OFF_THREATS + 12].max() == 0.0


def test_own_bullets_are_never_seen_as_threats():
    """The arena gives no ownership information, so this has to fall out of
    the geometry: a bot's own bullet always leaves faster than it can follow."""
    s = board((500, 400), (900, 90))
    for action, (dx, dy) in zip(
            (C.FIREUP, C.FIREDOWN, C.FIRELEFT, C.FIRERIGHT),
            ((0, -1), (0, 1), (-1, 0), (1, 0))):
        s["bactive"][:] = False
        bx = 500 + dx * (C.RADIUS + 1) + dx * C.BULLET_SPEED
        by = 400 + dy * (C.RADIUS + 1) + dy * C.BULLET_SPEED
        bullet(s, 0, 0, bx, by, dx * C.BULLET_SPEED, dy * C.BULLET_SPEED)
        obs = encode(s)[0, 0]
        assert obs[F.OFF_DIR_THREAT:F.OFF_DIR_THREAT + 4].max() == 0.0, action


def test_escape_map_prefers_stepping_off_the_line():
    s = board((500, 400), (900, 90))
    bullet(s, 1, 0, 450.0, 400.0, C.BULLET_SPEED, 0.0)
    obs = encode(s)[0, 0]
    stay, up, down, left, right = obs[F.OFF_ESCAPE:F.OFF_ESCAPE + 5]
    assert stay > 0.0, "standing still leaves it on the bullet's line"
    assert up == 0.0 and down == 0.0, "sidestepping clears the line"
    assert left > 0.0 and right > 0.0, "moving along the line does not clear it"
    assert right < left, "backing away buys more time than closing"


def test_fire_line_sees_a_target_and_a_corpse_blocking_it():
    s = board((500, 400), (700, 400))           # live, lined up to the right
    obs = encode(s)[0, 0]
    right = F.OFF_FIRELINES + 3 * 4
    assert obs[right] == 1.0, "a live bot straight ahead is a hit"
    assert obs[right + 1] > 0.0

    s = board((500, 400), (700, 400), (600, 400), dead=(2,))   # corpse between
    obs = encode(s)[0, 0]
    assert obs[right] == 0.0, "the corpse eats the bullet, so it is not a hit"


def test_fire_line_ignores_a_bot_that_is_off_the_line():
    s = board((500, 400), (700, 400 + C.RADIUS + 1))   # outside the bullet
    obs = encode(s)[0, 0]
    assert obs[F.OFF_FIRELINES + 3 * 4] == 0.0


def test_blocked_move_matches_the_arena_collision_rule():
    s = board((500, 400), (500 + C.DIAMETER + 1, 400))  # one step would overlap
    obs = encode(s)[0, 0]
    assert obs[F.OFF_FIRELINES + 3 * 4 + 3] == 1.0, "right is blocked"
    assert obs[F.OFF_FIRELINES + 2 * 4 + 3] == 0.0, "left is clear"


def test_opponents_are_sorted_nearest_first():
    s = board((500, 400), (900, 400), (600, 400))
    obs = encode(s)[0, 0]
    first = obs[F.OFF_OPPONENTS:F.OFF_OPPONENTS + 9]
    second = obs[F.OFF_OPPONENTS + 9:F.OFF_OPPONENTS + 18]
    assert first[0] == pytest.approx(100.0 / F.REL_SCALE)
    assert second[0] == pytest.approx(400.0 / F.REL_SCALE)
    assert first[8] == 1.0 and second[8] == 1.0
    assert obs[F.OFF_OPPONENTS + 18 + 8] == 0.0, "third slot is empty"


def test_opponent_aim_flag():
    s = board((500, 400), (700, 400))
    s["last_move"][0, 1] = C.FIRELEFT           # to my right, shooting left
    obs = encode(s)[0, 0]
    assert obs[F.OFF_OPPONENTS + 7] == 1.0
    s["last_move"][0, 1] = C.FIRERIGHT          # shooting away
    obs = encode(s)[0, 0]
    assert obs[F.OFF_OPPONENTS + 7] == 0.0


def test_tombstones_are_reported_separately_from_opponents():
    s = board((500, 400), (560, 400), dead=(1,))
    obs = encode(s)[0, 0]
    assert obs[F.OFF_OPPONENTS + 8] == 0.0, "a corpse is not an opponent"
    assert obs[F.OFF_TOMBS + 0] == pytest.approx(60.0 / F.REL_SCALE)
    assert obs[F.OFF_TOMBS + 2] > 0.0


def test_previous_action_is_one_hot_and_empty_on_the_first_frame():
    s = board((500, 400), (900, 90))
    obs = encode(s)[0, 0]
    block = obs[F.OFF_PREV_ACTION:F.OFF_PREV_ACTION + C.NUM_ACTIONS]
    assert block.sum() == 0.0
    s["prev_action"][0, 0] = C.FIRELEFT
    obs = encode(s)[0, 0]
    block = obs[F.OFF_PREV_ACTION:F.OFF_PREV_ACTION + C.NUM_ACTIONS]
    assert block.sum() == 1.0 and block[C.FIRELEFT] == 1.0


def test_wall_room_saturates_in_open_space():
    s = board((C.MIN_CX, C.MIN_CY), (900, 600))
    obs = encode(s)[0, 0]
    assert obs[2] == 0.0 and obs[4] == 0.0, "hard against the top-left corner"
    assert obs[3] == 1.0 and obs[5] == 1.0
