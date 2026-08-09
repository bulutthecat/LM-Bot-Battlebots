"""Fidelity tests for the arena port.

Each test pins down one mechanic that the agent can actually feel, and that
the previous Python re-implementation of this arena got wrong.
"""

import numpy as np
import pytest

from battlebots import constants as C
from battlebots.arena import BatchedArena


def make(n=2, batch=1):
    a = BatchedArena(batch_size=batch, num_bots=n, max_steps=10_000,
                     rng=np.random.default_rng(0))
    a.dead[:] = False
    a.bactive[:] = False
    a.x[:] = 500.0
    a.y[:] = 500.0
    return a


def stay(a):
    return np.full((a.B, a.N), C.STAY)


def test_bullet_speed_is_six():
    a = make()
    act = stay(a)
    act[0, 0] = C.FIRERIGHT
    a.step(act)
    # Spawn is x + 2R + 1, then the bullet immediately advances one step.
    assert a.bx[0, 0, 0] == pytest.approx(500.0 + C.DIAMETER + 1.0 + C.BULLET_SPEED)
    assert a.bvx[0, 0, 0] == C.BULLET_SPEED


def test_bullet_never_hits_its_owner():
    a = make(n=1)
    for direction in (C.FIREUP, C.FIREDOWN, C.FIRELEFT, C.FIRERIGHT):
        a.bactive[:] = False
        a.dead[:] = False
        act = stay(a)
        act[0, 0] = direction
        for _ in range(30):
            a.step(act)
            act[0, 0] = C.STAY
        assert not a.dead[0, 0]


def test_bullet_kills_and_credits_the_shooter():
    a = make(n=2)
    a.x[0, 1] = 700.0
    a.y[0, 1] = 500.0
    act = stay(a)
    act[0, 0] = C.FIRERIGHT
    a.step(act)
    act[0, 0] = C.STAY
    for _ in range(60):
        if a.dead[0, 1]:
            break
        a.step(act)
    assert a.dead[0, 1]
    assert a.kills[0, 0] == 1
    assert not a.dead[0, 0]


def test_a_bullet_slot_frees_only_when_the_bullet_is_gone():
    a = make(n=1)
    a.x[0, 0] = 0.0
    act = stay(a)
    act[0, 0] = C.FIRERIGHT
    for _ in range(4):
        a.step(act)          # burn all four slots
    assert a.bactive[0, 0].all()
    assert not a.shot_ok()[0, 0]
    # ~1000px of arena at 6px/frame before the first bullet leaves.
    for _ in range(200):
        a.step(stay(a))
    assert a.shot_ok()[0, 0]


def test_tombstones_block_bullets_and_movement():
    a = make(n=3)
    a.x[0] = [500.0, 600.0, 700.0]
    a.y[0] = [500.0, 500.0, 500.0]
    a.dead[0, 1] = True                  # a corpse between shooter and target
    act = stay(a)
    act[0, 0] = C.FIRERIGHT
    a.step(act)
    for _ in range(60):
        a.step(stay(a))
    assert not a.dead[0, 2], "the corpse should have eaten the bullet"

    # And it blocks movement: one step closes the gap to 27, the next would
    # bring it under DIAMETER so the arena refuses the move outright.
    a.x[0] = [500.0, 500.0 + C.DIAMETER + 4.0, 900.0]
    before = a.x[0, 0]
    act = stay(a)
    act[0, 0] = C.RIGHT
    for _ in range(5):
        a.step(act)
    assert a.x[0, 0] == pytest.approx(before + C.BOT_SPEED)
    assert a.x[0, 1] - a.x[0, 0] >= C.DIAMETER


def test_walls_clamp_instead_of_wrapping():
    a = make(n=1)
    a.x[0, 0] = 5.0
    a.y[0, 0] = 15.0
    act = stay(a)
    act[0, 0] = C.LEFT
    for _ in range(10):
        a.step(act)
    assert a.x[0, 0] == pytest.approx(C.MIN_X)
    act[0, 0] = C.UP
    for _ in range(10):
        a.step(act)
    assert a.y[0, 0] == pytest.approx(C.MIN_Y)


def test_bots_cannot_walk_through_each_other():
    a = make(n=2)
    a.x[0] = [500.0, 500.0 + C.DIAMETER + 2.0]
    a.y[0] = [500.0, 500.0]
    act = stay(a)
    act[0, 0] = C.RIGHT
    a.step(act)
    a.step(act)
    gap = a.x[0, 1] - a.x[0, 0]
    assert gap >= C.DIAMETER


def test_last_bot_standing_is_paid_for_the_whole_round():
    a = make(n=2)
    a.x[0] = [500.0, 700.0]
    a.max_steps = 2700
    act = stay(a)
    act[0, 0] = C.FIRERIGHT
    total = np.zeros(2, np.float32)
    r, _, over = a.step(act)
    total += r[0]
    while not over[0]:
        r, _, over = a.step(stay(a))
        total += r[0]
    # 5 for the kill plus the full 90s * 0.1 of survival points.
    assert total[0] == pytest.approx(C.KILL_SCORE + C.TIME_LIMIT * C.POINTS_PER_SECOND,
                                     abs=0.05)


def test_lowest_indexed_bot_consumes_the_bullet():
    """Two overlapping targets: the lower index eats it, exactly like Java."""
    a = make(n=3)
    a.x[0] = [500.0, 700.0, 700.0]
    a.y[0] = [500.0, 500.0, 500.0 + 5.0]
    act = stay(a)
    act[0, 0] = C.FIRERIGHT
    a.step(act)
    for _ in range(60):
        a.step(stay(a))
        if a.dead[0].any():
            break
    assert a.dead[0, 1] and not a.dead[0, 2]


def test_round_ends_when_one_bot_remains():
    a = make(n=2)
    a.x[0] = [500.0, 700.0]
    act = stay(a)
    act[0, 0] = C.FIRERIGHT
    over = np.array([False])
    for _ in range(80):
        _, _, over = a.step(act)
        act[0, 0] = C.STAY
        if over[0]:
            break
    assert over[0]
    assert a.num_alive[0] == 1
