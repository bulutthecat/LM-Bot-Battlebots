"""Observation encoding.

The old version of this project fed the network a flat list of absolute bot
and bullet coordinates, padded with -1.0.  That has three fatal problems:
-1.0 is a *legal* normalised coordinate (the top-left corner), the list order
is arbitrary and changes every frame so stacking two frames tells you nothing
about which bullet moved where, and bullet *velocity* was thrown away entirely
even though ``Bullet.getXSpeed()`` hands it to you for free.  A bot that
cannot tell an incoming bullet from an outgoing one cannot dodge.

This encoding is egocentric and uses only information the Java arena actually
passes to ``Bot.getMove()``:

* ``BotInfo``  -> x, y, isDead, getLastMove
* ``Bullet``   -> x, y, xSpeed, ySpeed
* ``shotOK``   -> whether a bullet slot is free
* plus whatever the bot remembers frame to frame (its own last action and how
  long since it fired).

Layout (101 floats).  ``FeatureLayout`` below is the single source of truth;
``ClankerBot.java`` mirrors it index for index and ``tools/parity_check.py``
proves the two agree.
"""

from __future__ import annotations

import numpy as np

from . import constants as C

# --- tunable scales (mirrored in Java) -----------------------------------
POS_SCALE_X = 487.0
POS_SCALE_Y = 332.0
ROOM_SCALE = 200.0
REL_SCALE = 500.0
DIST_SCALE = 700.0
BULLET_REL_SCALE = 300.0
THREAT_HORIZON = 40.0     # frames; for the "incoming bullet" features
ESCAPE_HORIZON = 25.0     # frames; for the per-move danger features
# A bot moves 3px a frame and its hitbox is 13px across, so a single step
# sideways does not clear an incoming bullet -- it takes five.  The escape
# features therefore score where a bot would be after committing to a
# direction for a few frames, not where one step would put it.
ESCAPE_LOOKAHEAD = 5.0
THREAT_WIDTH = C.DIAMETER  # perpendicular window for "this bullet concerns me"
SHOT_CLOCK = 60.0

NUM_OPPONENT_SLOTS = 4
NUM_TOMB_SLOTS = 3
NUM_THREAT_SLOTS = 2

OFF_SELF = 0                                    # 10
OFF_PREV_ACTION = OFF_SELF + 10                 # 9
OFF_DIR_THREAT = OFF_PREV_ACTION + C.NUM_ACTIONS   # 4
OFF_THREATS = OFF_DIR_THREAT + 4                # 2 * 6
OFF_ESCAPE = OFF_THREATS + NUM_THREAT_SLOTS * 6    # 5
OFF_OPPONENTS = OFF_ESCAPE + 5                  # 4 * 9
OFF_FIRELINES = OFF_OPPONENTS + NUM_OPPONENT_SLOTS * 9   # 4 * 4
OFF_TOMBS = OFF_FIRELINES + 16                  # 3 * 3
OBS_DIM = OFF_TOMBS + NUM_TOMB_SLOTS * 3

assert OBS_DIM == 101, OBS_DIM

# Last-move -> unit direction, indexed by action.
_LM_DX = np.array([0, 0, -1, 1, 0, 0, -1, 1, 0], np.float32)
_LM_DY = np.array([-1, 1, 0, 0, -1, 1, 0, 0, 0], np.float32)

# Candidate moves used by the escape-danger block, in feature order.
_CAND_ACTIONS = (C.STAY, C.UP, C.DOWN, C.LEFT, C.RIGHT)


def _clip01(a):
    return np.clip(a, 0.0, 1.0)


def build_observations(x, y, dead, last_move, bx, by, bvx, bvy, bactive,
                       shot_ok, prev_action, frames_since_shot):
    """Encode every bot's view of every round.

    All inputs are ``(batch, bot)`` except the bullet arrays which are
    ``(batch, bot, slot)``.  Returns ``(batch, bot, OBS_DIM)`` float32.
    """
    B, N = x.shape
    K = bactive.shape[2]
    NK = N * K
    alive = ~dead

    # Everything below runs in float64 because the Java side runs in double,
    # and single precision is not enough to order two opponents that happen to
    # sit at almost the same distance: the two sides would then pick different
    # bots for the same feature slot.  The observation itself is float32, same
    # as the float[] the bot feeds its network.
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    bx = np.asarray(bx, np.float64)
    by = np.asarray(by, np.float64)
    bvx = np.asarray(bvx, np.float64)
    bvy = np.asarray(bvy, np.float64)

    cx = x + C.RADIUS
    cy = y + C.RADIUS
    obs = np.zeros((B, N, OBS_DIM), np.float32)

    # ---------------------------------------------------------------- self
    obs[:, :, 0] = (cx - 500.0) / POS_SCALE_X
    obs[:, :, 1] = (cy - 355.0) / POS_SCALE_Y
    obs[:, :, 2] = _clip01((cx - C.MIN_CX) / ROOM_SCALE)
    obs[:, :, 3] = _clip01((C.MAX_CX - cx) / ROOM_SCALE)
    obs[:, :, 4] = _clip01((cy - C.MIN_CY) / ROOM_SCALE)
    obs[:, :, 5] = _clip01((C.MAX_CY - cy) / ROOM_SCALE)
    obs[:, :, 6] = shot_ok.astype(np.float32)
    obs[:, :, 7] = _clip01(frames_since_shot / SHOT_CLOCK)

    n_live = alive.sum(1, keepdims=True) - alive          # opponents only
    n_dead = dead.sum(1, keepdims=True) - dead
    obs[:, :, 8] = n_live / float(N - 1)
    obs[:, :, 9] = n_dead / float(N - 1)

    # -------------------------------------------------------- previous move
    valid_prev = (prev_action >= 0) & (prev_action < C.NUM_ACTIONS)
    pa = np.where(valid_prev, prev_action, 0)
    onehot = np.zeros((B, N, C.NUM_ACTIONS), np.float32)
    np.put_along_axis(onehot, pa[:, :, None], 1.0, axis=2)
    obs[:, :, OFF_PREV_ACTION:OFF_PREV_ACTION + C.NUM_ACTIONS] = onehot * valid_prev[:, :, None]

    # ------------------------------------------------------------- bullets
    fbx = bx.reshape(B, 1, NK)
    fby = by.reshape(B, 1, NK)
    fvx = bvx.reshape(B, 1, NK)
    fvy = bvy.reshape(B, 1, NK)
    fact = bactive.reshape(B, 1, NK)

    horiz = fvx != 0.0
    sgn_x = np.sign(fvx)
    sgn_y = np.sign(fvy)

    ocx = cx[:, :, None]
    ocy = cy[:, :, None]
    perp = np.where(horiz, fby - ocy, fbx - ocx)
    along = np.where(horiz, (ocx - fbx) * sgn_x, (ocy - fby) * sgn_y)
    # A bullet the bot fired itself always has along < 0 (bullets outrun bots),
    # which is why no ownership information is needed here -- and why none is
    # available in Java.
    threat = fact & (along > 0.0) & (np.abs(perp) < THREAT_WIDTH)
    ttl = along / C.BULLET_SPEED
    imminence = np.where(threat, 1.0 - _clip01(ttl / THREAT_HORIZON), 0.0)

    dir_idx = np.where(horiz, np.where(sgn_x < 0, 2, 3), np.where(sgn_y < 0, 0, 1))
    for d in range(4):
        obs[:, :, OFF_DIR_THREAT + d] = np.max(
            np.where(dir_idx == d, imminence, 0.0), axis=2)

    # Two most imminent incoming bullets, described in full.
    ranked = np.where(threat, ttl, np.inf)
    order = np.argsort(ranked, axis=2, kind='stable')[:, :, :NUM_THREAT_SLOTS]
    for s in range(order.shape[2]):
        idx = order[:, :, s:s + 1]
        present = np.take_along_axis(threat, idx, 2)[:, :, 0]
        f = OFF_THREATS + s * 6
        rel_x = np.take_along_axis(fbx - ocx, idx, 2)[:, :, 0]
        rel_y = np.take_along_axis(fby - ocy, idx, 2)[:, :, 0]
        obs[:, :, f + 0] = np.clip(rel_x / BULLET_REL_SCALE, -1, 1) * present
        obs[:, :, f + 1] = np.clip(rel_y / BULLET_REL_SCALE, -1, 1) * present
        obs[:, :, f + 2] = np.take_along_axis(imminence, idx, 2)[:, :, 0]
        obs[:, :, f + 3] = np.clip(
            np.take_along_axis(perp, idx, 2)[:, :, 0] / THREAT_WIDTH, -1, 1) * present
        obs[:, :, f + 4] = np.take_along_axis(
            np.broadcast_to(sgn_x, perp.shape), idx, 2)[:, :, 0] * present
        obs[:, :, f + 5] = np.take_along_axis(
            np.broadcast_to(sgn_y, perp.shape), idx, 2)[:, :, 0] * present

    # ------------------------------------------- pairwise bot relationships
    ojx = cx[:, None, :]
    ojy = cy[:, None, :]
    rel_x = ojx - cx[:, :, None]                      # (B, obs, other)
    rel_y = ojy - cy[:, :, None]
    dist = np.sqrt(rel_x * rel_x + rel_y * rel_y)
    not_self = ~np.eye(N, dtype=bool)[None, :, :]
    is_live = not_self & alive[:, None, :]
    is_tomb = not_self & dead[:, None, :]

    # Blocked-move test, identical to the arena's collision rule.
    blocked = np.zeros((B, N, 5), bool)
    cand_cx = np.empty((B, N, 5), np.float64)
    cand_cy = np.empty((B, N, 5), np.float64)
    for s, act in enumerate(_CAND_ACTIONS):
        nx = cx + C.MOVE_DX[act]
        ny = cy + C.MOVE_DY[act]
        d2 = (nx[:, :, None] - ojx) ** 2 + (ny[:, :, None] - ojy) ** 2
        hitwall = ((nx < C.MIN_CX) | (nx > C.MAX_CX) |
                   (ny < C.MIN_CY) | (ny > C.MAX_CY))
        coll = (np.where(not_self, d2, np.inf) < C.DIAMETER ** 2).any(2)
        stuck = coll | hitwall
        blocked[:, :, s] = stuck & (act != C.STAY)
        fx = cx + C.MOVE_DX[act] * ESCAPE_LOOKAHEAD
        fy = cy + C.MOVE_DY[act] * ESCAPE_LOOKAHEAD
        cand_cx[:, :, s] = np.where(coll, cx, np.clip(fx, C.MIN_CX, C.MAX_CX))
        cand_cy[:, :, s] = np.where(coll, cy, np.clip(fy, C.MIN_CY, C.MAX_CY))

    # --------------------------------------------------- escape danger map
    for s in range(5):
        pcx = cand_cx[:, :, s, None]
        pcy = cand_cy[:, :, s, None]
        p = np.where(horiz, fby - pcy, fbx - pcx)
        a = np.where(horiz, (pcx - fbx) * sgn_x, (pcy - fby) * sgn_y)
        thr = fact & (a > 0.0) & (np.abs(p) < C.RADIUS)
        imm = np.where(thr, 1.0 - _clip01(a / C.BULLET_SPEED / ESCAPE_HORIZON), 0.0)
        obs[:, :, OFF_ESCAPE + s] = imm.max(2)

    # ----------------------------------------------------------- opponents
    live_dist = np.where(is_live, dist, np.inf)
    # Fields smaller than the number of slots are legal; the spare slots stay zero.
    live_order = np.argsort(live_dist, axis=2, kind='stable')[:, :, :NUM_OPPONENT_SLOTS]
    lm_dx = _LM_DX[last_move][:, None, :]
    lm_dy = _LM_DY[last_move][:, None, :]
    fired = ((last_move >= C.FIREUP) & (last_move <= C.FIRERIGHT))[:, None, :]
    aim = fired & (
        ((lm_dx < 0) & (rel_x > 0) & (np.abs(rel_y) < C.RADIUS)) |
        ((lm_dx > 0) & (rel_x < 0) & (np.abs(rel_y) < C.RADIUS)) |
        ((lm_dy < 0) & (rel_y > 0) & (np.abs(rel_x) < C.RADIUS)) |
        ((lm_dy > 0) & (rel_y < 0) & (np.abs(rel_x) < C.RADIUS))
    )
    for s in range(live_order.shape[2]):
        idx = live_order[:, :, s:s + 1]
        present = np.take_along_axis(is_live, idx, 2)[:, :, 0].astype(np.float32)
        f = OFF_OPPONENTS + s * 9
        obs[:, :, f + 0] = np.clip(np.take_along_axis(rel_x, idx, 2)[:, :, 0] / REL_SCALE, -1, 1) * present
        obs[:, :, f + 1] = np.clip(np.take_along_axis(rel_y, idx, 2)[:, :, 0] / REL_SCALE, -1, 1) * present
        d = np.take_along_axis(dist, idx, 2)[:, :, 0]
        obs[:, :, f + 2] = (1.0 - _clip01(d / DIST_SCALE)) * present
        obs[:, :, f + 3] = (np.abs(np.take_along_axis(rel_y, idx, 2)[:, :, 0]) < C.RADIUS) * present
        obs[:, :, f + 4] = (np.abs(np.take_along_axis(rel_x, idx, 2)[:, :, 0]) < C.RADIUS) * present
        obs[:, :, f + 5] = np.take_along_axis(np.broadcast_to(lm_dx, dist.shape), idx, 2)[:, :, 0] * present
        obs[:, :, f + 6] = np.take_along_axis(np.broadcast_to(lm_dy, dist.shape), idx, 2)[:, :, 0] * present
        obs[:, :, f + 7] = np.take_along_axis(aim, idx, 2)[:, :, 0] * present
        obs[:, :, f + 8] = present

    # ---------------------------------------------------------- fire lines
    # A bullet is stopped by the first bot centred within RADIUS of its path,
    # dead or alive.  So "can I score a hit this way" is really "is the first
    # thing in the way still breathing".
    wall_room = (
        cy - C.MIN_CY,            # UP
        C.MAX_CY - cy,            # DOWN
        cx - C.MIN_CX,            # LEFT
        C.MAX_CX - cx,            # RIGHT
    )
    for d in range(4):
        if d == 0:
            on_line, ahead = np.abs(rel_x) < C.RADIUS, -rel_y
        elif d == 1:
            on_line, ahead = np.abs(rel_x) < C.RADIUS, rel_y
        elif d == 2:
            on_line, ahead = np.abs(rel_y) < C.RADIUS, -rel_x
        else:
            on_line, ahead = np.abs(rel_y) < C.RADIUS, rel_x
        cand = not_self & on_line & (ahead > 0.0)
        blocker_dist = np.where(cand, ahead, np.inf)
        nearest = np.argmin(blocker_dist, axis=2)
        has_blocker = cand.any(2)
        near_alive = np.take_along_axis(alive[:, None, :].repeat(N, 1),
                                        nearest[:, :, None], 2)[:, :, 0]
        near_dist = np.take_along_axis(blocker_dist, nearest[:, :, None], 2)[:, :, 0]
        f = OFF_FIRELINES + d * 4
        obs[:, :, f + 0] = has_blocker & near_alive
        obs[:, :, f + 1] = np.where(has_blocker, 1.0 - _clip01(near_dist / DIST_SCALE), 0.0)
        obs[:, :, f + 2] = _clip01(wall_room[d] / DIST_SCALE)
        obs[:, :, f + 3] = blocked[:, :, 1 + d]

    # ---------------------------------------------------------- tombstones
    tomb_dist = np.where(is_tomb, dist, np.inf)
    tomb_order = np.argsort(tomb_dist, axis=2, kind='stable')[:, :, :NUM_TOMB_SLOTS]
    for s in range(tomb_order.shape[2]):
        idx = tomb_order[:, :, s:s + 1]
        present = np.take_along_axis(is_tomb, idx, 2)[:, :, 0].astype(np.float32)
        f = OFF_TOMBS + s * 3
        obs[:, :, f + 0] = np.clip(np.take_along_axis(rel_x, idx, 2)[:, :, 0] / REL_SCALE, -1, 1) * present
        obs[:, :, f + 1] = np.clip(np.take_along_axis(rel_y, idx, 2)[:, :, 0] / REL_SCALE, -1, 1) * present
        d = np.take_along_axis(dist, idx, 2)[:, :, 0]
        obs[:, :, f + 2] = (1.0 - _clip01(d / DIST_SCALE)) * present

    return obs


class Memory:
    """The little bit of per-bot state the encoder needs between frames."""

    def __init__(self, batch: int, num_bots: int):
        self.prev_action = np.full((batch, num_bots), -1, np.int64)
        self.frames_since_shot = np.full((batch, num_bots), SHOT_CLOCK, np.float32)

    def reset(self, mask: np.ndarray) -> None:
        self.prev_action[mask] = -1
        self.frames_since_shot[mask] = SHOT_CLOCK

    def update(self, actions: np.ndarray) -> None:
        fired = (actions >= C.FIREUP) & (actions <= C.FIRERIGHT)
        self.frames_since_shot = np.where(
            fired, 0.0, np.minimum(self.frames_since_shot + 1.0, SHOT_CLOCK))
        self.prev_action = actions.copy()
