# LM-Bot-Battlebots

A reinforcement-learning entry for the ICS4U BattleBots arena. The policy is
trained in Python by self-play and then **compiled into a single Java file**,
`BattlebotsStarterKit-main/bots/ClankerBot.java`, which is the only thing that
ships to the arena. No server, no network, no threads, no downloads.

```
train.py ──► models/clanker.pt ──► export_java.py ──► bots/ClankerBot.java
                                                            │
                              tools/parity_check.py ────────┘  (proves the Java
                                                                plays identically)
```

## Does it work

One bot in the hot seat against a field of nine, 200 rounds per row, run to
the arena's 90 second limit and scored with the arena's own rule. `win` is the
fraction of rounds finished top of the scoreboard, where chance is 0.10.

| Field | Subject | Score | Kills | Survives | Wins |
| --- | --- | ---: | ---: | ---: | ---: |
| **9 RandBots** (what the arena fills slots with) | **policy** | **29.50** | **4.12** | **0.98** | **0.92** |
| | hand-written hunter | 14.44 | 2.30 | 0.24 | 0.33 |
| | random moves | 12.62 | 1.68 | 0.39 | 0.29 |
| **9 Drones** | **policy** | **25.24** | **3.29** | **0.97** | **0.91** |
| | hand-written hunter | 8.53 | 1.39 | 0.09 | 0.15 |
| | random moves | 7.97 | 0.96 | 0.26 | 0.11 |
| **9 aggressive hunters** | **policy** | **21.87** | **2.66** | **0.95** | **0.95** |
| | hand-written hunter | 6.04 | 1.02 | 0.07 | 0.12 |
| | random moves | 4.26 | 0.61 | 0.11 | 0.15 |
| **Mixed** (5 rand, 2 drone, 2 hunter) | **policy** | **26.05** | **3.44** | **0.98** | **0.88** |
| | hand-written hunter | 9.24 | 1.51 | 0.11 | 0.17 |
| | random moves | 8.93 | 1.20 | 0.25 | 0.17 |

Reproduce with `python evaluate.py`. The random-moves row is there because it
is a surprisingly high floor: RandBots burn their own CPU and most of them
overheat and freeze partway through a round, so simply being unpredictable and
still alive scores 12.6 against them. The bot has to clear that bar, not zero.

These numbers are if anything conservative. The arena also awards
`EFFICIENCY_BONUS * (PROCESSOR_LIMIT - thinkTime)`, worth about +2 to this bot
and about 0 to a RandBot that overheated; the simulator does not model it.

The checkpoint behind these numbers is 41.7M agent-steps (673 PPO iterations),
about an hour on four CPU cores.

## Why it is built this way

The arena is not a neutral referee for a machine-learning bot. It imposes
rules that decide the architecture:

* **`PROCESSOR_LIMIT` is 2 seconds of CPU per bot per round.** A round is
  90 seconds at 30 fps, so the budget is about **740 microseconds per frame**
  for everything a bot does: `getMove`, `getTeamName`, and `draw`. Go over and
  the arena *overheats* you — your bot freezes in place, alive and shootable,
  for the rest of the round. Anything that talks to another process per frame
  is disqualified by arithmetic before the match starts.
* **One class, one file, no inner classes, no threads, no timers.**
* **The bot is given less than you would assume.** It gets its own position,
  a boolean for whether a bullet slot is free, arrays of live and dead bots,
  and every bullet in play. It does *not* get the clock, its own ammunition
  count, its opponents' ammunition, or bullet ownership.

So the network — 101 inputs, two hidden layers of 96, 9 outputs, about 20k
weights — is stored as base64 inside the bot class and evaluated in a plain
`float[]` loop. Measured on a worst-case board (full field, every bullet slot
in play), that is **6.7 µs per frame, or 0.9% of the CPU limit for a whole
round**. `tools/parity_check.py` prints this number every time it runs.

The bot **samples** its action from the network's distribution rather than
taking the highest-scoring one. This is a competitive game: a bot whose next
move is a pure function of the board is a bot the field can be tuned against,
and the policy was trained and scored as a distribution in the first place.
It is also worth slightly more points on three of the four fields above, and
it was worth a great deal more earlier in training, when the greedy policy
collapsed to standing still 61% of the time.

## The Python side

| File | What it is |
| --- | --- |
| `battlebots/constants.py` | Every number lifted from the Java arena |
| `battlebots/arena.py` | The arena's mechanics, vectorised over many rounds at once |
| `battlebots/features.py` | The 101-feature observation encoding |
| `battlebots/opponents.py` | Ports of `RandBot` and `Drone`, plus a hand-written hunter |
| `battlebots/policy.py` | Actor-critic network |
| `battlebots/runner.py` | Decides who controls each of the ten slots each round |
| `train.py` | Self-play PPO |
| `evaluate.py` | Scores a checkpoint against several fields |
| `watch.py` | Watches a round play out in the terminal |
| `export_java.py` | Bakes a checkpoint into `ClankerBot.java` |
| `tools/parity_check.py` | Replays captured states through the real Java class |

### Fidelity of the simulator

The agent is trained against a re-implementation of `BattleBotArena`, so the
re-implementation has to be right. `tests/test_arena.py` pins down the parts
that matter:

* bullets travel at **6** px/frame, and a newly fired bullet moves on the
  frame it is created;
* a bot has four bullet **slots**, not four rounds of ammunition — a slot is
  tied up until its bullet leaves the arena or hits something, so a shot
  across the arena costs a slot for ~167 frames;
* **dead bots stay on the field** as tombstones that block movement and
  absorb bullets, so the first thing on your firing line is often a corpse;
* a bullet never hits its owner, and it is consumed by the **lowest-indexed**
  bot it overlaps;
* bots are processed in index order, so a bot can be blocked by a neighbour
  that already moved this frame;
* the last bot standing is paid survival points for the **whole** round, which
  is why finishing the field off early is worth about as much as two kills.

RandBot is ported including two details that change how a match plays out.
Its re-roll interval is 30 frames, not the 30-90 the source looks like
(`30+(int)Math.random()*60` parses as `30 + 0*60`). And it deliberately burns
CPU: roughly seven in ten RandBots overheat partway through a round and spend
the rest of it frozen in place as live, shootable obstacles.

### What the bot sees

`features.py` builds an egocentric vector out of the information the arena
actually hands over:

| Block | Size | Contents |
| --- | --- | --- |
| Self | 10 | position, room on each side, `shotOK`, frames since firing, head counts |
| Previous action | 9 | one-hot of what it played last frame |
| Incoming fire | 4 + 12 | per-direction threat level, then the two most imminent bullets in full |
| Escape map | 5 | how dangerous stay/up/down/left/right are five frames from now |
| Opponents | 36 | four nearest: relative vector, axis alignment, their last move, whether they are shooting at me |
| Firing lines | 16 | per direction: is the first thing in the way alive, how far, wall distance, is the move blocked |
| Tombstones | 9 | three nearest corpses |

Bullet **velocity** is the important one. `Bullet.getXSpeed()` is right there
in the API, and without it a bullet leaving you looks exactly like a bullet
arriving. It is also what makes ownership information unnecessary: a bot's own
bullet is always receding, because bullets are twice as fast as bots.

### Training

Self-play PPO. The reward is the arena's own scoring rule and nothing else —
5 points a kill, 0.1 points per second alive, and the full round's survival
points for being the last one standing. No shaping, no hand-written notion of
"good play".

Each round independently draws who sits in its ten slots:

* **tournament** — one learner against nine stock arena bots, which is what
  `BattleBotArena.fullReset()` actually builds;
* **self-play** — all ten slots are the current policy;
* **league** — a mix of the current policy, frozen snapshots of older
  policies, and stock bots.

Training on only the first gives a bot that beats RandBots and loses to
anything that aims; training on only the second gives a bot tuned for
opponents it will never meet.

## Running it

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt

./venv/bin/python -m pytest tests/ -q          # arena + encoder tests
./venv/bin/python train.py --minutes 60        # or --steps N
./venv/bin/python evaluate.py                  # score it against several fields
./venv/bin/python watch.py                     # watch a round in the terminal
./venv/bin/python export_java.py               # regenerate ClankerBot.java
./venv/bin/python tools/parity_check.py        # prove the Java matches, and time it
```

Training runs on CPU and needs no GPU. `--resume models/clanker.pt` continues
an existing checkpoint; `--help` lists the PPO knobs.

To play a match, compile and run the starter kit as usual:

```bash
cd BattlebotsStarterKit-main
javac -d build arena/*.java bots/*.java
java -cp build:. arena.BattleBotArena
```

`ClankerBot` is already wired into `fullReset()`, and the remaining slots fill
with stock arena bots.

## The parity check

Porting a 101-feature encoder from numpy to Java is exactly the kind of thing
that ends up 95% right and quietly loses matches. `tools/parity_check.py`
captures thousands of real game states, records what Python computes for each,
then compiles the starter kit together with `tools/java/ParityHarness.java` and
replays the same states through the real `ClankerBot`, comparing **every
feature** and the final action. Both sides do their arithmetic in double
precision, which matters more than it sounds: in single precision two
opponents can land at the same distance and the two implementations then
disagree about which one fills a feature slot.

On the shipped bot, over 20,000 captured states:

```
max_feature_diff 0.0
max_logit_diff 5.7e-06
preferred_action_mismatches 0
cpu 6.9 us/frame, 0.019 s per 2700-frame round, 0.9% of the 2.0 s limit
```

The feature vectors are bit-identical and the network outputs agree to within
float rounding, so the Java bot is the trained policy rather than an
approximation of it. The same harness times `getMove` on a worst-case board,
which is where that last line comes from.

## What changed from the previous version

The original entry trained a PPO agent with Stable-Baselines3 and served it to
Java over HTTP from a Flask process that `ClankerBot` downloaded as a Windows
executable and launched at class-load time. That could not work in a graded
match, and the training had drifted from the game it was training for:

* **The transport could not meet the CPU limit.** `getMove` is timed with
  `System.nanoTime()` around the call, so the HTTP round trip counted against
  the bot. At 2700 frames a round, even 1 ms per request is 2.7 seconds
  against a 2 second budget — the bot overheats and freezes every round. It
  also spawned a process and a shutdown-hook thread, which the arena's rules
  forbid outright.
* **The simulator disagreed with the arena.** Bullets moved at 5 instead of 6.
  Ammunition was modelled as a count that refilled when a bullet expired,
  rather than as occupied bullet slots. Dead bots vanished instead of becoming
  tombstones. `RandBot`'s re-roll interval and its CPU-burning overheat
  behaviour were both missed.
* **The observation could not express the game.** Bot and bullet lists were
  absolute coordinates in arbitrary order, padded with `-1.0` — which is a
  legal normalised coordinate, the top-left corner. Bullet velocity was
  dropped, so incoming and outgoing bullets were indistinguishable; the
  two-frame stack that was supposed to recover it could not, because the list
  order changed every frame. Opponent `getLastMove()` and the dead-bot array
  went unused.
* **The bridge disagreed with the training environment on top of that.**
  `agent_ammo` was sent as 4-or-0 where training used a graded 0-4, and every
  opponent's ammunition was reported as full because Java cannot see it.
* The arena runs 10 bots; the model was trained for up to 16 and evaluated
  with 16.

Nothing from that pipeline survives. `webserver.py`, `botv2.py`, the
hyperparameter sweep script and the old TensorBoard logs are gone, and
`ClankerBot.java` is now a self-contained bot with the policy inside it.
