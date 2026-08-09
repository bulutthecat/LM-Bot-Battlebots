"""Constants lifted verbatim from the Java starter kit.

Every value here has a counterpart in ``arena/BattleBotArena.java`` or
``bots/Bot.java``.  If the arena is ever re-tuned by the course instructor,
this is the only file that needs to change on the Python side (and the
mirrored block at the top of ``ClankerBot.java``).
"""

# --- arena geometry (BattleBotArena) -------------------------------------
LEFT_EDGE = 0.0
RIGHT_EDGE = 1000.0
TOP_EDGE = 10.0
BOTTOM_EDGE = 700.0

# --- bot geometry / kinematics -------------------------------------------
RADIUS = 13.0                 # Bot.RADIUS
DIAMETER = RADIUS * 2.0
BOT_SPEED = 3.0               # BattleBotArena.BOT_SPEED
BULLET_SPEED = 6.0            # BattleBotArena.BULLET_SPEED
NUM_BULLETS = 4               # bullet *slots* per bot, not "ammo"

# Legal top-left corner range enforced by the arena's wall clamp.
MIN_X = LEFT_EDGE
MAX_X = RIGHT_EDGE - DIAMETER          # 974
MIN_Y = TOP_EDGE
MAX_Y = BOTTOM_EDGE - DIAMETER         # 674

# Legal centre range (corner + RADIUS).
MIN_CX = MIN_X + RADIUS                # 13
MAX_CX = MAX_X + RADIUS                # 987
MIN_CY = MIN_Y + RADIUS                # 23
MAX_CY = MAX_Y + RADIUS                # 687

# --- match rules ----------------------------------------------------------
NUM_BOTS = 10                 # BattleBotArena.NUM_BOTS
TIME_LIMIT = 90               # seconds per round
FRAMES_PER_SEC = 30           # the arena timer targets 30 fps
MAX_STEPS = TIME_LIMIT * FRAMES_PER_SEC   # 2700

# --- scoring (BattleBotArena.currentScore with ELIMINATIONS_PER_ROUND == 0)
KILL_SCORE = 5.0
POINTS_PER_SECOND = 0.1
PROCESSOR_LIMIT = 2.0         # seconds of CPU per bot per round before overheat

# --- actions --------------------------------------------------------------
# Index i here maps to arena move constant (i + 1), i.e. UP == 1 ... STAY == 9.
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
FIREUP, FIREDOWN, FIRELEFT, FIRERIGHT = 4, 5, 6, 7
STAY = 8
NUM_ACTIONS = 9

ACTION_NAMES = (
    "UP", "DOWN", "LEFT", "RIGHT",
    "FIREUP", "FIREDOWN", "FIRELEFT", "FIRERIGHT", "STAY",
)

# Movement delta per action index (0 for non-move actions).
MOVE_DX = (0.0, 0.0, -BOT_SPEED, BOT_SPEED, 0.0, 0.0, 0.0, 0.0, 0.0)
MOVE_DY = (-BOT_SPEED, BOT_SPEED, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
