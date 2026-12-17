"""Core configuration and constants for the 30x30 asymmetric VIP grid environment."""

# Grid dimensions (fixed 30x30 for now)
MAX_GRID_SIZE = 30
GRID_SIZE = MAX_GRID_SIZE
SPAWN_SIZE = 6        # Attackers spawn in [0:SPAWN_SIZE, 0:SPAWN_SIZE]
VIP_SPAWN_MIN_DIST = 8  # Min Chebyshev distance from attacker spawn box for VIP placement

# Agents (up to MAX_ATTACKERS v MAX_DEFENDERS; Defender #0 / agent index MAX_ATTACKERS is the visible VIP)
MAX_ATTACKERS = 4
MAX_DEFENDERS = 4
MAX_AGENTS = MAX_ATTACKERS + MAX_DEFENDERS
N_ATTACKERS = MAX_ATTACKERS
N_DEFENDERS = MAX_DEFENDERS
N_AGENTS = MAX_AGENTS
TEAM_ATTACK = 0
TEAM_DEFEND = 1
VIP_INDEX = MAX_ATTACKERS  # Agent index 4 (first defender)

# Cardinal directions: N=0, E=1, S=2, W=3
DIR_N = 0
DIR_E = 1
DIR_S = 2
DIR_W = 3
DIR_DY = (-1, 0, 1, 0)
DIR_DX = (0, 1, 0, -1)

# Movement directions (8-way: N, E, S, W, NE, SE, SW, NW)
N_MOVE_DIRS = 8
MOVE_DY = (-1, 0, 1, 0, -1, 1, 1, -1)
MOVE_DX = (0, 1, 0, -1, 1, 1, -1, -1)

# Play-phase factorized actions:
#   move_act in 0..8: 0..7 = move N/E/S/W/NE/SE/SW/NW, 8 = stay
#   rot_act  in 0..4: 0..3 = rotate to face N/E/S/W,   4 = keep facing
# Packed into a single int32 per unit: act = move_act * N_ROT_ACTIONS + rot_act
ACTION_STAY = N_MOVE_DIRS
N_MOVE_ACTIONS = N_MOVE_DIRS + 1  # 9
ROT_KEEP = 4
N_ROT_ACTIONS = 5
N_PLAY_ACTIONS = N_MOVE_ACTIONS * N_ROT_ACTIONS  # 45

# Asymmetric movement / rotation / blocker combat parameters
ATK_ROT_COOLDOWN = 3       # Attacker turns before rotating again (once every 4 turns)
DEF_ROT_COOLDOWN = 1       # Defender guard turns before rotating again (every other turn)
VIP_ROT_COOLDOWN = 0       # VIP has no cooldown on turning
VIP_MOVE_COOLDOWN = 1      # VIP turns before moving again (every other turn)
DEF_BLOCKER_TURNS = 2      # Consecutive stationary turns for a guard to become a blocker
DEF_BLOCKER_MAX_TURNS = 4  # Max turns as a blocker before guard is forced to move
HEATMAP_DECAY = 0.85       # Per-turn decay for shared team last-seen enemy heatmaps
VIS_RECENCY_DECAY = 0.95   # Per-turn decay for shared team vision recency / freshness maps

# Block wall tile types (uint8)
TILE_EMPTY = 0
TILE_OPAQUE = 1
TILE_GLASS_2WAY = 2
TILE_ONEWAY_N = 3  # See-through when looking North (ray_dy < 0)
TILE_ONEWAY_E = 4  # See-through when looking East  (ray_dx > 0)
TILE_ONEWAY_S = 5  # See-through when looking South (ray_dy > 0)
TILE_ONEWAY_W = 6  # See-through when looking West  (ray_dx < 0)
N_TILE_TYPES = 7
N_WALL_TYPES = N_TILE_TYPES - 1  # 6 placeable wall variants (tiles 1..6)

# Episode phases
PHASE_PLACE_VIP = 0  # Defense places its VIP outside the spawn + buffer zone (when DEF_PLACES_VIP=True)
PHASE_WALLS = 1      # Defense places walls in batches of WALLS_PER_SETUP_TURN around the VIP
PHASE_SPAWN_DEF = 2  # Defense places remaining guards on reachable cells outside spawn
PHASE_PLAY = 3       # Alternating simultaneous move+rotate turns

# VIP placement mode: False = random in reset(), True = Defense setup net places VIP in PHASE_PLACE_VIP
DEF_PLACES_VIP = False
# Whether Attack starts with the VIP's exact 1-hot location (True) or full ~spawn belief (False)
VIP_REVEALED_AT_START = True

# Winner codes
WINNER_NONE = -1
WINNER_ATTACK = 0
WINNER_DEFEND = 1

# Maze-scale per-type wall budgets (1 wall per setup turn with 8-adjacent wall-group strokes)
WALLS_PER_SETUP_TURN = 1
BUDGET_OPAQUE = 144
BUDGET_GLASS_2WAY = 24
BUDGET_ONEWAY = 12
WALL_BUDGET = (BUDGET_OPAQUE, BUDGET_GLASS_2WAY, BUDGET_ONEWAY)
TOTAL_WALL_BUDGET = BUDGET_OPAQUE + BUDGET_GLASS_2WAY + BUDGET_ONEWAY
WALL_SETUP_TURNS = TOTAL_WALL_BUDGET // WALLS_PER_SETUP_TURN
TOTAL_SETUP_TURNS = (1 if DEF_PLACES_VIP else 0) + WALL_SETUP_TURNS + (MAX_DEFENDERS - 1)

# Dedicated setup net & map reuse defaults
SETUP_REUSE = 4                   # Independent playouts per built defense setup
SETUP_NEW_GROUP_MAGNET_P = 0.15   # Magnet prior for starting a new wall stroke (~6.7 cell mean length)

# Reachability flood-fill iterations (covers winding mazes on 30x30)
FLOOD_FILL_STEPS = 250

# Gameplay turn limit (stored in EnvState so it can be varied per episode)
DEFAULT_MAX_TURNS = 300

# Vision / LOS defaults (isolated in vision.py, easy to swap later)
VISION_RADIUS = 10
FOV_HALF_ANGLE_DEG = 18.0  # 36-degree total cone (tight tactical FOV; rewards movement)
NUM_RAYS = 29

# Pure-spatial U-Net + 2D-RoPE Transformer defaults
PATCH_SIZE = 3  # 30x30 -> 10x10 = 100 global spatial tokens
EMBED_DIM = 32
NUM_HEADS = 4
FINE_CHANNELS = 16
