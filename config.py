"""Core configuration and constants for the 50x50 asymmetric grid skeleton."""

# Grid dimensions
GRID_SIZE = 50
SPAWN_SIZE = 10  # Attackers spawn in [0:SPAWN_SIZE, 0:SPAWN_SIZE]

# Agents
N_ATTACKERS = 4
N_DEFENDERS = 4
N_AGENTS = N_ATTACKERS + N_DEFENDERS
TEAM_ATTACK = 0
TEAM_DEFEND = 1

# Cardinal directions: N=0, E=1, S=2, W=3
DIR_N = 0
DIR_E = 1
DIR_S = 2
DIR_W = 3
DIR_DY = (-1, 0, 1, 0)
DIR_DX = (0, 1, 0, -1)

# Actions: 0..3 = move N/E/S/W (keeps facing), 4..7 = rotate to face N/E/S/W
N_ACTIONS = 8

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
PHASE_SETUP = 0  # Defenders place walls from fixed per-type budgets
PHASE_PLAY = 1   # Alternating movement/rotation turns

# Fixed per-type wall budgets placed by the defender network during setup
BUDGET_OPAQUE = 120
BUDGET_GLASS_2WAY = 25
BUDGET_ONEWAY = 25
WALL_BUDGET = (BUDGET_OPAQUE, BUDGET_GLASS_2WAY, BUDGET_ONEWAY)
TOTAL_WALL_BUDGET = BUDGET_OPAQUE + BUDGET_GLASS_2WAY + BUDGET_ONEWAY

# Gameplay turn limit (stored in EnvState so it can be varied per episode)
DEFAULT_MAX_TURNS = 200

# Vision / LOS defaults (isolated in vision.py, easy to swap later)
VISION_RADIUS = 10
FOV_HALF_ANGLE_DEG = 25.0  # 50-degree total cone (tight tactical FOV)
NUM_RAYS = 29
RAY_STEP_SIZE = 0.5

# Policy defaults (lightweight for laptop RAM; scale up on 4090)
PATCH_SIZE = 5  # 50x50 -> 10x10 = 100 spatial tokens
EMBED_DIM = 32
NUM_HEADS = 4
