"""All project constants in one place (PLAN.md Section 3)."""

# Event types, stored as uint8.
CLICKS, CARTS, ORDERS = 0, 1, 2
TYPE_NAMES = {CLICKS: "clicks", CARTS: "carts", ORDERS: "orders"}
TYPE_IDS = {v: k for k, v in TYPE_NAMES.items()}

# Competition metric.
TOP_K = 20
METRIC_WEIGHTS = {CLICKS: 0.10, CARTS: 0.30, ORDERS: 0.60}

# Local validation split (official testset.py logic, --days 7).
VAL_DAYS = 7
SPLIT_SEED = 42
FOLD_SEED = 42
N_FOLDS = 2
DEV_SAMPLE_FRAC = 0.01
DEV_SEED = 42

# Session-history scoring (Chris Deotte's type weights).
TYPE_WEIGHTS = {CLICKS: 1.0, CARTS: 6.0, ORDERS: 3.0}

# Later stages (fixed, see PLAN.md 3.2-3.6).
COVISIT_LAST_N_EVENTS = 30
COVISIT_TOP_K = 20
N_CANDIDATES = 100
NEG_SAMPLE = {CLICKS: 0.05, CARTS: 0.25, ORDERS: 0.40}
CLICKS_SESSION_SAMPLE = 0.30
