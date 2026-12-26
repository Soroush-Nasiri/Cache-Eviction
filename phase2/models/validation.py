"""Shared chronological holdout and cache replay protocol for learned policies."""

from models.lru_lfu.simulate import TOTAL_REQUESTS, load_trace, split_bounds
from src.build_dataset import HORIZON, TAIL_SIZE, TRAIN_SIZE, WINDOW


INTERNAL_VALIDATION_RATIO = 0.2
TAIL_SIZES = sorted({1, 4, 8, TAIL_SIZE, 32, 64})


def parse_settings(parser):
    parser.add_argument("--window", "-W", type=int, default=WINDOW)
    parser.add_argument("--horizon", "-H", type=int, default=HORIZON)
    args = parser.parse_args()
    if min(args.window, args.horizon) < 1 or args.window + args.horizon >= TRAIN_SIZE:
        parser.error("W and H must be positive and fit inside the training part")
    return args


def split_decisions(frame, horizon, validation_ratio=INTERNAL_VALIDATION_RATIO):
    """Keep groups intact and exclude training labels reaching the first holdout miss."""
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between zero and one")
    indices = frame["request_index"]
    decisions = indices.drop_duplicates().sort_values()
    cut = int(len(decisions) * (1 - validation_ratio))
    if cut == 0 or horizon < 1:
        raise ValueError("Need a positive horizon and at least two decisions")
    first = decisions.iloc[cut]
    train = frame.loc[indices + horizon < first]
    if train.empty:
        raise ValueError("No complete training label window before the internal holdout")
    return train, frame.loc[indices >= first]


def validation_stream(trace):
    """Use the classical simulator's split and stop before the test suffix."""
    start, end = split_bounds(TOTAL_REQUESTS, "validation")
    if start != TRAIN_SIZE:
        raise ValueError("Training table and replay disagree on the split boundary")
    ids = load_trace(trace, limit=end)
    return ids[:start], ids[start:]
