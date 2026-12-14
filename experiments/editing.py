"""Replay the same edit on the original and each of its marked copies."""

import sys

import numpy as np
from PIL import Image

from fiber.hashing import seed_from

from .io import read_json
from .protocol import RUN_IDS


def load_replay(source, *, disable_tf32=True):
    import torch

    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from retrace import editors
    from retrace.counterfactual_replay import ReplayEvent
    from retrace.data_schema import OperationCategory

    # Seed after importing the backend, just before the first model is loaded.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    return editors, ReplayEvent, OperationCategory


def center_mask():
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[128:384, 128:384] = 255
    return mask


def load_events(carriers, family, *, expected=None):
    events = []
    for path in sorted((carriers / "events").glob("*/EVENT.json")):
        record = read_json(path)
        if record["family"] == family:
            events.append(record)
    if expected is not None and len(events) != expected:
        raise RuntimeError(f"expected {expected} {family} events, found {len(events)}")
    if not events:
        raise RuntimeError(f"no carrier events for {family}")
    return events


def baseline_replay(sample_id, family, revision, instruction, operation):
    from retrace.counterfactual_replay import ReplayEvent
    from retrace.data_schema import OperationCategory

    # TrustMark must reproduce the control already run for VINE-R and Robust-Wide.
    run_id = RUN_IDS["official_carrier"]
    seed = seed_from(f"{run_id}:{family}:{sample_id}")
    event = ReplayEvent(
        event_id=f"{family}:{sample_id}",
        operation=OperationCategory(operation),
        editor_family=family,
        instruction=instruction,
        seed=seed,
        mask=center_mask(),
        model_revision=revision,
        semantic_payload={"project_id": run_id},
    )
    return event, seed


def render(editor, pixels: np.ndarray, replay) -> np.ndarray:
    edited = editor.edit(Image.fromarray(pixels), replay)
    return np.asarray(edited.convert("RGB"), dtype=np.uint8)


def mean_abs_error(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
