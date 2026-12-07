import re
from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
from t2xcpg.params import ANKLE_RANGE_RAD

MARKERS = ("IC", "GT", "KN", "EA", "MH")
SIDES = ("L", "R")
_TRIAL_RE = re.compile(
    "^(?P<rat>Rat[A-Za-z]+)_x(?P<ratio>\\d+)(?:p|d)(?P<frac>\\d+)_(?P<belt>[LR])fast_(?P<cond>[TSW])(?P<trial>\\d+)\\.csv$"
)
_CONDITIONS = {"T": "tied", "S": "split-belt", "W": "wash-out"}
SLOW_BELT_MPS = 0.2


@dataclass
class TrialMeta:
    rat_id: str
    speed_ratio: float
    fast_belt: str
    condition: str
    trial: int


def decode_trial_name(name: str) -> TrialMeta:
    base = name.split("/")[-1].split("\\")[-1]
    m = _TRIAL_RE.match(base)
    if m is None:
        raise ValueError(f"Cannot decode mocap trial name: {name!r}")
    ratio = float(f"{m.group('ratio')}.{m.group('frac')}")
    return TrialMeta(
        rat_id=m.group("rat"),
        speed_ratio=ratio,
        fast_belt=m.group("belt"),
        condition=m.group("cond"),
        trial=int(m.group("trial")),
    )


def _marker_columns(side: str, marker: str) -> list[str]:
    return [f"{marker}_{side}_{ax}" for ax in ("x", "y", "z")]


THIGH_REST_ANG = float(np.arctan2(-0.032, 0.012))
SHANK_REST_ANG = float(np.arctan2(-0.024, -0.028))
FOOT_REST_ANG = float(np.arctan2(-0.004, 0.022))
JOINT_RANGES = {"hip": (-1.8, 1.4), "knee": (-1.6, 1.8), "ankle": ANKLE_RANGE_RAD}


def _marker_xyz(df: pd.DataFrame, side: str, marker: str) -> np.ndarray:
    cols = _marker_columns(side, marker)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing marker columns {missing} for {marker}_{side}")
    arr = df[cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite marker values for {marker}_{side}")
    return arr


def markers_to_angles(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for side in SIDES:
        gt = _marker_xyz(df, side, "GT")
        kn = _marker_xyz(df, side, "KN")
        ea = _marker_xyz(df, side, "EA")
        mh = _marker_xyz(df, side, "MH")
        phi_thigh = np.unwrap(np.arctan2(kn[:, 2] - gt[:, 2], kn[:, 0] - gt[:, 0]))
        phi_shank = np.unwrap(np.arctan2(ea[:, 2] - kn[:, 2], ea[:, 0] - kn[:, 0]))
        phi_foot = np.unwrap(np.arctan2(mh[:, 2] - ea[:, 2], mh[:, 0] - ea[:, 0]))
        hip = np.clip(THIGH_REST_ANG - phi_thigh, *JOINT_RANGES["hip"])
        knee = np.clip(SHANK_REST_ANG - phi_shank - hip, *JOINT_RANGES["knee"])
        ankle = np.clip(FOOT_REST_ANG - phi_foot - hip - knee, *JOINT_RANGES["ankle"])
        out[f"hip_{side}"] = hip
        out[f"knee_{side}"] = knee
        out[f"ankle_{side}"] = ankle
        out[f"hip_x_{side}"] = gt[:, 0]
        out[f"hip_z_{side}"] = gt[:, 2]
        out[f"mh_z_{side}"] = mh[:, 2]
        out[f"seg_thigh_{side}"] = np.hypot(kn[:, 0] - gt[:, 0], kn[:, 2] - gt[:, 2])
        out[f"seg_shank_{side}"] = np.hypot(ea[:, 0] - kn[:, 0], ea[:, 2] - kn[:, 2])
        out[f"seg_foot_{side}"] = np.hypot(mh[:, 0] - ea[:, 0], mh[:, 2] - ea[:, 2])
    return out


class MocapLoader:

    def __init__(self, path: str, dt_ms: float = 10.0, sample_hz: float = 500.0):
        self.path = path
        self.dt_ms = float(dt_ms)
        self.df = pd.read_csv(path)
        self.meta = decode_trial_name(path)
        self.angles = markers_to_angles(self.df)
        self._t_ms = np.arange(len(self.df)) * (1000.0 / sample_hz)
        self._resampled = self._resample()

    def _resample(self) -> Dict[str, np.ndarray]:
        n = len(self.df)
        if n == 0:
            raise ValueError(f"Empty mocap trial: {self.path}")
        t_end = self._t_ms[-1]
        n_out = max(1, int(round(t_end / self.dt_ms)) + 1)
        t_out = np.arange(n_out) * self.dt_ms
        return {k: np.interp(t_out, self._t_ms, v) for k, v in self.angles.items()}

    def resample(self) -> Dict[str, np.ndarray]:
        return self._resampled

    def ankle(self, side: str) -> np.ndarray:
        return self._resampled[f"ankle_{side}"]

    def __len__(self) -> int:
        return len(next(iter(self._resampled.values())))

    def __iter__(self):
        n = len(self)
        for i in range(n):
            yield {k: float(v[i]) for k, v in self._resampled.items()}


def treadmill_surfacevel(meta: TrialMeta, slow_mps: float = SLOW_BELT_MPS) -> tuple[float, float]:
    if meta.condition == "T":
        return (slow_mps, slow_mps)
    return (slow_mps, slow_mps * meta.speed_ratio)
