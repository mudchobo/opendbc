"""
Stock navigation speed cameras on CAN/CAN FD blended HDA II cars (Palisade / Telluride 2023-24).

Two E-CAN messages, decoded from recorded drives:

  0x544 Navi_HU        5 Hz. SpeedLim_Nav_Cam is set while the navigation warns of a camera, and SpeedLim_Nav_Clu is that
                       camera's limit meanwhile. The warning starts about 6 m per km/h of the limit before the camera
                       (30 km/h: 195 m, 50: 296-318 m, 60: 361-366 m) and ends at it.
  0x40C NAVI_PROLONG   on change. Previews of what lies up to 2 km ahead, with the distance. Each is sent three times.

Previews also arrive for cameras on roads the car does not take, and those never raise a warning. So only the warning
reports a camera; a preview just tells how far away the camera of the current warning is.
"""
from opendbc.car import DT_CTRL

NAVI_MSG = "Navi_HU"
PROLONG_MSG = "NAVI_PROLONG"

PROFILE_TYPE_CAMERA = 16
CAMERA_KINDS = (0, 1, 2)  # fixed, signal and speed, box. A mobile enforcement zone (3) has no single position

NAVI_TIMEOUT_NS = 1_000_000_000

OFFSET_SCALE = 0.985  # previews read longer than the distance the car then measures
WARNING_LEAD = 5.9  # m per km/h, shortest usual distance from the start of a warning to its camera
WARNING_LEAD_MAX = 8.2  # m per km/h, farthest a camera may be from the start of its warning (7.7 seen)
MATCH_BEHIND = 30.  # m
MERGE_DISTANCE = 20.  # m
MAX_PREVIEWS = 32


def decode_camera(value: int, offset: int) -> int:
  """Camera speed limit in km/h from a NAVI_PROLONG preview, 0 if it is not a camera with a position."""
  kind, speed_code = value & 0xF, (value >> 4) & 0x1F
  if value == 0xFFFFFFFF or not 0 < offset < 8191 or kind not in CAMERA_KINDS or speed_code < 2:
    return 0
  return (speed_code - 1) * 5


class NaviCamera:
  def __init__(self):
    self.odometer = 0.  # m
    self.previews: list[tuple[float, int]] = []  # (odometer at the camera, limit in km/h), nearest first
    self.limit: int | None = None  # km/h of the current warning, 0 without one, None before the first Navi_HU
    self.target: float | None = None  # odometer at the camera of the current warning
    self.match_end = 0.  # odometer, farthest camera that can belong to the current warning
    self.matched = False

  def _update_previews(self, cp) -> None:
    msgs = cp.vl_all[PROLONG_MSG]
    for profile, value, offset in zip(msgs["PROLONG_PROFILE_TYPE"], msgs["PROLONG_VALUE"], msgs["PROLONG_OFFSET"], strict=True):
      limit = decode_camera(int(value), int(offset)) if profile == PROFILE_TYPE_CAMERA else 0
      if limit == 0:
        continue
      target = self.odometer + offset * OFFSET_SCALE
      self.previews = [p for p in self.previews if p[1] != limit or abs(p[0] - target) >= MERGE_DISTANCE]
      self.previews = sorted([*self.previews, (target, limit)])[:MAX_PREVIEWS]
    self.previews = [p for p in self.previews if p[0] > self.odometer - MATCH_BEHIND]

  def _update_warning(self, limit: int) -> None:
    if limit != self.limit:
      started = self.limit is not None
      self.limit = limit
      self.matched = False
      # without a preview the camera is taken to be at the usual distance, unless the start of the warning was missed
      self.target = self.odometer + limit * WARNING_LEAD if started and limit > 0 else None
      self.match_end = self.odometer + limit * WARNING_LEAD_MAX

    if limit > 0 and not self.matched:
      target = next((t for t, preview_limit in self.previews if preview_limit == limit and t <= self.match_end), None)
      if target is not None:
        self.target, self.matched = target, True

  def update(self, cp, v_ego: float) -> tuple[int, float]:
    """Limit (km/h) and distance (m) of the camera the navigation warns of. (0, 0) without a warning, distance 0 once the
    camera is reached or when its distance is unknown."""
    self.odometer += v_ego * DT_CTRL
    self._update_previews(cp)

    updated_nanos = cp.ts_nanos[NAVI_MSG]["SpeedLim_Nav_Cam"]
    if updated_nanos > 0:
      navi = cp.vl[NAVI_MSG]
      fresh = cp._last_update_nanos - updated_nanos < NAVI_TIMEOUT_NS
      limit = int(navi["SpeedLim_Nav_Clu"])
      self._update_warning(limit if fresh and navi["SpeedLim_Nav_Cam"] == 1 and limit != 255 else 0)

    if not self.limit:
      return 0, 0.
    return self.limit, max(self.target - self.odometer, 0.) if self.target is not None else 0.
