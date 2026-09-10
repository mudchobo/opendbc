import math

from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.interfaces import RadarInterfaceBase
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.values import DBC

from opendbc.sunnypilot.car.hyundai.radar_interface_ext import RadarInterfaceExt
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

RADAR_START_ADDR = 0x500
RADAR_MSG_COUNT = 32

# CAN/CAN FD blended (2023-24 Palisade/Telluride HDA II) front radar: 16 CAN FD messages of 32 bytes
# at 20 Hz on A-CAN, two tracks each. Ported from yufeng66's pal23sp-hda2 branch.
RADAR_210_START_ADDR = 0x210
RADAR_210_MSG_COUNT = 16
RADAR_210_MSG_SIZE = 32
RADAR_210_DBC = "hyundai_radar_210_21f_generated"
RADAR_210_TRACK_PREFIXES = ("1_", "2_")
RADAR_210_VALID_STATES = (3, 4)  # measured, coasted
RADAR_210_STATE_ALT_MAP = {0: 0, 1: 1, 2: 3, 3: 4}
# Only stationary and moving targets are fused. Unknown, "stopped" and oncoming targets are dropped,
# matching the RadarTracks full-radar mode of the branch this was ported from.
RADAR_210_FUSED_MOTION_STATES = (1, 2)

# POC for parsing corner radars: https://github.com/commaai/openpilot/pull/24221/


def get_radar_can_parser(CP):
  if Bus.radar not in DBC[CP.carFingerprint]:
    return None

  messages = [(f"RADAR_TRACK_{addr:x}", 50) for addr in range(RADAR_START_ADDR, RADAR_START_ADDR + RADAR_MSG_COUNT)]
  return CANParser(DBC[CP.carFingerprint][Bus.radar], messages, 1)


def has_radar_210_21f(bus_fingerprint: dict[int, int]) -> bool:
  return all(bus_fingerprint.get(addr) == RADAR_210_MSG_SIZE
             for addr in range(RADAR_210_START_ADDR, RADAR_210_START_ADDR + RADAR_210_MSG_COUNT))


def use_radar_210_21f(CP, CP_SP) -> bool:
  return bool(CP_SP.flags & HyundaiFlagsSP.RADAR_210_21F) and not CP.radarUnavailable


def get_radar_210_state(msg, prefix: str) -> int:
  state = int(msg[f"{prefix}STATE"])
  if state == 0:
    # the compact dialect of this radar leaves STATE zero and reports a 2-bit lifecycle instead
    return RADAR_210_STATE_ALT_MAP.get(int(msg[f"{prefix}STATE_ALT"]), 0)
  return state


def get_radar_210_can_parser(CP):
  messages = [(f"RADAR_TRACK_{addr:x}", 20) for addr in range(RADAR_210_START_ADDR, RADAR_210_START_ADDR + RADAR_210_MSG_COUNT)]
  return CANParser(RADAR_210_DBC, messages, CanBus(CP).ACAN)


class RadarInterface(RadarInterfaceBase, RadarInterfaceExt):
  def __init__(self, CP, CP_SP):
    RadarInterfaceBase.__init__(self, CP, CP_SP)
    RadarInterfaceExt.__init__(self, CP, CP_SP)
    self.radar_210 = use_radar_210_21f(CP, CP_SP)
    if self.radar_210:
      self.rcp = get_radar_210_can_parser(CP)
      self.trigger_msg = RADAR_210_START_ADDR + RADAR_210_MSG_COUNT - 1
      return

    self.rcp = None if CP.radarUnavailable else get_radar_can_parser(CP)
    self.trigger_msg = RADAR_START_ADDR + RADAR_MSG_COUNT - 1

    if self.rcp is None:
      self.initialize_radar_ext(self.trigger_msg)

  def _update(self, rcp, updated_messages):
    ret = structs.RadarData()
    if not rcp.can_valid:
      ret.errors.canError = True

    if self.radar_210:
      return self._update_210(rcp, ret)

    if self.use_radar_interface_ext:
      return self.update_ext(rcp, ret)

    for addr in range(RADAR_START_ADDR, RADAR_START_ADDR + RADAR_MSG_COUNT):
      msg = rcp.vl[f"RADAR_TRACK_{addr:x}"]

      if addr not in self.pts:
        self.pts[addr] = structs.RadarData.RadarPoint()
        self.pts[addr].trackId = self.track_id
        self.track_id += 1

      valid = msg['STATE'] in (3, 4)
      if valid:
        azimuth = math.radians(msg['AZIMUTH'])
        self.pts[addr].dRel = math.cos(azimuth) * msg['LONG_DIST']
        self.pts[addr].yRel = 0.5 * -math.sin(azimuth) * msg['LONG_DIST']
        self.pts[addr].vRel = msg['REL_SPEED']

      else:
        del self.pts[addr]

    ret.points = list(self.pts.values())
    return ret

  def _update_210(self, rcp, ret):
    for addr in range(RADAR_210_START_ADDR, RADAR_210_START_ADDR + RADAR_210_MSG_COUNT):
      msg = rcp.vl[f"RADAR_TRACK_{addr:x}"]

      for i, prefix in enumerate(RADAR_210_TRACK_PREFIXES):
        key = addr * len(RADAR_210_TRACK_PREFIXES) + i
        valid = get_radar_210_state(msg, prefix) in RADAR_210_VALID_STATES and \
                msg[f"{prefix}MOTION_STATE"] in RADAR_210_FUSED_MOTION_STATES
        if not valid:
          self.pts.pop(key, None)
          continue

        if key not in self.pts:
          self.pts[key] = structs.RadarData.RadarPoint()
          self.pts[key].trackId = self.track_id
          self.track_id += 1

        self.pts[key].dRel = msg[f"{prefix}LONG_DIST"]
        self.pts[key].yRel = msg[f"{prefix}LAT_DIST"]
        self.pts[key].vRel = msg[f"{prefix}REL_SPEED"]

    ret.points = list(self.pts.values())
    return ret
