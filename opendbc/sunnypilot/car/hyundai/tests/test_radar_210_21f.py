import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.radar_interface import RADAR_210_DBC, RADAR_210_MSG_COUNT, RADAR_210_START_ADDR, RadarInterface
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

PLATFORM = CAR.HYUNDAI_PALISADE_2023
RADAR_ADDRS = range(RADAR_210_START_ADDR, RADAR_210_START_ADDR + RADAR_210_MSG_COUNT)
TRIGGER_ADDR = RADAR_ADDRS[-1]


def palisade_fingerprint(radar_bus: int | None = 0, size: int = 32):
  fingerprint = gen_empty_fingerprint()
  # the CAN FD steering message on the camera bus makes the car an LKA steering car, as on the real harness
  fingerprint[2][0x50] = 16
  if radar_bus is not None:
    fingerprint[radar_bus].update(dict.fromkeys(RADAR_ADDRS, size))
  return fingerprint


def get_car(fingerprint, radar_tracks: bool | None):
  # openpilot passes the bool param as read from Params; the type is declared str
  CarInterface = interfaces[PLATFORM]
  CP = CarInterface.get_params(PLATFORM, fingerprint, [], False, False, False)
  CP_SP = CarInterface.get_params_sp(CP, PLATFORM, fingerprint, [], False, False, False)
  params_list = [] if radar_tracks is None else [{"HyundaiRadarTracks": str(int(radar_tracks))}]
  setup_interfaces(CarInterface, CP, CP_SP, params_list)
  return CP, CP_SP


def empty_track() -> dict[str, float]:
  return {f"{p}{sig}": 0 for p in ("1_", "2_") for sig in ("STATE", "STATE_ALT", "MOTION_STATE", "LONG_DIST", "LAT_DIST", "REL_SPEED")}


class TestRadar210Decode(unittest.TestCase):
  def test_round_trip(self):
    packer = CANPacker(RADAR_210_DBC)
    values = {
      "1_STATE": 3, "1_MOTION_STATE": 2, "1_LONG_DIST": 42.5, "1_LAT_DIST": -1.25, "1_REL_SPEED": -3.21, "1_REL_ACCEL": -0.5,
      "2_STATE": 4, "2_MOTION_STATE": 1, "2_LONG_DIST": 120.0, "2_LAT_DIST": 3.5, "2_REL_SPEED": 1.5, "2_REL_ACCEL": 0.25,
    }
    dat = packer.make_can_msg(f"RADAR_TRACK_{RADAR_210_START_ADDR:x}", 0, values)[1]
    self.assertEqual(len(dat), 32)

    parser = CANParser(RADAR_210_DBC, [(f"RADAR_TRACK_{RADAR_210_START_ADDR:x}", 0)], 0)
    parser.update([(0, [(RADAR_210_START_ADDR, dat, 0)])])
    self.assertTrue(parser.can_valid)
    msg = parser.vl[f"RADAR_TRACK_{RADAR_210_START_ADDR:x}"]
    for sig, val in values.items():
      self.assertAlmostEqual(msg[sig], val, places=5, msg=sig)

  def test_bad_checksum_is_rejected(self):
    packer = CANPacker(RADAR_210_DBC)
    dat = bytearray(packer.make_can_msg(f"RADAR_TRACK_{RADAR_210_START_ADDR:x}", 0, {"1_STATE": 3, "1_LONG_DIST": 10.0})[1])
    dat[0] ^= 0xFF
    parser = CANParser(RADAR_210_DBC, [(f"RADAR_TRACK_{RADAR_210_START_ADDR:x}", 0)], 0)
    updated = parser.update([(0, [(RADAR_210_START_ADDR, bytes(dat), 0)])])
    self.assertNotIn(RADAR_210_START_ADDR, updated)


class TestRadar210Gating(unittest.TestCase):
  def test_off_by_default(self):
    for radar_tracks in (None, False):
      CP, CP_SP = get_car(palisade_fingerprint(), radar_tracks)
      self.assertTrue(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED)
      self.assertTrue(CP.radarUnavailable)
      self.assertFalse(CP_SP.flags & HyundaiFlagsSP.RADAR_210_21F)
      self.assertFalse(RadarInterface(CP, CP_SP).radar_210)

  def test_on_with_toggle(self):
    CP, CP_SP = get_car(palisade_fingerprint(), True)
    self.assertFalse(CP.radarUnavailable)
    self.assertTrue(CP_SP.flags & HyundaiFlagsSP.RADAR_210_21F)
    RI = RadarInterface(CP, CP_SP)
    self.assertTrue(RI.radar_210)
    self.assertEqual(RI.trigger_msg, TRIGGER_ADDR)

  def test_two_panda_layout(self):
    # with the Hyundai safety on the second panda, A-CAN is bus 4
    fingerprint = gen_empty_fingerprint()
    fingerprint[0][0x100] = 8
    fingerprint[6][0x50] = 16
    fingerprint[4].update(dict.fromkeys(RADAR_ADDRS, 32))
    CP, CP_SP = get_car(fingerprint, True)
    self.assertEqual(len(CP.safetyConfigs), 2)
    self.assertFalse(CP.radarUnavailable)
    self.assertTrue(CP_SP.flags & HyundaiFlagsSP.RADAR_210_21F)
    rcp = RadarInterface(CP, CP_SP).rcp
    assert rcp is not None
    self.assertEqual(rcp.bus, 4)

  def test_needs_tracks_on_a_can(self):
    for fingerprint in (palisade_fingerprint(None), palisade_fingerprint(1), palisade_fingerprint(0, size=8)):
      CP, CP_SP = get_car(fingerprint, True)
      self.assertTrue(CP.radarUnavailable)
      self.assertFalse(CP_SP.flags & HyundaiFlagsSP.RADAR_210_21F)

  def test_other_platforms_ignore_the_toggle(self):
    CarInterface = interfaces[CAR.HYUNDAI_PALISADE]
    fingerprint = palisade_fingerprint()
    CP = CarInterface.get_params(CAR.HYUNDAI_PALISADE, fingerprint, [], False, False, False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.HYUNDAI_PALISADE, fingerprint, [], False, False, False)
    radar_unavailable = CP.radarUnavailable
    setup_interfaces(CarInterface, CP, CP_SP, [{"HyundaiRadarTracks": "1"}])
    self.assertEqual(CP.radarUnavailable, radar_unavailable)
    self.assertFalse(CP_SP.flags & HyundaiFlagsSP.RADAR_210_21F)


class TestRadar210Interface(unittest.TestCase):
  def setUp(self):
    CP, CP_SP = get_car(palisade_fingerprint(), True)
    self.RI = RadarInterface(CP, CP_SP)
    self.packer = CANPacker(RADAR_210_DBC)

  def _frame(self, tracks: dict[int, dict[str, float]], t: int = 0):
    msgs = []
    for addr in RADAR_ADDRS:
      values = empty_track() | tracks.get(addr, {})
      msgs.append(self.packer.make_can_msg(f"RADAR_TRACK_{addr:x}", 0, values))
    return [(t, [(addr, dat, bus) for addr, dat, bus in msgs])]

  def test_points(self):
    tracks = {
      0x210: {"1_STATE": 3, "1_MOTION_STATE": 2, "1_LONG_DIST": 30.0, "1_LAT_DIST": 0.5, "1_REL_SPEED": -2.0,
              "2_STATE": 4, "2_MOTION_STATE": 1, "2_LONG_DIST": 60.0, "2_LAT_DIST": -3.0, "2_REL_SPEED": -20.0},
      # filtered: tentative, unknown motion, stopped, oncoming
      0x211: {"1_STATE": 1, "1_MOTION_STATE": 2, "1_LONG_DIST": 10.0,
              "2_STATE": 3, "2_MOTION_STATE": 0, "2_LONG_DIST": 11.0},
      0x212: {"1_STATE": 3, "1_MOTION_STATE": 3, "1_LONG_DIST": 12.0,
              "2_STATE": 3, "2_MOTION_STATE": 4, "2_LONG_DIST": 13.0},
      # compact dialect: STATE is zero, STATE_ALT 2 is measured
      0x21F: {"2_STATE_ALT": 2, "2_MOTION_STATE": 2, "2_LONG_DIST": 80.0, "2_LAT_DIST": 1.0, "2_REL_SPEED": 0.5},
    }
    rr = self.RI.update(self._frame(tracks))
    assert rr is not None
    self.assertFalse(rr.errors.canError)
    points = sorted((round(p.dRel, 2), round(p.yRel, 2), round(p.vRel, 2)) for p in rr.points)
    self.assertEqual(points, [(30.0, 0.5, -2.0), (60.0, -3.0, -20.0), (80.0, 1.0, 0.5)])

    # a track keeps its id while it stays valid and loses it when it drops out
    ids = {round(p.dRel): p.trackId for p in rr.points}
    tracks[0x210]["1_LONG_DIST"] = 29.0
    tracks[0x210]["2_STATE"] = 0
    rr = self.RI.update(self._frame(tracks, 50_000_000))
    assert rr is not None
    self.assertEqual(sorted(round(p.dRel) for p in rr.points), [29, 80])
    self.assertEqual({p.trackId for p in rr.points}, {ids[30], ids[80]})

  def test_waits_for_trigger(self):
    frame = self._frame({})
    partial = [(frame[0][0], [m for m in frame[0][1] if m[0] != TRIGGER_ADDR])]
    self.assertIsNone(self.RI.update(partial))


if __name__ == "__main__":
  unittest.main()
