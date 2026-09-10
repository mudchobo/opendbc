"""Custom longitudinal tuning (HyundaiLongitudinalTuning) through the blended CAN/CAN FD car controller.

CarController inherits the sunnypilot LongitudinalController and shares its attributes. The CAN FD
message path used to write the raw command into self.accel_last every other frame, which is also the
tuning integrator's state, so SCC11 aReqValue followed the raw command and Dynamic/Predictive did
nothing on these cars. These tests drive the real controller and decode the SCC11/SCC12 it sends.

They also cover the lead-departure StopReq pre-release: after StopReq drops, the ESC holds the car
for about 1.5 s more, so StopReq is dropped as soon as the radar lead pulls away.
"""
import unittest
from typing import Any

from opendbc.car import DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.values import CAR
from opendbc.sunnypilot.car.hyundai.longitudinal.controller import PRE_RELEASE_ACCEL, PRE_RELEASE_MAX_TIME
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

PLATFORM = CAR.HYUNDAI_PALISADE_2023
SCC11_ADDR, SCC12_ADDR = 0x420, 0x421
LongCtrlState = structs.CarControl.Actuators.LongControlState
GearShifter = structs.CarState.GearShifter
QUANT = 0.011  # aReqValue resolution is 0.01


def _sig(dat: bytes, start: int, size: int) -> int:
  return (int.from_bytes(dat, "little") >> start) & ((1 << size) - 1)


class TestLongTuningBlended(unittest.TestCase):
  def _make(self, tuning_flag: int):
    fingerprint = gen_empty_fingerprint()
    fingerprint[2][0x50] = 16  # CAN FD steering message on the camera bus, as on the real harness
    CarInterface = interfaces[PLATFORM]
    CP = CarInterface.get_params(PLATFORM, fingerprint, [], alpha_long=True, is_release=False, docs=False)
    CP.radarUnavailable = False  # as on the car with HyundaiRadarTracks on; the integrator is skipped otherwise
    CP_SP = CarInterface.get_params_sp(CP, PLATFORM, fingerprint, [], alpha_long=True, is_release_sp=False, docs=False)
    CP_SP.flags |= tuning_flag
    self.assertTrue(CP.openpilotLongitudinalControl)
    self.CI = CarInterface(CP, CP_SP)
    self.CAN = CanBus(CP)
    self.now_nanos = 0

  def _run(self, profile, leads=None):
    """profile: list of (accel, longControlState, vEgo) per 10 ms frame, leads: optional (dRel, vLead, radar) or
    None per frame. Returns one row per SCC11 frame."""
    rows = []
    for i, (accel, state, v_ego) in enumerate(profile):
      self.CI.update([])
      out = self.CI.CS.out
      out.vEgo = out.vEgoRaw = v_ego
      out.standstill = v_ego < 0.01
      out.gearShifter = GearShifter.drive
      CC = structs.CarControl()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = accel
      CC.actuators.longControlState = state
      CC_SP = structs.CarControlSP()
      if leads is not None and leads[i] is not None:
        d_rel, v_lead, radar = leads[i]
        CC_SP.leadOne = structs.LeadData(dRel=d_rel, vRel=v_lead - v_ego, vLead=v_lead, status=True, radar=radar)
      _, can_sends = self.CI.apply(CC.as_reader(), CC_SP, self.now_nanos)
      self.now_nanos += int(DT_CTRL * 1e9)
      scc11 = [dat for addr, dat, bus in can_sends if addr == SCC11_ADDR]
      scc12 = [dat for addr, dat, bus in can_sends if addr == SCC12_ADDR]
      if scc11:
        rows.append((accel, state, _sig(scc11[0], 16, 11) * 0.01 - 10.23, _sig(scc12[0], 49, 1)))
    return rows

  @staticmethod
  def _stop_and_go(hold_s: float = 10.0):
    profile = [(-1.0, LongCtrlState.pid, 2.0)] * 100              # braking to a stop
    accel = -1.0
    for _ in range(int(hold_s / DT_CTRL)):                        # held at standstill
      accel = max(accel - 1.0 * DT_CTRL, -2.0)                    # longcontrol's stopping ramp toward stopAccel
      profile.append((accel, LongCtrlState.stopping, 0.0))
    profile += [(0.4, LongCtrlState.pid, 0.0)] * 100              # release, as logged on route 6
    return profile

  def test_dynamic_holds_zero_at_standstill(self):
    self._make(HyundaiFlagsSP.LONG_TUNING_DYNAMIC)
    rows = self._run(self._stop_and_go())
    held = [r for r in rows if r[1] == LongCtrlState.stopping]
    # StopReq latches after about 1 s of stopping, then aReqValue winds back from stopAccel to 0 at 0.5 m/s^3
    self.assertEqual(held[0][3], 0)
    self.assertEqual(held[-1][3], 1)
    for _, _, a_req, stop_req in held[-50:]:                       # last second of the hold
      self.assertAlmostEqual(a_req, 0.0, delta=QUANT)
      self.assertEqual(stop_req, 1)

  def test_dynamic_release_is_jerk_limited(self):
    self._make(HyundaiFlagsSP.LONG_TUNING_DYNAMIC)
    rows = self._run(self._stop_and_go())
    first = next(i for i, r in enumerate(rows) if r[1] == LongCtrlState.pid and i > 100)
    a_reqs = [r[2] for r in rows[first - 1:]]
    self.assertLess(a_reqs[1], 0.4 - QUANT, "released straight to the raw command")
    # upper jerk at standstill is 2.0 m/s^3, i.e. 0.1 per 50 ms tuning step
    for prev, cur in zip(a_reqs, a_reqs[1:], strict=False):
      self.assertLessEqual(cur - prev, 0.1 + QUANT)
    self.assertAlmostEqual(a_reqs[-1], 0.4, delta=QUANT)

  def test_dynamic_braking_onset_is_jerk_limited(self):
    self._make(HyundaiFlagsSP.LONG_TUNING_DYNAMIC)
    rows = self._run([(0.0, LongCtrlState.pid, 10.0)] * 50 + [(-2.0, LongCtrlState.pid, 10.0)] * 150)
    a_reqs = [r[2] for r in rows]
    # lower jerk at 10 m/s is about 3.33 m/s^3, i.e. 0.167 per 50 ms tuning step
    for prev, cur in zip(a_reqs, a_reqs[1:], strict=False):
      self.assertGreaterEqual(cur - prev, -0.167 - QUANT)
    self.assertAlmostEqual(a_reqs[-1], -2.0, delta=QUANT)

  def test_off_is_unchanged(self):
    # tuning off keeps upstream behaviour: hold at stopAccel, release straight to the command
    self._make(0)
    rows = self._run(self._stop_and_go())
    for _, _, a_req, stop_req in [r for r in rows if r[1] == LongCtrlState.stopping][-50:]:
      self.assertAlmostEqual(a_req, -2.0, delta=QUANT)
      self.assertEqual(stop_req, 1)
    first = next(i for i, r in enumerate(rows) if r[1] == LongCtrlState.pid and i > 100)
    self.assertAlmostEqual(rows[first + 2][2], 0.4, delta=QUANT)  # within one 50 ms tuning step

  @staticmethod
  def _lead_departure(depart_s: float = 4.0, release_s: float | None = 1.2, hold_s: float = 8.0,
                      lead_accel: float = 1.0, lead_stops_s: float | None = None, radar: bool = True):
    """Stop behind a radar lead at 5 m, the lead pulls away depart_s into the hold, the planner releases release_s
    after that (None: not within hold_s). Returns (profile, leads, index of the first held frame)."""
    profile = [(-1.0, LongCtrlState.pid, 2.0)] * 100
    leads = [(5.0 + 2.0 * (100 - i) * DT_CTRL, 0.0, radar) for i in range(100)]
    held_start = len(profile)
    accel, d_rel, v_lead = -1.0, 5.0, 0.0
    for i in range(int(hold_s / DT_CTRL)):
      t = i * DT_CTRL
      released = release_s is not None and t >= depart_s + release_s
      if t >= depart_s:
        moving = lead_stops_s is None or t < depart_s + lead_stops_s
        v_lead = v_lead + lead_accel * DT_CTRL if moving else 0.0
        d_rel += v_lead * DT_CTRL
      if released:
        profile.append((0.4, LongCtrlState.pid, 0.0))
      else:
        accel = max(accel - 1.0 * DT_CTRL, -2.0)
        profile.append((accel, LongCtrlState.stopping, 0.0))
      leads.append((d_rel, v_lead, radar))
    return profile, leads, held_start

  @staticmethod
  def _frame(rows, i: int) -> int:
    """SCC11 is sent every other 10 ms frame: row index for profile frame i."""
    return i // 2

  def test_pre_release_when_lead_pulls_away(self):
    self._make(HyundaiFlagsSP.LONG_TUNING_DYNAMIC)
    profile, leads, held_start = self._lead_departure()
    rows = self._run(profile, leads)
    depart = self._frame(rows, held_start + 400)
    release = next(i for i, r in enumerate(rows) if r[1] == LongCtrlState.pid and i > depart)
    self.assertEqual(rows[depart - 1][3], 1, "StopReq should be latched before the lead moves")
    drop = next(i for i in range(depart, len(rows)) if rows[i][3] == 0)
    # lead at 1 m/s^2: 0.3 m/s after 0.3 s, gap +0.15 m after 0.55 s; the tuning step runs every 50 ms
    self.assertLessEqual((drop - depart) * 2 * DT_CTRL, 0.65)
    self.assertLess(drop, release, "StopReq should drop before the planner releases")
    for _, state, a_req, stop_req in rows[drop:release]:
      self.assertEqual(state, LongCtrlState.stopping)
      self.assertEqual(stop_req, 0)
      self.assertAlmostEqual(a_req, PRE_RELEASE_ACCEL, delta=QUANT)
    # once the planner releases it climbs from zero at the usual standstill jerk, as from a latched hold
    a_reqs = [r[2] for r in rows[release:]]
    self.assertGreaterEqual(a_reqs[0], -QUANT)
    self.assertLessEqual(a_reqs[0], 0.1 + QUANT)
    for prev, cur in zip(a_reqs, a_reqs[1:], strict=False):
      self.assertLessEqual(cur - prev, 0.1 + QUANT)
    self.assertAlmostEqual(a_reqs[-1], 0.4, delta=QUANT)
    self.assertTrue(all(r[3] == 0 for r in rows[release:]))

  def test_no_pre_release_without_radar_or_movement(self):
    cases: tuple[dict[str, Any], ...] = ({"radar": False}, {"lead_accel": 0.0})
    for kwargs in cases:
      with self.subTest(**kwargs):
        self._make(HyundaiFlagsSP.LONG_TUNING_DYNAMIC)
        profile, leads, held_start = self._lead_departure(**kwargs)
        rows = self._run(profile, leads)
        release = next(i for i, r in enumerate(rows) if r[1] == LongCtrlState.pid and i > self._frame(rows, held_start))
        self.assertTrue(all(r[3] == 1 for r in rows[release - 120:release]), "StopReq dropped without a radar lead leaving")

  def test_pre_release_relatches_after_timeout(self):
    self._make(HyundaiFlagsSP.LONG_TUNING_DYNAMIC)
    profile, leads, held_start = self._lead_departure(release_s=None, hold_s=10.0)
    rows = self._run(profile, leads)
    depart = self._frame(rows, held_start + 400)
    drop = next(i for i in range(depart, len(rows)) if rows[i][3] == 0)
    back = next(i for i in range(drop, len(rows)) if rows[i][3] == 1)
    self.assertAlmostEqual((back - drop) * 2 * DT_CTRL, PRE_RELEASE_MAX_TIME, delta=0.1)
    # only once per stop: the lead keeps going, StopReq stays latched
    self.assertTrue(all(r[3] == 1 for r in rows[back:]))
    # and the hold winds back toward zero from the brake request at the stopped jerk (0.5 m/s^3)
    self.assertAlmostEqual(rows[-1][2], 0.0, delta=QUANT)

  def test_pre_release_relatches_when_lead_stops(self):
    self._make(HyundaiFlagsSP.LONG_TUNING_DYNAMIC)
    profile, leads, held_start = self._lead_departure(release_s=None, lead_stops_s=0.8)
    rows = self._run(profile, leads)
    depart = self._frame(rows, held_start + 400)
    drop = next(i for i in range(depart, len(rows)) if rows[i][3] == 0)
    back = next(i for i in range(drop, len(rows)) if rows[i][3] == 1)
    self.assertLessEqual((back - depart) * 2 * DT_CTRL, 0.8 + 0.1)
    self.assertTrue(all(r[3] == 1 for r in rows[back:]))

  def test_off_pre_release_keeps_stop_accel(self):
    self._make(0)
    profile, leads, held_start = self._lead_departure()
    rows = self._run(profile, leads)
    depart = self._frame(rows, held_start + 400)
    release = next(i for i, r in enumerate(rows) if r[1] == LongCtrlState.pid and i > depart)
    drop = next(i for i in range(depart, len(rows)) if rows[i][3] == 0)
    self.assertLess(drop, release)
    for _, _, a_req, stop_req in rows[drop:release]:
      self.assertEqual(stop_req, 0)
      self.assertLessEqual(a_req, PRE_RELEASE_ACCEL + QUANT)
    self.assertAlmostEqual(rows[release + 2][2], 0.4, delta=QUANT)  # release unchanged from upstream


if __name__ == "__main__":
  unittest.main()
