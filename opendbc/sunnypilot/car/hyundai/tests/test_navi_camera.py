import math
import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, DT_CTRL, gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.hyundai.values import CAR, DBC
from opendbc.sunnypilot.car.hyundai.navi_camera import MATCH_BEHIND, OFFSET_SCALE, WARNING_LEAD, NaviCamera, decode_camera

PLATFORM = CAR.HYUNDAI_PALISADE_2023
BLENDED_DBC = DBC[PLATFORM][Bus.pt]
ECAN = 1
FIXED, SIGNAL, BOX, MOBILE_ZONE, BUMP = 0, 1, 2, 3, 6
V_EGO = 15.


def preview_value(limit: int, kind: int = FIXED) -> int:
  return (limit // 5 + 1) << 4 | kind


class TestDecodeCamera(unittest.TestCase):
  def test_kinds(self):
    for kind in (FIXED, SIGNAL, BOX):
      self.assertEqual(decode_camera(preview_value(60, kind), 500), 60)
    for kind in (MOBILE_ZONE, BUMP, 7, 9):
      self.assertEqual(decode_camera(preview_value(60, kind), 500), 0)

  def test_invalid(self):
    for value, offset in ((0, 500), (0xFFFFFFFF, 500), (preview_value(50), 0), (preview_value(50), 8191)):
      self.assertEqual(decode_camera(value, offset), 0)


class TestNaviCamera(unittest.TestCase):
  def setUp(self):
    self.packer = CANPacker(BLENDED_DBC)
    self.cp = CANParser(BLENDED_DBC, [("NAVI_PROLONG", math.nan), ("Navi_HU", 5)], ECAN)
    self.camera = NaviCamera()
    self.frame = 0
    self.limit, self.warning = 50, False
    self.navi_alive = True

  def step(self, previews=()):
    msgs = [self.packer.make_can_msg("NAVI_PROLONG", ECAN, {"PROLONG_VALUE": value, "PROLONG_OFFSET": offset, "PROLONG_PROFILE_TYPE": profile})
            for value, offset, profile in previews]
    if self.navi_alive and self.frame % 20 == 0:
      msgs.append(self.packer.make_can_msg("Navi_HU", ECAN, {"SpeedLim_Nav_Clu": self.limit, "SpeedLim_Nav_Cam": self.warning}))
    self.frame += 1
    self.cp.update([(int(self.frame * DT_CTRL * 1e9), msgs)])
    return self.camera.update(self.cp, V_EGO)

  def drive(self, meters: float):
    for _ in range(round(meters / (V_EGO * DT_CTRL))):
      ret = self.step()
    return ret

  def warn(self, limit: int):
    self.limit, self.warning = limit, True
    return self.drive(3.)  # one Navi_HU period

  def test_no_warning_no_camera(self):
    # a preview or the road's own limit never reports a camera
    self.step([(preview_value(50), 400, 16)])
    self.assertEqual(self.drive(600.), (0, 0.))

  def test_matched_distance(self):
    self.step([(preview_value(50), 1000, 16)])
    self.drive(700.)
    limit, distance = self.warn(50)
    self.assertEqual(limit, 50)
    self.assertAlmostEqual(distance, 1000 * OFFSET_SCALE - 703, delta=1.)
    self.assertAlmostEqual(self.drive(100.)[1], distance - 100, delta=1.)
    # held at 0 behind the camera until the warning ends
    self.assertEqual(self.drive(distance), (50, 0.))
    self.warning = False
    self.assertEqual(self.drive(3.), (0, 0.))

  def test_several_previews_in_one_update(self):
    self.step([(preview_value(60), 300, 16), (preview_value(50), 280, 16), (preview_value(50), 250, 1)])
    self.assertAlmostEqual(self.warn(50)[1], 280 * OFFSET_SCALE - 3, delta=1.)

  def test_unmatched_uses_the_usual_distance(self):
    self.drive(10.)
    for preview in ((preview_value(60), 300, 16), (preview_value(50), 900, 16), (preview_value(50, MOBILE_ZONE), 200, 16)):
      self.step([preview])
    limit, distance = self.warn(50)
    self.assertEqual(limit, 50)
    self.assertAlmostEqual(distance, 50 * WARNING_LEAD, delta=3.)

  def test_late_preview_replaces_the_usual_distance(self):
    self.drive(10.)
    self.warn(50)
    self.step([(preview_value(50), 200, 16)])
    self.assertAlmostEqual(self.step()[1], 200 * OFFSET_SCALE, delta=1.)

  def test_passed_camera_is_not_matched(self):
    self.step([(preview_value(50), 100, 16)])
    self.drive(100. + MATCH_BEHIND)
    self.assertAlmostEqual(self.warn(50)[1], 50 * WARNING_LEAD, delta=3.)

  def test_started_during_a_warning(self):
    self.assertEqual(self.warn(30), (30, 0.))

  def test_next_camera_with_another_limit(self):
    self.drive(10.)
    self.warn(60)
    self.drive(200.)
    limit, distance = self.warn(50)
    self.assertEqual(limit, 50)
    self.assertAlmostEqual(distance, 50 * WARNING_LEAD, delta=3.)

  def test_navigation_silent(self):
    self.drive(10.)
    self.assertEqual(self.warn(50)[0], 50)
    self.navi_alive = False
    self.assertEqual(self.drive(V_EGO * 0.7)[0], 50)
    self.assertEqual(self.drive(V_EGO * 0.5), (0, 0.))

  def test_invalid_limit(self):
    self.drive(10.)
    for limit in (0, 255):
      self.assertEqual(self.warn(limit), (0, 0.))


class TestCarStateNaviCamera(unittest.TestCase):
  def _update(self, platform, msgs):
    CarInterface = interfaces[platform]
    fingerprint = gen_empty_fingerprint()
    CP = CarInterface.get_params(platform, fingerprint, [], True, False, False)
    CP_SP = CarInterface.get_params_sp(CP, platform, fingerprint, [], True, False, False)
    CI = CarInterface(CP, CP_SP)
    for i in range(1, 30):
      CS, CS_SP = CI.update([(int(i * DT_CTRL * 1e9), msgs)])
    return CI, CS_SP

  def test_blended(self):
    packer = CANPacker(BLENDED_DBC)
    msgs = [packer.make_can_msg("Navi_HU", bus, {"SpeedLim_Nav_Clu": 50, "SpeedLim_Nav_Cam": 1}) for bus in range(8)]
    CI, CS_SP = self._update(PLATFORM, msgs)
    self.assertAlmostEqual(CS_SP.naviCameraLimit, 50 * (CV.KPH_TO_MS if CI.CS.is_metric else CV.MPH_TO_MS), places=4)
    # silence on NAVI_PROLONG is normal
    prolong = CI.can_parsers[Bus.pt].dbc.name_to_msg["NAVI_PROLONG"].address
    self.assertTrue(CI.can_parsers[Bus.pt].message_states[prolong].ignore_alive)

  def test_other_hyundai_unchanged(self):
    _, CS_SP = self._update(CAR.HYUNDAI_SONATA, [])
    self.assertEqual((CS_SP.naviCameraLimit, CS_SP.naviCameraDistance), (0., 0.))


if __name__ == "__main__":
  unittest.main()
