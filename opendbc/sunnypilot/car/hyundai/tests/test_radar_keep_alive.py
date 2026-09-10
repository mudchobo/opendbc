import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai import hyundaicanfd
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.car.hyundai.hyundaicanfd import ADRV_0x51_BLENDED_PAYLOAD, ADRV_0x51_STATE_DRIVE_READY, ADRV_0x51_STATE_PARKED, \
                                             RADAR_AUX_COUNTER_MOD, RADAR_AUX_MESSAGES, CanBus
from opendbc.car.hyundai.values import CAR, DBC, HyundaiFlags

PLATFORM = CAR.HYUNDAI_PALISADE_2023
BLENDED_DBC = DBC[PLATFORM][Bus.pt]
CANFD_DBC = "hyundai_canfd_generated"  # registers the HKG CAN FD CRC16, unlike the blended DBC
ADRV_0x51_ADDR = 0x51
GearShifter = structs.CarState.GearShifter


def blended_cp() -> structs.CarParams:
  CP = structs.CarParams()
  CP.flags = int(HyundaiFlags.CAN_CANFD_BLENDED | HyundaiFlags.CANFD_LKA_STEER_MSG)
  return CP


class TestAdrv0x51Blended(unittest.TestCase):
  def setUp(self):
    self.packer = CANPacker(BLENDED_DBC)
    self.CAN = CanBus(blended_cp())

  def _adrv(self, drive_ready: bool):
    msgs = hyundaicanfd.create_adrv_messages(self.packer, self.CAN, 0, True, drive_ready)
    self.assertEqual(len(msgs), 1)
    return msgs[0]

  def test_stock_payload_and_state_byte(self):
    for drive_ready, state in ((False, ADRV_0x51_STATE_PARKED), (True, ADRV_0x51_STATE_DRIVE_READY)):
      addr, dat, bus = self._adrv(drive_ready)
      self.assertEqual((addr, bus, len(dat)), (ADRV_0x51_ADDR, self.CAN.ACAN, 32))
      self.assertEqual(dat[3], state)
      self.assertEqual(dat[4:], ADRV_0x51_BLENDED_PAYLOAD[1:])

  def test_crc_and_counter_pass_a_canfd_parser(self):
    # a parser built from the CAN FD DBC checks the HKG CRC16 and that the 8-bit counter advances by one
    parser = CANParser(CANFD_DBC, [("ADRV_0x51", 0)], self.CAN.ACAN)
    counters = []
    for i in range(300):  # past the 8-bit counter wrap
      addr, dat, bus = self._adrv(drive_ready=i % 2 == 0)
      counters.append(dat[2])
      updated = parser.update([(int(i * DT_CTRL * 1e9), [(addr, dat, bus)])])
      self.assertIn(ADRV_0x51_ADDR, updated, f"frame {i} rejected")
    self.assertTrue(parser.can_valid)
    self.assertEqual(counters[:3], [0, 1, 2])
    self.assertEqual(counters[256], 0)

  def test_bad_crc_is_rejected(self):
    addr, dat, bus = self._adrv(drive_ready=True)
    dat = bytearray(dat)
    dat[0] ^= 0xFF
    parser = CANParser(CANFD_DBC, [("ADRV_0x51", 0)], self.CAN.ACAN)
    self.assertNotIn(ADRV_0x51_ADDR, parser.update([(0, [(addr, bytes(dat), bus)])]))

  def test_non_blended_frame_unchanged(self):
    CP = structs.CarParams()
    CP.flags = int(HyundaiFlags.CANFD | HyundaiFlags.CANFD_LKA_STEER_MSG)
    CAN = CanBus(CP)
    sent = hyundaicanfd.create_adrv_messages(CANPacker(CANFD_DBC), CAN, 0, False)[0]
    expected = CANPacker(CANFD_DBC).make_can_msg("ADRV_0x51", CAN.ACAN, {})
    self.assertEqual(sent, expected)


class TestRadarAuxBlended(unittest.TestCase):
  def setUp(self):
    self.packer = CANPacker(BLENDED_DBC)
    self.CAN = CanBus(blended_cp())
    self.names = {name: self.packer.dbc.name_to_msg[name].address for name, _, _ in RADAR_AUX_MESSAGES}

  def _run(self, frames: int) -> dict[str, list[bytes]]:
    counters: dict[str, int] = {}
    sent: dict[str, list[bytes]] = {name: [] for name in self.names}
    addr_to_name = {addr: name for name, addr in self.names.items()}
    for frame in range(frames):
      for addr, dat, bus in hyundaicanfd.create_radar_aux_messages(self.packer, self.CAN, frame, counters):
        self.assertEqual(bus, self.CAN.ECAN)
        sent[addr_to_name[addr]].append(dat)
    return sent

  def test_rates(self):
    sent = self._run(100)
    for name, step, _ in RADAR_AUX_MESSAGES:
      self.assertEqual(len(sent[name]), 100 // step, name)

  def test_counters_advance_by_one_per_frame(self):
    sent = self._run(400)
    for name, _, _ in RADAR_AUX_MESSAGES:
      counters = [dat[1] >> 4 for dat in sent[name]]
      expected = [i % RADAR_AUX_COUNTER_MOD for i in range(len(counters))]
      self.assertEqual(counters, expected, name)

  def test_checksums(self):
    for name, dats in self._run(100).items():
      for dat in dats:
        self.assertEqual(dat[0], hyundai_checksum(dat[1:8]), name)

  def test_radar_0x398_matches_stock(self):
    for dat in self._run(20)["RADAR_0x398"]:
      self.assertEqual(dat[4:7], bytes([0x40, 0x61, 0x01]))


class TestCarControllerDriveReady(unittest.TestCase):
  """ADRV_0x51 byte 3 follows the gear and parking brake when openpilot runs longitudinal on the blended car."""

  def setUp(self):
    fingerprint = gen_empty_fingerprint()
    fingerprint[2][0x50] = 16  # CAN FD steering message on the camera bus, as on the real harness
    CarInterface = interfaces[PLATFORM]
    CP = CarInterface.get_params(PLATFORM, fingerprint, [], alpha_long=True, is_release=False, docs=False)
    CP_SP = CarInterface.get_params_sp(CP, PLATFORM, fingerprint, [], alpha_long=True, is_release_sp=False, docs=False)
    self.assertTrue(CP.openpilotLongitudinalControl)
    self.CI = CarInterface(CP, CP_SP)
    self.CAN = CanBus(CP)
    self.now_nanos = 0

  def _state_byte(self, gear, parking_brake: bool) -> int:
    self.CI.update([])
    self.CI.CS.out.gearShifter = gear
    self.CI.CS.out.parkingBrake = parking_brake
    _, can_sends = self.CI.apply(structs.CarControl().as_reader(), structs.CarControlSP(), self.now_nanos)
    self.now_nanos += int(DT_CTRL * 1e9)
    adrv = [dat for addr, dat, bus in can_sends if addr == ADRV_0x51_ADDR and bus == self.CAN.ACAN]
    self.assertEqual(len(adrv), 1)
    return adrv[0][3]

  def test_state_byte(self):
    cases = [
      (GearShifter.park, False, ADRV_0x51_STATE_PARKED),
      (GearShifter.reverse, False, ADRV_0x51_STATE_PARKED),
      (GearShifter.neutral, False, ADRV_0x51_STATE_PARKED),
      (GearShifter.unknown, False, ADRV_0x51_STATE_PARKED),
      (GearShifter.drive, True, ADRV_0x51_STATE_PARKED),
      (GearShifter.drive, False, ADRV_0x51_STATE_DRIVE_READY),
      (GearShifter.sport, False, ADRV_0x51_STATE_DRIVE_READY),
    ]
    for gear, parking_brake, expected in cases:
      with self.subTest(gear=gear, parking_brake=parking_brake):
        self.assertEqual(self._state_byte(gear, parking_brake), expected)


if __name__ == "__main__":
  unittest.main()
