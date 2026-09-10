import struct

import numpy as np
from opendbc.car import CanBusBase
from opendbc.car.crc import CRC16_XMODEM
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.sunnypilot.car.hyundai.lead_data_ext import LeadData


class CanBus(CanBusBase):
  def __init__(self, CP, fingerprint=None, lka_steering=None) -> None:
    super().__init__(CP, fingerprint)

    if lka_steering is None:
      lka_steering = CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG.value if CP is not None else False

    # On the CAN-FD platforms, the LKAS camera is on both A-CAN and E-CAN. LKA steering cars
    # have a different harness than the LFA steering variants in order to split
    # a different bus, since the steering is done by different ECUs.
    self._a, self._e = 1, 0
    if lka_steering:
      self._a, self._e = 0, 1

    self._a += self.offset
    self._e += self.offset
    self._cam = 2 + self.offset

  @property
  def ECAN(self):
    return self._e

  @property
  def ACAN(self):
    return self._a

  @property
  def CAM(self):
    return self._cam

def create_steering_messages(packer, CP, CAN, enabled, lat_active, apply_torque, frame, torque_fault,
                             left_lane, right_lane, left_lane_depart, right_lane_depart, lkas_icon, vEgo):
  values = {
    "LKA_OptUsmSta": 2,
    "LKA_SysIndReq": lkas_icon,
    "StrTqReqVal": apply_torque,
    "LKA_SysWrn": 0,
    "ActToiSta": 1 if lat_active else 0,
    "LKA_UsmMod": 0,  # hide LKAS settings
    "LKA_RcgSta": 0,
    # can potentially be tuned for better perf [3, 200]. CAN/CAN FD blended cars want a softer gain at low speed
    "Damping_Gain": (50 if vEgo < 29.0576 else 85) if CP.flags & HyundaiFlags.CAN_CANFD_BLENDED else 100,
  }

  ret = []
  if CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG:
    lkas_msg = "LKAS_ALT" if CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG_ALT else "LKAS"
    if CP.openpilotLongitudinalControl:
      if CP.flags & HyundaiFlags.CAN_CANFD_BLENDED:
        ret.append(create_lkas11_can_canfd_blended(packer, CAN, frame, apply_torque, lat_active,
                                                  torque_fault, enabled,
                                                  left_lane, right_lane,
                                                  left_lane_depart, right_lane_depart, vEgo))
      else:
        ret.append(packer.make_can_msg("LFA", CAN.ECAN, values))
    ret.append(packer.make_can_msg(lkas_msg, CAN.ACAN, values))
  else:
    ret.append(packer.make_can_msg("LFA", CAN.ECAN, values))

  return ret


def create_suppress_lfa(packer, CAN, lfa_block_msg, lka_steering_alt):
  suppress_msg = "CAM_0x362" if lka_steering_alt else "CAM_0x2a4"
  msg_bytes = 32 if lka_steering_alt else 24

  values = {f"BYTE{i}": lfa_block_msg[f"BYTE{i}"] for i in range(3, msg_bytes) if i != 7}
  values["COUNTER"] = lfa_block_msg["COUNTER"]
  values["SET_ME_0"] = 0
  values["SET_ME_0_2"] = 0
  values["LEFT_LANE_LINE"] = 0
  values["RIGHT_LANE_LINE"] = 0
  return packer.make_can_msg(suppress_msg, CAN.ACAN, values)

def create_lkas11_can_canfd_blended(packer, CAN, frame, apply_steer, steer_req,
                                   torque_fault, enabled,
                                   left_lane, right_lane,
                                   left_lane_depart, right_lane_depart, vEgo):

  values = {
    "CF_Lkas_LdwsLHWarning": left_lane_depart,
    "CF_Lkas_LdwsRHWarning": right_lane_depart,
    "CR_Lkas_StrToqReq": apply_steer,
    "CF_Lkas_ActToi": steer_req,
    "CF_Lkas_ToiFlt": torque_fault,  # seems to allow actuation on CR_Lkas_StrToqReq
    "CF_Lkas_MsgCount": frame % 0xF,
    "CF_Lkas_FcwOpt_USM": 2 if enabled else 1,
    "CF_Lkas_LdwsActivemode": int(left_lane) + (int(right_lane) << 1),
    "NEW_SIGNAL_1": 0,
    "NEW_SIGNAL_5": 100 if vEgo < 65 else 133,
  }

  checksum = create_checksum_can_canfd_blended(packer, CAN, "LKAS11", values)
  values["CF_Lkas_Chksum"] = checksum

  return packer.make_can_msg("LKAS11", CAN.ECAN, values)

def create_buttons(packer, CP, CAN, cnt, btn):
  values = {
    "COUNTER": cnt,
    "SET_ME_1": 1,
    "CRUISE_BUTTONS": btn,
  }

  bus = CAN.ECAN if CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG else CAN.CAM
  return packer.make_can_msg("CRUISE_BUTTONS", bus, values)


def create_acc_cancel(packer, CP, CAN, cruise_info_copy):
  # CAN FD camera-based SCC requires additional signals to be preserved
  # verbatim from the previous SCC_CONTROL frame to avoid checksum or
  # state validation faults. Classic CAN SCC only validates a subset.
  if CP.flags & HyundaiFlags.CANFD_CAMERA_SCC.value:
    values = {s: cruise_info_copy[s] for s in [
      "COUNTER",
      "CHECKSUM",
      "NEW_SIGNAL_1",
      "MainMode_ACC",
      "ACCMode",
      "ZEROS_9",
      "CRUISE_STANDSTILL",
      "ZEROS_5",
      "DISTANCE_SETTING",
      "VSetDis",
    ]}
  else:
    values = {s: cruise_info_copy[s] for s in [
      "COUNTER",
      "CHECKSUM",
      "ACCMode",
      "VSetDis",
      "CRUISE_STANDSTILL",
    ]}
  values.update({
    "ACCMode": 4,
    "aReqRaw": 0.0,
    "aReqValue": 0.0,
  })
  return packer.make_can_msg("SCC_CONTROL", CAN.ECAN, values)

def create_lfahda_cluster(packer, CAN, enabled, lfa_icon, can_canfd_blended):
  # CAN/CAN FD blended cars use the CAN LFAHDA_MFC message, with different signal names and a checksum.
  # The HDA icon is driven by the stock ADAS ECU there, so we leave it off.
  hda_sig = "HDA_Icon_State" if can_canfd_blended else "HDA_ICON"
  lfa_sig = "LFA_Icon_State" if can_canfd_blended else "LFA_ICON"

  values = {
    hda_sig: 0 if can_canfd_blended else (1 if enabled else 0),
    lfa_sig: lfa_icon,
  }

  if not can_canfd_blended:
    return packer.make_can_msg("LFAHDA_CLUSTER", CAN.ECAN, values)

  values["CHECKSUM"] = create_checksum_can_canfd_blended(packer, CAN, "LFAHDA_MFC", values)
  return packer.make_can_msg("LFAHDA_MFC", CAN.ECAN, values)


def create_acc_control(packer, CAN, enabled, accel_last, accel, stopping, gas_override, set_speed, hud_control,
                       lead_data: LeadData, main_cruise_enabled, tuning):
  jerk = 5
  jn = jerk / 50
  if not enabled or gas_override:
    a_val, a_raw = 0, 0
  else:
    a_raw = accel  # noqa: F841
    a_val = np.clip(accel, accel_last - jn, accel_last + jn)  # noqa: F841

  values = {
    "ACCMode": 0 if not enabled else (2 if gas_override else 1),
    "MainMode_ACC": 1 if main_cruise_enabled else 0,
    "StopReq": 1 if tuning.stopping else 0,
    "aReqValue": tuning.actual_accel,
    "aReqRaw": tuning.actual_accel,
    "VSetDis": set_speed,
    "JerkLowerLimit": tuning.jerk_lower,
    "JerkUpperLimit": tuning.jerk_upper,

    "ACC_ObjDist": int(lead_data.lead_distance),
    "ACC_ObjRelSpd": lead_data.lead_rel_speed,
    "ObjValid": int(not lead_data.lead_visible),
    "SCC_ObjSta": 0 if not (enabled and lead_data.lead_visible) else (1 if gas_override else 2),
    "SET_ME_2": 0x4,
    "SET_ME_3": 0x3,
    "SET_ME_TMP_64": 0x64,
    "DISTANCE_SETTING": hud_control.leadDistanceBars,
  }

  return packer.make_can_msg("SCC_CONTROL", CAN.ECAN, values)


def create_spas_messages(packer, CAN, left_blink, right_blink):
  ret = []

  values = {
  }
  ret.append(packer.make_can_msg("SPAS1", CAN.ECAN, values))

  blink = 0
  if left_blink:
    blink = 3
  elif right_blink:
    blink = 4
  values = {
    "BLINKER_CONTROL": blink,
  }
  ret.append(packer.make_can_msg("SPAS2", CAN.ECAN, values))

  return ret


def create_fca_warning_light(packer, CAN, frame):
  ret = []

  if frame % 2 == 0:
    values = {
      'AEB_SETTING': 0x1,  # show AEB disabled icon
      'SET_ME_2': 0x2,
      'SET_ME_FF': 0xff,
      'SET_ME_FC': 0xfc,
      'SET_ME_9': 0x9,
    }
    ret.append(packer.make_can_msg("ADRV_0x160", CAN.ECAN, values))
  return ret


# CAN/CAN FD blended: stock ADAS Driving ECU ADRV_0x51 bytes 3-31, copied from a live Palisade frame (in drive, parking
# brake just released, brake held) recorded 0.2 s before the front radar started filling 0x210-0x21F. Byte 3 is 0x08
# while parked and 0x09 once the car is in a forward gear with the parking brake released; the radar began reporting
# tracks right after that change. In stock frames bytes 4-6 wander slightly and bytes 14-20 change once the brake is
# released, which is not mirrored. Ported from mudchobo/carrotpilot's radar keep-alive experiment.
ADRV_0x51_BLENDED_PAYLOAD = bytes.fromhex("0905006100000000000020ffff000080ff03e0ff0000401f0050000000")
ADRV_0x51_STATE_PARKED = 0x08
ADRV_0x51_STATE_DRIVE_READY = 0x09


def create_adrv_0x51_can_canfd_blended(packer, CAN, drive_ready: bool):
  # The blended DBC registers no CAN FD checksum, so the packer only supplies the 8-bit counter and the HKG CAN FD
  # CRC16 over the finished frame is filled in here; it was left zero before.
  addr, dat, bus = packer.make_can_msg("ADRV_0x51", CAN.ACAN, {})
  dat = bytearray(dat)
  dat[3:] = ADRV_0x51_BLENDED_PAYLOAD
  dat[3] = ADRV_0x51_STATE_DRIVE_READY if drive_ready else ADRV_0x51_STATE_PARKED
  struct.pack_into("<H", dat, 0, hkg_can_fd_checksum(addr, None, dat))
  return addr, bytes(dat), bus


def create_adrv_messages(packer, CAN, frame, can_canfd_blended, drive_ready=False):
  # messages needed to car happy after disabling
  # the ADAS Driving ECU to do longitudinal control

  ret = []

  if can_canfd_blended:
    ret.append(create_adrv_0x51_can_canfd_blended(packer, CAN, drive_ready))
  else:
    values = {
    }
    ret.append(packer.make_can_msg("ADRV_0x51", CAN.ACAN, values))

  if not can_canfd_blended:
    # the stock radar keeps sending FCA/AEB messages on CAN/CAN FD blended cars
    ret.extend(create_fca_warning_light(packer, CAN, frame))

    if frame % 5 == 0:
      values = {
        'SET_ME_1C': 0x1c,
        'SET_ME_FF': 0xff,
        'SET_ME_TMP_F': 0xf,
        'SET_ME_TMP_F_2': 0xf,
      }
      ret.append(packer.make_can_msg("ADRV_0x1ea", CAN.ECAN, values))

      values = {
        'SET_ME_E1': 0xe1,
        'SET_ME_3A': 0x3a,
      }
      ret.append(packer.make_can_msg("ADRV_0x200", CAN.ECAN, values))

    if frame % 20 == 0:
      values = {
        'SET_ME_15': 0x15,
      }
      ret.append(packer.make_can_msg("ADRV_0x345", CAN.ECAN, values))

    if frame % 100 == 0:
      values = {
        'SET_ME_22': 0x22,
        'SET_ME_41': 0x41,
      }
      ret.append(packer.make_can_msg("ADRV_0x1da", CAN.ECAN, values))

  return ret

# (message, transmit every N 100 Hz frames, constant values), sent on CAN/CAN FD blended cars while the ADAS Driving ECU is
# disabled. RADAR_0x398 bytes 4-6 are 40 61 01 in every stock frame recorded (parked, in drive, moving); the earlier
# 80 5D 00 was never seen from the stock ECU.
RADAR_AUX_MESSAGES = (
  ("RADAR_0x363", 2, {"FCA_ESA": 1}),
  ("RADAR_0x398", 5, {"BYTE4": 0x40, "BYTE5": 0x61, "BYTE6": 0x01}),
  ("RADAR_0x399", 5, {"BYTE2": 0x02}),
  ("RADAR_0x39a", 5, {"BYTE7": 0xFF}),
  ("RADAR_0x39b", 5, {}),
  ("RADAR_0x39c", 5, {"BYTE5": 0xE0, "BYTE6": 0x79}),
  ("RADAR_0x43a", 20, {"BYTE2": 0x07}),
)
# Counters stay in 0-14 as before, but now advance by one per transmitted frame. frame % 0xF jumped 0, 5, 10 on the
# messages sent every 5th frame.
RADAR_AUX_COUNTER_MOD = 0xF


def create_radar_aux_messages(packer, CAN, frame, counters: dict[str, int]):
  ret = []

  for name, step, constants in RADAR_AUX_MESSAGES:
    if frame % step == 0:
      counter = counters.get(name, 0)
      counters[name] = (counter + 1) % RADAR_AUX_COUNTER_MOD
      values = {**constants, "COUNTER": counter}
      values["CHECKSUM"] = create_checksum_can_canfd_blended(packer, CAN, name, values)
      ret.append(packer.make_can_msg(name, CAN.ECAN, values))

  return ret

def create_checksum_can_canfd_blended(packer, CAN, addr, values):
  dat = packer.make_can_msg(addr, CAN.ECAN, values)[1]
  dat = dat[1:8]
  checksum = hyundai_checksum(dat)

  return checksum

def hkg_can_fd_checksum(address: int, sig, d: bytearray) -> int:
  crc = 0
  for i in range(2, len(d)):
    crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ d[i]]) & 0xFFFF
  crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ ((address >> 0) & 0xFF)]) & 0xFFFF
  crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ ((address >> 8) & 0xFF)]) & 0xFFFF
  if len(d) == 8:
    crc ^= 0x5F29
  elif len(d) == 16:
    crc ^= 0x041D
  elif len(d) == 24:
    crc ^= 0x819D
  elif len(d) == 32:
    crc ^= 0x9F5B
  return crc
