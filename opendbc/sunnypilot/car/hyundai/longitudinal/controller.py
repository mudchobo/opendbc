"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import numpy as np
from dataclasses import dataclass

from opendbc.car import structs, DT_CTRL
from opendbc.car.hyundai.values import CarControllerParams, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.longitudinal.helpers import get_car_config, jerk_limited_integrator
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

LongCtrlState = structs.CarControl.Actuators.LongControlState

MIN_JERK = 0.5

# Lead-departure StopReq pre-release (CAN/CAN FD blended).
# Once StopReq goes 1 -> 0, the ESC keeps the car braked for about 1.5 s (1.2-1.9 s logged) before it lets it roll,
# whatever acceleration is requested (seen on a Palisade 2023 HDA II, with openpilot and carrot alike, and still
# about 1 s with the driver on the gas). Dropping StopReq only when the planner releases puts all of that after the decision to go.
# When the radar lead in front pulls away while we are held at standstill, drop StopReq early and keep a brake
# request instead, so the ESC is already releasing by the time the planner lets go.
PRE_RELEASE_V_LEAD = 0.3       # m/s, lead speed that counts as pulling away
PRE_RELEASE_V_LEAD_STOP = 0.1  # m/s, below this the lead has stopped again
PRE_RELEASE_D_GROWTH = 0.15    # m, gap growth since the closest point of this stop
PRE_RELEASE_ACCEL = -1.0       # m/s^2, brake request that holds the car while StopReq is off
PRE_RELEASE_MAX_TIME = 2.0     # s, latch StopReq again if the planner has not released by then


@dataclass
class LongitudinalState:
  desired_accel: float = 0.0
  actual_accel: float = 0.0
  accel_last: float = 0.0
  jerk_upper: float = 0.0
  jerk_lower: float = 0.0
  comfort_band_upper: float = 0.0
  comfort_band_lower: float = 0.0
  stopping: bool = False


class LongitudinalController:
  """Longitudinal controller which gets injected into CarControllerParams."""

  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP) -> None:
    self.CP = CP
    self.CP_SP = CP_SP

    self.tuning = LongitudinalState()
    self.car_config = get_car_config(CP)
    self.long_control_state_last = LongCtrlState.off
    self.stopping_count = 0

    self.accel_cmd = 0.0
    self.desired_accel = 0.0
    self.actual_accel = 0.0
    self.accel_last = 0.0
    self.jerk_upper = 0.0
    self.jerk_lower = 0.0
    self.comfort_band_upper = 0.0
    self.comfort_band_lower = 0.0
    self.stopping = False

    self.pre_release = False
    self.pre_release_frames = 0
    self.pre_release_spent = False
    self.stop_lead_d_min = float('inf')

  @property
  def enabled(self) -> bool:
    return bool(self.CP_SP.flags & (HyundaiFlagsSP.LONG_TUNING_DYNAMIC | HyundaiFlagsSP.LONG_TUNING_PREDICTIVE))

  @property
  def pre_release_allowed(self) -> bool:
    return bool(self.CP.flags & HyundaiFlags.CAN_CANFD_BLENDED)

  def get_stopping_state(self, actuators: structs.CarControl.Actuators) -> None:
    stopping = actuators.longControlState == LongCtrlState.stopping

    # If custom tuning is not enabled, use upstream stopping logic
    if not self.enabled:
      self.stopping = stopping
      self.stopping_count = 0
      return

    # Reset stopping state when not in stopping mode
    if not stopping:
      self.stopping = False
      self.stopping_count = 0
      return

    # When transitioning from off state to stopping
    if self.long_control_state_last == LongCtrlState.off:
      self.stopping = True
      return

    # Keep track of time in stopping state (in control cycles)
    if self.stopping_count > 1 / (DT_CTRL * 5):
      self.stopping = True

    self.stopping_count += 1

  def _reset_pre_release(self) -> None:
    self.pre_release = False
    self.pre_release_frames = 0
    self.pre_release_spent = False
    self.stop_lead_d_min = float('inf')

  def update_pre_release(self, CC: structs.CarControl, CS, lead: structs.LeadData | None) -> None:
    """Drop StopReq early when the radar lead pulls away while we are held at standstill.

    Runs after get_stopping_state and overrides self.stopping (StopReq) while active. Ends when the planner
    releases, and is given up once per stop if the lead stops again, is lost, or the planner has not
    released within PRE_RELEASE_MAX_TIME; the normal latched hold then takes over.
    """
    held = (self.pre_release_allowed and CC.longActive and
            CC.actuators.longControlState == LongCtrlState.stopping and CS.out.standstill)
    if not held:
      if self.pre_release and CC.longActive and CC.actuators.longControlState == LongCtrlState.pid:
        # the planner released while StopReq was already off: climb from zero, as from a latched hold
        self.accel_last = max(self.accel_last, 0.0)
      self._reset_pre_release()
      return

    lead_ok = lead is not None and lead.status and lead.radar
    self.stop_lead_d_min = min(self.stop_lead_d_min, lead.dRel) if lead_ok else float('inf')

    if self.pre_release:
      self.pre_release_frames += 1
      timed_out = self.pre_release_frames * DT_CTRL * 5 > PRE_RELEASE_MAX_TIME
      if not lead_ok or lead.vLead < PRE_RELEASE_V_LEAD_STOP or timed_out:
        self.pre_release = False
        self.pre_release_spent = True
    elif (not self.pre_release_spent and lead_ok and lead.vLead > PRE_RELEASE_V_LEAD and
          lead.dRel - self.stop_lead_d_min > PRE_RELEASE_D_GROWTH):
      self.pre_release = True
      self.pre_release_frames = 0

    if self.pre_release:
      self.stopping = False

  def _calculate_speed_based_jerk_limits(self, velocity: float, long_control_state: LongCtrlState) -> tuple[float, float]:
    """Calculate jerk limits based on vehicle speed according to ISO 15622:2018.

    Args:
        velocity: Current vehicle speed (m/s)
        long_control_state: Current longitudinal control state

    Returns:
        Tuple of (upper_limit, lower_limit) in m/s³
    """

    if long_control_state == LongCtrlState.pid:
      upper_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [2.0, 3.0, 2.0]))
    else:
      upper_limit = 0.5  # Default for non-PID states

    if self.CP_SP.flags & HyundaiFlagsSP.LONG_TUNING_PREDICTIVE:
      lower_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [5.0, 3.5, 3.0]))
    else:
      lower_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [3.5, 3.5, 3.0]))

    return upper_limit, lower_limit

  def _calculate_lookahead_jerk(self, accel_error: float, velocity: float) -> tuple[float, float]:
    """Calculate lookahead jerk needed to reach target acceleration.

    Args:
        accel_error: Difference between target and current acceleration (m/s²)
        velocity: Current vehicle speed (m/s)

    Returns:
        Tuple of (upper_jerk, lower_jerk) in m/s³
    """

    # Time window to reach target acceleration, varies with speed
    future_t_upper = float(np.interp(velocity, self.car_config.lookahead_jerk_bp, self.car_config.lookahead_jerk_upper_v))
    future_t_lower = float(np.interp(velocity, self.car_config.lookahead_jerk_bp, self.car_config.lookahead_jerk_lower_v))

    # Required jerk to reach target acceleration in lookahead window
    j_ego_upper = accel_error / future_t_upper
    j_ego_lower = accel_error / future_t_lower

    jerk_limit = self.car_config.jerk_limits
    j_ego_upper = np.clip(j_ego_upper, -jerk_limit, jerk_limit)
    j_ego_lower = np.clip(j_ego_lower, -jerk_limit, jerk_limit)

    return float(j_ego_upper), float(j_ego_lower)

  def calculate_jerk(self, CC: structs.CarControl, CS, long_control_state: LongCtrlState) -> None:
    """Calculate appropriate jerk limits for smooth acceleration/deceleration.

    Args:
        CC: Car control signals
        CS: Car state
        long_control_state: Current longitudinal control state
    """

    # If custom tuning is disabled, use upstream fixed values
    if not self.enabled:
      jerk_limit = 3.0 if long_control_state == LongCtrlState.pid else 1.0
      self.jerk_upper = jerk_limit
      self.jerk_lower = 5.0
      return

    velocity = CS.out.vEgo
    accel_error = self.accel_cmd - self.accel_last

    # Calculate jerk limits based on speed
    upper_speed_factor, lower_speed_factor = self._calculate_speed_based_jerk_limits(velocity, long_control_state)

    # Apply jerk limits based on tuning approach
    # Predictive tuning uses calculated desired jerk directly
    # Minimal Dynamic tuning applies only a speed based approach
    if self.CP_SP.flags & HyundaiFlagsSP.LONG_TUNING_PREDICTIVE:
      j_ego_upper, j_ego_lower = self._calculate_lookahead_jerk(accel_error, velocity)
      desired_jerk_upper = min(max(j_ego_upper, MIN_JERK), upper_speed_factor)
      desired_jerk_lower = min(max(-j_ego_lower, MIN_JERK), lower_speed_factor)

      self.jerk_upper = desired_jerk_upper
      self.jerk_lower = desired_jerk_lower if not self.CP.radarUnavailable else 5.0
    else:
      self.jerk_upper = upper_speed_factor
      self.jerk_lower = lower_speed_factor

    # Disable jerk when longitudinal control is inactive
    if not CC.longActive:
      self.jerk_upper = 0.0
      self.jerk_lower = 0.0

  def calculate_accel(self, CC: structs.CarControl) -> None:
    """Calculate commanded acceleration using jerk-limited approach.

    Args:
        CC: Car control signals
    """

    # Skip custom processing if tuning is disabled or radar unavailable
    if not self.enabled:
      self.desired_accel = self.accel_cmd
      self.actual_accel = self.accel_cmd
      if self.pre_release:
        self.desired_accel = self.actual_accel = min(self.accel_cmd, PRE_RELEASE_ACCEL)
      return

    # Reset acceleration when control is inactive
    if not CC.longActive:
      self.desired_accel = 0.0
      self.actual_accel = 0.0
      self.accel_last = 0.0
      return

    # StopReq is off ahead of the planner's release: hold with a brake request instead. A step is fine at a
    # standstill, and the request must be there in the same frame StopReq drops.
    if self.pre_release:
      self.desired_accel = PRE_RELEASE_ACCEL
      self.actual_accel = PRE_RELEASE_ACCEL
      self.accel_last = self.actual_accel
      return

    # Force zero acceleration during stopping
    if self.stopping:
      self.desired_accel = 0.0
    else:
      self.desired_accel = float(np.clip(self.accel_cmd, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))

    # Apply jerk-limited integration to get smooth acceleration
    if not self.CP.radarUnavailable:
      self.actual_accel = jerk_limited_integrator(self.desired_accel, self.accel_last, self.jerk_upper, self.jerk_lower)
    else:
      self.actual_accel = self.desired_accel

    self.accel_last = self.actual_accel

  def calculate_comfort_band(self, CC: structs.CarControl, CS) -> None:
    if not self.enabled or not CC.longActive:
      self.comfort_band_upper = 0.0
      self.comfort_band_lower = 0.0
      return

    accel = CS.out.aEgo
    accel_vals = [0.0, 0.3, 0.6, 0.9, 1.2, 2.0]
    decel_vals = [-3.5, -2.5, -1.5, -1.0, -0.5, -0.05]
    comfort_band_vals = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]

    if self.CP_SP.flags & HyundaiFlagsSP.LONG_TUNING_PREDICTIVE:
      self.comfort_band_upper = float(np.interp(accel, accel_vals, comfort_band_vals))
      self.comfort_band_lower = float(np.interp(accel, decel_vals, comfort_band_vals[::-1]))
    else:
      self.comfort_band_upper = float(np.interp(accel, [0.0, 2.0], [0.0, 0.04]))
      self.comfort_band_lower = float(np.interp(accel, [-3.5, -0.05], [0.04, 0.0]))

  def get_tuning_state(self) -> None:
    """Update the tuning state object with current control values.

    External components depend on this state for longitudinal control.
    """

    self.tuning = LongitudinalState(
      desired_accel=self.desired_accel,
      actual_accel=self.actual_accel,
      accel_last=self.accel_last,
      jerk_upper=self.jerk_upper,
      jerk_lower=self.jerk_lower,
      comfort_band_upper=self.comfort_band_upper,
      comfort_band_lower=self.comfort_band_lower,
      stopping=self.stopping,
    )

  def update_longitudinal(self, CC: structs.CarControl, CS, lead: structs.LeadData | None = None) -> None:
    """Update longitudinal control calculations.

    This is the main entry point called externally.

    Args:
        CC: Car control signals including actuators
        CS: Car state information
        lead: radarState.leadOne as forwarded in CarControlSP, for the StopReq pre-release
    """

    actuators = CC.actuators
    long_control_state = actuators.longControlState
    self.accel_cmd = CC.actuators.accel

    self.get_stopping_state(actuators)
    self.update_pre_release(CC, CS, lead)
    self.calculate_jerk(CC, CS, long_control_state)
    self.calculate_accel(CC)
    self.calculate_comfort_band(CC, CS)
    self.get_tuning_state()

    self.long_control_state_last = long_control_state

# TODO-SP Why were we calculating both jerks at once lol
