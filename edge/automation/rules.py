"""Threshold-based automation rules with hysteresis for fan and LED."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from edge.hardware.actuators import ActuatorState
from edge.hardware.sensors import SensorReading


@dataclass
class RuleConfig:
    enabled: bool = True
    temp_high_c: float = 30.0
    temp_low_c: float = 27.0
    light_low_lux: float = 150.0
    light_high_lux: float = 250.0


@dataclass
class AutomationDecision:
    fan: Optional[bool] = None
    led: Optional[bool] = None

    @property
    def has_changes(self) -> bool:
        return self.fan is not None or self.led is not None


class AutomationEngine:
    """Evaluates sensor telemetry against hysteresis thresholds."""

    def __init__(self, rules: RuleConfig) -> None:
        self.rules = rules

    def update_rules(self, rules: RuleConfig) -> None:
        if rules.temp_low_c >= rules.temp_high_c:
            raise ValueError("temp_low_c must be less than temp_high_c")
        if rules.light_low_lux >= rules.light_high_lux:
            raise ValueError("light_low_lux must be less than light_high_lux")
        self.rules = rules

    def evaluate(self, reading: SensorReading, current: ActuatorState) -> AutomationDecision:
        if not self.rules.enabled:
            return AutomationDecision()

        next_fan: Optional[bool] = None
        if reading.temperature >= self.rules.temp_high_c and not current.fan:
            next_fan = True
        elif reading.temperature <= self.rules.temp_low_c and current.fan:
            next_fan = False

        next_led: Optional[bool] = None
        if reading.light_lux is not None:
            if reading.light_lux <= self.rules.light_low_lux and not current.led:
                next_led = True
            elif reading.light_lux >= self.rules.light_high_lux and current.led:
                next_led = False

        return AutomationDecision(fan=next_fan, led=next_led)
