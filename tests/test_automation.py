"""Unit tests for threshold-based automation with hysteresis."""

from edge.automation.rules import AutomationEngine, RuleConfig
from edge.hardware.actuators import ActuatorState
from edge.hardware.sensors import SensorReading


def test_fan_hysteresis():
    engine = AutomationEngine(RuleConfig(enabled=True, temp_high_c=30.0, temp_low_c=27.0))

    # Below high threshold -> no change
    d1 = engine.evaluate(SensorReading(temperature=29.0, humidity=60.0), ActuatorState(fan=False))
    assert d1.fan is None

    # Reaches high threshold -> turns ON
    d2 = engine.evaluate(SensorReading(temperature=30.5, humidity=60.0), ActuatorState(fan=False))
    assert d2.fan is True

    # Inside hysteresis band (28.0°C) -> stays ON
    d3 = engine.evaluate(SensorReading(temperature=28.0, humidity=60.0), ActuatorState(fan=True))
    assert d3.fan is None

    # Drops to low threshold -> turns OFF
    d4 = engine.evaluate(SensorReading(temperature=26.8, humidity=60.0), ActuatorState(fan=True))
    assert d4.fan is False


def test_light_hysteresis_and_disabled():
    engine = AutomationEngine(RuleConfig(enabled=True, light_low_lux=150.0, light_high_lux=250.0))

    d_on = engine.evaluate(SensorReading(temperature=25.0, humidity=55.0, light_lux=100.0), ActuatorState(led=False))
    assert d_on.led is True

    d_hold = engine.evaluate(SensorReading(temperature=25.0, humidity=55.0, light_lux=200.0), ActuatorState(led=True))
    assert d_hold.led is None

    d_off = engine.evaluate(SensorReading(temperature=25.0, humidity=55.0, light_lux=260.0), ActuatorState(led=True))
    assert d_off.led is False

    engine.rules.enabled = False
    d_disabled = engine.evaluate(SensorReading(temperature=35.0, humidity=70.0, light_lux=10.0), ActuatorState())
    assert not d_disabled.has_changes
