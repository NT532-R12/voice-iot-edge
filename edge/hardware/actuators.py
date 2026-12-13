"""Safe GPIO actuator controller for DC Fan (via MOSFET/Relay) and LED."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from edge.config import EdgeSettings

logger = logging.getLogger(__name__)


@dataclass
class ActuatorState:
    fan: bool = False
    led: bool = False


class BaseActuatorController(ABC):
    @abstractmethod
    def set_fan(self, state: bool) -> None: ...

    @abstractmethod
    def set_led(self, state: bool) -> None: ...

    @abstractmethod
    def get_state(self) -> ActuatorState: ...

    def set_device(self, target: str, state: bool) -> None:
        if target == "fan":
            self.set_fan(state)
        elif target == "led":
            self.set_led(state)
        elif target == "all":
            self.set_fan(state)
            self.set_led(state)
        else:
            raise ValueError(f"Unsupported actuator target: {target}")

    def cleanup(self) -> None:
        pass


class MockActuatorController(BaseActuatorController):
    """In-memory actuator controller for development and automated testing."""

    def __init__(self) -> None:
        self._state = ActuatorState()

    def set_fan(self, state: bool) -> None:
        self._state.fan = bool(state)
        logger.info("[MOCK GPIO] FAN -> %s", "ON" if self._state.fan else "OFF")

    def set_led(self, state: bool) -> None:
        self._state.led = bool(state)
        logger.info("[MOCK GPIO] LED -> %s", "ON" if self._state.led else "OFF")

    def get_state(self) -> ActuatorState:
        return ActuatorState(fan=self._state.fan, led=self._state.led)


class GPIOActuatorController(BaseActuatorController):
    """Controls Fan and LED via gpiozero OutputDevice with safe OFF startup."""

    def __init__(self, fan_pin: int, led_pin: int, active_low: bool = False) -> None:
        from gpiozero import OutputDevice

        active_high = not active_low
        self._fan = OutputDevice(fan_pin, active_high=active_high, initial_value=False)
        self._led = OutputDevice(led_pin, active_high=active_high, initial_value=False)
        self._state = ActuatorState(fan=False, led=False)

    def set_fan(self, state: bool) -> None:
        if state:
            self._fan.on()
        else:
            self._fan.off()
        self._state.fan = bool(state)

    def set_led(self, state: bool) -> None:
        if state:
            self._led.on()
        else:
            self._led.off()
        self._state.led = bool(state)

    def get_state(self) -> ActuatorState:
        return ActuatorState(fan=self._state.fan, led=self._state.led)

    def cleanup(self) -> None:
        self._fan.off()
        self._led.off()
        self._fan.close()
        self._led.close()


def build_actuator_controller(settings: EdgeSettings) -> BaseActuatorController:
    if settings.hardware_mode == "mock":
        return MockActuatorController()
    return GPIOActuatorController(
        fan_pin=settings.fan_pin,
        led_pin=settings.led_pin,
        active_low=settings.active_low_relay,
    )
