"""Temperature, humidity, and light sensor readers with sanity validation and mock support."""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from edge.config import EdgeSettings

logger = logging.getLogger(__name__)


@dataclass
class SensorReading:
    temperature: float
    humidity: float
    light_lux: Optional[float] = None

    def is_valid(self) -> bool:
        if not (-40.0 <= self.temperature <= 85.0):
            return False
        if not (0.0 <= self.humidity <= 100.0):
            return False
        if self.light_lux is not None and not (0.0 <= self.light_lux <= 100000.0):
            return False
        return True


class BaseSensorReader(ABC):
    @abstractmethod
    def read(self) -> Optional[SensorReading]:
        """Read current environmental values or return None on transient sensor error."""


class MockSensorReader(BaseSensorReader):
    """Deterministic/smooth simulated sensor reader for PC testing and CI."""

    def __init__(self, fixed_reading: Optional[SensorReading] = None) -> None:
        self._fixed = fixed_reading
        self._t0 = time.monotonic()

    def set_reading(self, reading: SensorReading) -> None:
        self._fixed = reading

    def read(self) -> Optional[SensorReading]:
        if self._fixed is not None:
            return self._fixed
        elapsed = time.monotonic() - self._t0
        temp = round(28.5 + 2.5 * math.sin(elapsed / 20.0), 2)
        hum = round(62.0 + 5.0 * math.cos(elapsed / 25.0), 2)
        lux = round(200.0 + 100.0 * math.sin(elapsed / 30.0), 1)
        return SensorReading(temperature=temp, humidity=hum, light_lux=lux)


class BH1750LightSensor:
    """I2C BH1750 ambient light sensor reader (address 0x23)."""

    def __init__(self, bus_id: int = 1, address: int = 0x23) -> None:
        import smbus2

        self._bus = smbus2.SMBus(bus_id)
        self._addr = address

    def read_lux(self) -> Optional[float]:
        try:
            # Continuous High-Res Mode (0x10)
            data = self._bus.read_i2c_block_data(self._addr, 0x10, 2)
            raw = (data[0] << 8) | data[1]
            return round(raw / 1.2, 1)
        except Exception as exc:
            logger.warning("BH1750 read failed: %s", exc)
            return None


class DHT22SensorReader(BaseSensorReader):
    """Reads temperature/humidity from DHT22 and optional light from BH1750."""

    def __init__(self, gpio_pin: int, light_sensor: Optional[BH1750LightSensor] = None) -> None:
        import adafruit_dht
        import board

        pin_obj = getattr(board, f"D{gpio_pin}")
        self._dht = adafruit_dht.DHT22(pin_obj, use_pulseio=False)
        self._light = light_sensor

    def read(self) -> Optional[SensorReading]:
        try:
            temp = float(self._dht.temperature)
            hum = float(self._dht.humidity)
            lux = self._light.read_lux() if self._light else None
            reading = SensorReading(temperature=round(temp, 2), humidity=round(hum, 2), light_lux=lux)
            return reading if reading.is_valid() else None
        except RuntimeError as exc:
            logger.debug("Transient DHT22 read error: %s", exc)
            return None
        except Exception as exc:
            logger.warning("Unexpected DHT22 error: %s", exc)
            return None


class BME280SensorReader(BaseSensorReader):
    """Reads temperature/humidity from I2C BME280 and optional light from BH1750."""

    def __init__(self, light_sensor: Optional[BH1750LightSensor] = None) -> None:
        import board
        from adafruit_bme280 import basic as adafruit_bme280

        i2c = board.I2C()
        self._bme = adafruit_bme280.Adafruit_BME280_I2C(i2c)
        self._light = light_sensor

    def read(self) -> Optional[SensorReading]:
        try:
            temp = float(self._bme.temperature)
            hum = float(self._bme.relative_humidity)
            lux = self._light.read_lux() if self._light else None
            reading = SensorReading(temperature=round(temp, 2), humidity=round(hum, 2), light_lux=lux)
            return reading if reading.is_valid() else None
        except Exception as exc:
            logger.warning("BME280 read failed: %s", exc)
            return None


def build_sensor_reader(settings: EdgeSettings) -> BaseSensorReader:
    if settings.hardware_mode == "mock" or settings.sensor_type == "mock":
        return MockSensorReader()

    light_sensor = None
    if settings.light_sensor_enabled:
        try:
            light_sensor = BH1750LightSensor()
        except Exception as exc:
            logger.warning("BH1750 unavailable (%s); continuing without light sensor.", exc)

    if settings.sensor_type == "bme280":
        return BME280SensorReader(light_sensor=light_sensor)
    return DHT22SensorReader(gpio_pin=settings.dht_pin, light_sensor=light_sensor)
