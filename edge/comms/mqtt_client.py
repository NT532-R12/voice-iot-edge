"""Edge MQTT client with Last Will & Testament (LWT), telemetry/status publish, and command subscription."""

from __future__ import annotations

import json
import logging
import ssl
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import paho.mqtt.client as mqtt

from edge.config import EdgeSettings

logger = logging.getLogger(__name__)


class EdgeMQTTClient:
    """Manages MQTT communication between the Raspberry Pi and Backend."""

    def __init__(
        self,
        settings: EdgeSettings,
        on_command: Callable[[dict[str, Any]], None],
        on_rules: Callable[[dict[str, Any]], None],
    ) -> None:
        self.settings = settings
        self.on_command = on_command
        self.on_rules = on_rules
        self.connected = False
        self._client: Optional[mqtt.Client] = None

    @property
    def _prefix(self) -> str:
        return f"{self.settings.mqtt_topic_prefix}/{self.settings.device_id}"

    def start(self) -> None:
        if not self.settings.mqtt_enabled:
            logger.info("Edge MQTT disabled by configuration.")
            return

        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"smartroom-edge-{self.settings.device_id}",
        )
        if self.settings.mqtt_username:
            client.username_pw_set(self.settings.mqtt_username, self.settings.mqtt_password)
        if self.settings.mqtt_tls:
            client.tls_set(tls_version=ssl.PROTOCOL_TLS)

        lwt_payload = json.dumps(
            {
                "device_id": self.settings.device_id,
                "fan": False,
                "led": False,
                "auto_mode": self.settings.auto_mode_default,
                "inference_mode": self.settings.inference_mode,
                "online": False,
                "source": "lwt",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        client.will_set(f"{self._prefix}/status", payload=lwt_payload, qos=1, retain=True)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message
        client.reconnect_delay_set(min_delay=1, max_delay=30)

        try:
            client.connect_async(
                self.settings.mqtt_broker_host,
                self.settings.mqtt_broker_port,
                keepalive=60,
            )
            client.loop_start()
            self._client = client
        except Exception as exc:
            logger.warning("Failed starting Edge MQTT client: %s", exc)

    def stop(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None
            self.connected = False

    def publish_telemetry(self, payload: dict[str, Any]) -> bool:
        return self._publish(f"{self._prefix}/telemetry", payload, qos=0, retain=False)

    def publish_status(self, payload: dict[str, Any]) -> bool:
        return self._publish(f"{self._prefix}/status", payload, qos=1, retain=True)

    def publish_ack(self, payload: dict[str, Any]) -> bool:
        return self._publish(f"{self._prefix}/ack", payload, qos=1, retain=False)

    def _publish(self, topic: str, payload: dict[str, Any], qos: int, retain: bool) -> bool:
        if self._client is None or not self.connected:
            return False
        info = self._client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=qos, retain=retain)
        return info.rc == mqtt.MQTT_ERR_SUCCESS

    def _on_connect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any) -> None:
        self.connected = True
        client.subscribe([(f"{self._prefix}/command", 1), (f"{self._prefix}/rules", 1)])
        logger.info("Edge connected to MQTT broker %s:%s", self.settings.mqtt_broker_host, self.settings.mqtt_broker_port)

    def _on_disconnect(self, client: mqtt.Client, userdata: Any, disconnect_flags: Any, reason_code: Any, properties: Any) -> None:
        self.connected = False
        logger.warning("Edge disconnected from MQTT broker (rc=%s)", reason_code)

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception as exc:
            logger.warning("Invalid JSON on %s: %s", msg.topic, exc)
            return

        if msg.topic.endswith("/command"):
            self.on_command(payload)
        elif msg.topic.endswith("/rules"):
            self.on_rules(payload)
