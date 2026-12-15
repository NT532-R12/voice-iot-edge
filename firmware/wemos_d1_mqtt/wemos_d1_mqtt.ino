/*
 * Wemos D1 (ESP8266) MQTT Actuator & LCD Display Node
 * - Controls 2 LEDs (room lights) on D5 (GPIO14) and D6 (GPIO12)
 * - Controls LCD 1602 I2C (simulating Air Conditioner) on D2 (SDA) and D1 (SCL)
 * - Subscribes to Raspberry Pi Edge topics:
 *     - smartroom/<device_id>/status
 *     - smartroom/<device_id>/telemetry
 * - Publishes hardware execution state back for Digital Twin:
 *     - smartroom/<device_id>/hardware_ack
 *
 * Required Libraries (Arduino IDE Library Manager):
 *   1. PubSubClient (by Nick O'Leary)
 *   2. ArduinoJson (v7.x; if using v6.x, replace JsonDocument with StaticJsonDocument<512>)
 *   3. LiquidCrystal_I2C (by Frank de Brabander)
 */

#include <ESP8266WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// ===================== CONFIGURATION =====================
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// IP of Raspberry Pi (or Server) running Mosquitto MQTT Broker
const char* MQTT_HOST     = "172.16.1.248";
const int   MQTT_PORT     = 1883;
const char* MQTT_USER     = "";  // Leave empty if broker allows anonymous
const char* MQTT_PASS     = "";

const char* DEVICE_ID     = "room-01";
const char* TOPIC_PREFIX  = "smartroom";

// Pin mapping (Wemos D1 Mini / R1)
const int LED1_PIN = D5;  // GPIO14 - Room Light 1
const int LED2_PIN = D6;  // GPIO12 - Room Light 2

// Common I2C addresses for LCD 1602: 0x27 or 0x3F
LiquidCrystal_I2C lcd(0x27, 16, 2);
// =========================================================

WiFiClient espClient;
PubSubClient mqtt(espClient);

String topicStatus;
String topicTelemetry;
String topicHardwareAck;

bool ledState = false;
bool acState = false;
float currentTempC = NAN;
String lastSource = "INIT";

unsigned long lastReconnectAttempt = 0;

void updateLCD() {
  char line0[17];
  char line1[17];

  if (isnan(currentTempC)) {
    snprintf(line0, sizeof(line0), "AC:%-3s  T:--.-C", acState ? "ON" : "OFF");
  } else {
    snprintf(line0, sizeof(line0), "AC:%-3s  T:%4.1fC", acState ? "ON" : "OFF", currentTempC);
  }

  String src = lastSource;
  src.toUpperCase();
  if (src.length() > 6) {
    src = src.substring(0, 6);
  }
  snprintf(line1, sizeof(line1), "LED:%-3s [%-6s]", ledState ? "ON" : "OFF", src.c_str());

  lcd.setCursor(0, 0);
  lcd.print(line0);
  lcd.setCursor(0, 1);
  lcd.print(line1);
}

void applyOutputs() {
  digitalWrite(LED1_PIN, ledState ? HIGH : LOW);
  digitalWrite(LED2_PIN, ledState ? HIGH : LOW);
  updateLCD();
}

void publishHardwareAck() {
  if (!mqtt.connected()) return;

  JsonDocument doc;
  doc["device_id"] = DEVICE_ID;
  doc["hardware"]  = "wemos-d1";
  doc["led1"]      = ledState;
  doc["led2"]      = ledState;
  doc["ac"]        = acState;
  doc["online"]    = true;
  doc["source"]    = lastSource;

  char buffer[256];
  size_t len = serializeJson(doc, buffer, sizeof(buffer));
  mqtt.publish(topicHardwareAck.c_str(), (const uint8_t*)buffer, len, true);
}

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  String topicStr(topic);

  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, payload, length);
  if (err) {
    Serial.print("[MQTT] JSON parse error: ");
    Serial.println(err.c_str());
    return;
  }

  if (topicStr == topicStatus) {
    bool changed = false;

    if (!doc["led"].isNull()) {
      bool nextLed = doc["led"].as<bool>();
      if (nextLed != ledState) changed = true;
      ledState = nextLed;
    }

    if (!doc["fan"].isNull()) {
      bool nextAc = doc["fan"].as<bool>();
      if (nextAc != acState) changed = true;
      acState = nextAc;
    }

    if (!doc["source"].isNull()) {
      lastSource = doc["source"].as<String>();
    }

    Serial.printf("[STATUS] LED=%s | AC(fan)=%s | source=%s\n",
                  ledState ? "ON" : "OFF",
                  acState ? "ON" : "OFF",
                  lastSource.c_str());

    applyOutputs();
    if (changed || lastSource == "voice") {
      publishHardwareAck();
    }
  } else if (topicStr == topicTelemetry) {
    if (!doc["temperature_c"].isNull()) {
      currentTempC = doc["temperature_c"].as<float>();
      updateLCD();
    }
  }
}

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.printf("[WiFi] Connecting to %s", WIFI_SSID);
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("WiFi connecting");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.printf("\n[WiFi] Connected! IP: %s\n", WiFi.localIP().toString().c_str());
  lcd.setCursor(0, 1);
  lcd.print(WiFi.localIP());
  delay(1000);
}

bool reconnectMqtt() {
  String clientId = String("wemos-d1-") + DEVICE_ID + "-" + String(ESP.getChipId(), HEX);
  Serial.printf("[MQTT] Connecting to %s:%d...\n", MQTT_HOST, MQTT_PORT);

  bool ok;
  if (strlen(MQTT_USER) > 0) {
    ok = mqtt.connect(clientId.c_str(), MQTT_USER, MQTT_PASS);
  } else {
    ok = mqtt.connect(clientId.c_str());
  }

  if (ok) {
    Serial.println("[MQTT] Connected!");
    mqtt.subscribe(topicStatus.c_str(), 1);
    mqtt.subscribe(topicTelemetry.c_str(), 0);
    Serial.printf("[MQTT] Subscribed:\n  - %s\n  - %s\n",
                  topicStatus.c_str(), topicTelemetry.c_str());
    publishHardwareAck();
    applyOutputs();
  } else {
    Serial.printf("[MQTT] Failed, rc=%d\n", mqtt.state());
  }
  return ok;
}

void setup() {
  Serial.begin(115200);
  delay(100);

  pinMode(LED1_PIN, OUTPUT);
  pinMode(LED2_PIN, OUTPUT);
  digitalWrite(LED1_PIN, LOW);
  digitalWrite(LED2_PIN, LOW);

  // I2C on Wemos D1: SDA = D2 (GPIO4), SCL = D1 (GPIO5)
  Wire.begin(D2, D1);
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("SmartRoom Edge");
  lcd.setCursor(0, 1);
  lcd.print("Booting...");

  topicStatus      = String(TOPIC_PREFIX) + "/" + DEVICE_ID + "/status";
  topicTelemetry   = String(TOPIC_PREFIX) + "/" + DEVICE_ID + "/telemetry";
  topicHardwareAck = String(TOPIC_PREFIX) + "/" + DEVICE_ID + "/hardware_ack";

  connectWiFi();

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(1024);
  mqtt.setCallback(onMqttMessage);
  reconnectMqtt();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  if (!mqtt.connected()) {
    unsigned long now = millis();
    if (now - lastReconnectAttempt > 5000) {
      lastReconnectAttempt = now;
      if (reconnectMqtt()) {
        lastReconnectAttempt = 0;
      }
    }
  } else {
    mqtt.loop();
  }
}
