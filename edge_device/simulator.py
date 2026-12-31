"""
Edge Device Simulator - Minimal Hardware Configuration
========================================================
Simulates:
  - HC-SR04 Ultrasonic Ranging Sensor (Trig: GPIO 5, Echo: GPIO 18)
  - BH1750 Ambient Light Sensor (I2C SDA: 21, SCL: 22)
  - Active Buzzer (GPIO 23 direct drive)
  - Autonomous local threshold alerts (fires locally if distance < 25cm or lux < 30lx)
  - Remote alert command listener (alert/<device_id>)
"""

import time
import json
import random
import sys
import paho.mqtt.client as mqtt

MQTT_BROKER = "localhost"
MQTT_PORT = 1883
DEVICE_ID = "user1"
TELEMETRY_TOPIC = f"telemetry/{DEVICE_ID}"
ALERT_TOPIC = f"alert/{DEVICE_ID}"

MIN_DISTANCE_CM = 25.0
MIN_ILLUMINANCE_LX = 30.0

def on_connect(client, userdata, flags, rc, properties=None):
    print(f"[{time.strftime('%H:%M:%S')}] [SIMULATOR] Connected to MQTT broker (rc={rc})")
    client.subscribe(ALERT_TOPIC, qos=1)
    print(f"[{time.strftime('%H:%M:%S')}] [SIMULATOR] Subscribed to alert topic: {ALERT_TOPIC}")

def on_message(client, userdata, msg):
    payload = msg.payload.decode('utf-8')
    print(f"\n{'!' * 60}")
    print(f"[{time.strftime('%H:%M:%S')}] [BUZZER ON] Remote Alert Command Received on {msg.topic}: {payload}")
    print(f"[{time.strftime('%H:%M:%S')}] >>> ACTIVE BUZZER ON GPIO 23 SOUNDING (800ms) <<<")
    print(f"{'!' * 60}\n")

def create_client():
    sim_client_id = f"{DEVICE_ID}-sim"
    try:
        cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=sim_client_id)
    except AttributeError:
        cl = mqtt.Client(client_id=sim_client_id)
    cl.on_connect = on_connect
    cl.on_message = on_message
    return cl

def main():
    client = create_client()
    print(f"Connecting to MQTT broker at {MQTT_BROKER}:{MQTT_PORT}...")
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        client.loop_start()
    except Exception as e:
        print(f"Could not connect to broker: {e}")
        return

    print("Starting Minimal Edge Device Telemetry Loop (press Ctrl+C to stop)...")
    print("Mode: Alternating between comfortable reading and simulated threshold breaches.\n")

    cycle = 0
    try:
        while True:
            cycle += 1
            # Half a minute of strain in every 100 seconds. The server averages three
            # readings, so a single bad one is never enough to raise its alert.
            if cycle % 20 >= 14:
                print(">> [SIMULATED STRAIN EVENT] Distance too close / dim ambient light! <<")
                raw_distance = random.uniform(16.0, 24.0)
                raw_lux = random.uniform(18.0, 45.0)
            else:
                raw_distance = random.uniform(48.0, 65.0)
                raw_lux = random.uniform(280.0, 450.0)

            # Local threshold check (independent of network)
            if raw_distance < MIN_DISTANCE_CM:
                print(f"[{time.strftime('%H:%M:%S')}] [LOCAL ALERT] Distance ({raw_distance:.1f} cm) < {MIN_DISTANCE_CM} cm! Active buzzer pulsing (250ms)!")
            if raw_lux < MIN_ILLUMINANCE_LX:
                print(f"[{time.strftime('%H:%M:%S')}] [LOCAL ALERT] Ambient light ({raw_lux:.1f} lx) < {MIN_ILLUMINANCE_LX} lx! Active buzzer pulsing (250ms)!")

            payload = {
                "device_id": DEVICE_ID,
                "distance": round(raw_distance, 2),
                "lux": round(raw_lux, 1),
                "timestamp": int(time.time() * 1000)
            }

            print(f"[{time.strftime('%H:%M:%S')}] [TELEMETRY_PUB] {TELEMETRY_TOPIC} -> {json.dumps(payload)}")
            client.publish(TELEMETRY_TOPIC, json.dumps(payload), qos=1)

            time.sleep(5)
    except KeyboardInterrupt:
        print("\nStopping Edge Device Simulator.")
        client.loop_stop()

if __name__ == '__main__':
    main()
