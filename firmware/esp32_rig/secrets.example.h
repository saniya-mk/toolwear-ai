// Copy this file to `secrets.h` in the same folder (`firmware/esp32_rig/secrets.h`)
// and fill in your Wi-Fi credentials and laptop ingest server IP.
// `secrets.h` is excluded by .gitignore so credentials are never committed.

#pragma once

#define WIFI_SSID     "YOUR_WIFI_SSID"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"

// Replace with your laptop's local IPv4 address (find via `ipconfig` on Windows).
#define INGEST_URL    "http://192.168.1.100:5000/ingest"
