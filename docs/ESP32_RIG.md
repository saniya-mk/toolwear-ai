# ToolWearAI — ESP32 Live Rig Hardware & Bring-Up Guide

## 1. Honest Scope & Hardware Status (Rule R8)

- **Role in the Project:** The ESP32 rig demonstrates real-time **vibration (`MPU6050`) and relative sound (`ADC1`) acquisition**, wireless streaming to `firmware/ingest_server.py`, and trend monitoring on the **Live Rig** dashboard page.
- **What It Is NOT:** The rig samples 3-axis acceleration (~800–1000 Hz effective burst rate, Nyquist <= ~400–500 Hz) and one uncalibrated relative ADC sound channel. It **does not** measure cutting forces (`Fx, Fy, Fz`), **does not** have Acoustic Emission (`AE_rms`), **has NO current sensor**, and **cannot** feed the 7-channel, 50 kHz PHM2010 wear models or output wear predictions in micrometres (`um`).
- **Verification Status:** `firmware/esp32_rig/esp32_rig.ino` was **not compiled or flashed onto physical ESP32 hardware** in this build environment. Desktop verification covers the Flask ingest server (`firmware/ingest_server.py`), schema/validation tests in `tests/test_phase7_rig.py`, simulated HTTP POSTs via `scripts/simulate_esp32_post.py`, and the Live Rig dashboard feed.

---

## 2. Default Pinout Table (Confirm Before Wiring)

All pin constants live at the top of [`firmware/esp32_rig/esp32_rig.ino`](../firmware/esp32_rig/esp32_rig.ino).

| Module / Signal | Module Pin | ESP32 Pin | Notes |
|---|---|---|---|
| MPU6050 Power | `VCC` | `3V3` | Use 3.3 V logic supply |
| MPU6050 Ground | `GND` | `GND` | Common ground with ESP32 |
| MPU6050 I2C Data | `SDA` | `GPIO21` | `SDA_PIN = 21` (default ESP32 I2C SDA) |
| MPU6050 I2C Clock | `SCL` | `GPIO22` | `SCL_PIN = 22` (default ESP32 I2C SCL) |
| MPU6050 Address Select | `AD0` | `GND` | Sets I2C address to `0x68` (`0x69` if tied to 3.3 V) |
| Sound Sensor Power | `VCC` / `+` | `3V3` | Use 3.3 V so analog output stays within ESP32 ADC range (0–3.3 V) |
| Sound Sensor Ground | `GND` / `-` | `GND` | Common ground with ESP32 |
| Sound Sensor Analog Out | `AO` | `GPIO34` | `SOUND_ADC_PIN = 34` (`ADC1_CH6` — works with Wi-Fi active; **never use ADC2 pins with Wi-Fi**) |

---

## 3. ASCII Wiring Diagram

```text
                       +---------------------------+
                       |        ESP32 DevKit       |
  +--------------+     |                           |
  |   MPU6050    |     |  3V3 ---> MPU6050 VCC     |
  |              |     |       +-> Sound VCC       |
  |  SDA --------+-----+-> GPIO21 (SDA_PIN)        |
  |  SCL --------+-----+-> GPIO22 (SCL_PIN)        |
  |  AD0 -- GND  |     |  GND ---> Common GND Bus  |
  +--------------+     |                           |
                       |  GPIO34 <-+               |
  +--------------+     |  (ADC1)   |               |
  | Sound Sensor |     |           |               |
  | (AO pin) ----+-----+-----------+               |
  +--------------+                                 |
                       +---------------------------+

  +----------------------+      +------------------------------+      +------------------+
  | 12V 2A DC Supply     | ---> | Motor Driver / Logic MOSFET  | ---> | 12V DC Motor     |
  | (+12V, GND)          |      | + Flyback Diode (1N4007/5819)|      | (Mounted on box) |
  +----------------------+      +------------------------------+      +------------------+
                                     ^
                                     |  (External switch / driver control;
                                     |   NEVER connect DC motor directly to an ESP32 pin)
```

> **IMPORTANT MOTOR SAFETY NOTE:** A 12 V DC motor draws high stall/running current and generates inductive voltage spikes. **Never drive a DC motor directly from an ESP32 GPIO pin.** Use a dedicated motor driver module or logic-level MOSFET with a flyback diode across the motor terminals, and **confirm the final motor wiring with the project supervisor before powering on.**

---

## 4. Bill of Materials (BOM)

| Item | Quantity | Estimated Cost (INR) | Role |
|---|---:|---:|---|
| MPU6050 3-axis accel/gyro module | 1 | 150 | Surface vibration sensing over I2C (`0x68`) |
| Analog sound sensor module | 1 | 120 | Relative airborne acoustic level on `GPIO34` (`ADC1`) |
| ESP32 Dev Module | 1 | 450 | Burst sampling, RMS/FFT calculation, Serial + Wi-Fi HTTP POST |
| ESP32 USB data cable | 1 | 70 | Programming & Serial Monitor (`115200` baud) |
| 12V DC motor | 1 | 200 | Mechanical vibration source on test rig |
| 12V 2A DC power supply | 1 | 160 | Powers the DC motor stage |
| Mounting plank | 1 | 30 | Mechanical base |
| Enclosure / mounting box | 1 | 30 | Vibration mounting housing |
| Jumper wires | 1 set | 50 | Breadboard / header interconnections |
| **Total** | | **1,260 INR** | Complete demonstration rig BOM |

---

## 5. Arduino IDE Setup & Serial Monitor Instructions

1. **Board Setup:**
   - Open Arduino IDE, install **esp32 by Espressif Systems** in Boards Manager if needed.
   - Select **Tools -> Board -> ESP32 Arduino -> ESP32 Dev Module**.
   - Select the COM port assigned to your ESP32 USB cable.
2. **Wi-Fi Secrets File:**
   - Copy `firmware/esp32_rig/secrets.example.h` to `firmware/esp32_rig/secrets.h`.
   - Fill in `WIFI_SSID`, `WIFI_PASSWORD`, and `INGEST_URL` (for example `"http://<YOUR_LAPTOP_IP>:5000/ingest"`).
   - `secrets.h` is ignored by `.gitignore` so Wi-Fi credentials are never committed.
3. **Upload & Serial Monitor:**
   - Open `firmware/esp32_rig/esp32_rig.ino` and click **Upload**.
   - Open **Tools -> Serial Monitor** and set the baud rate dropdown to **`115200 baud`** (`SERIAL_BAUD = 115200`).
4. **Expected Boot & Streaming Output (`MODE_FEATURE`):**
   ```text
   === ToolWearAI ESP32 Rig (MPU6050 + Sound Sensor Indicator) ===
   NOTE: Vibration + relative sound indicator ONLY; NOT calibrated dB or wear in um.
   MPU6050 initialized: WHO_AM_I=0x68, range=+-2g, DLPF=184Hz (CONFIG=0x01), I2C=400000 Hz.
   Wi-Fi connected. ESP32 IP = 192.168.1.45, target ingest = http://192.168.1.100:5000/ingest
   Measured sample rate: 982.4 Hz (window=256 samples in 260586 us, Nyquist limit=491.2 Hz)
   Serial commands: 'F' = FEATURE mode, 'R' = RAW debug mode
   timestamp_ms,vib_rms_x,vib_rms_y,vib_rms_z,vib_dom_hz,sound_rms,vib_mag_rms
   1824,0.01142,0.01085,0.01491,172.34,0.01210,0.02165
   ```
   - Type `R` and press Enter to inspect raw samples (`elapsed_us,ax_g,ay_g,az_g,sound_norm`); type `F` and press Enter to return to CSV feature rows.

---

## 6. Five-Step Bring-Up Checklist

1. **I2C Address `0x68` Check:** Confirm MPU6050 `VCC` is on `3V3`, `AD0` is tied to `GND`, and Serial reports ACK at `0x68` (no `No I2C ACK from MPU6050` error).
2. **`WHO_AM_I` Verification:** Verify Serial prints `MPU6050 initialized: WHO_AM_I=0x68`.
3. **Idle Readings (Zero-Mean Check):** Leave the rig still on the table; confirm `vib_rms_x/y/z` and `vib_mag_rms` sit near the sensor noise floor (`~0.005–0.03 g`) because window-mean subtraction removes static 1 g gravity.
4. **Baseline Capture:** Run `python firmware/ingest_server.py` on the laptop, capture ~10+ idle/light windows into `data/live/rig_log.csv`, and confirm the **Live Rig** dashboard page displays the baseline median and threshold cleanly.
5. **Motor OFF vs. Motor ON Comparison:** Power the DC motor (with supervisor-approved driver/MOSFET + flyback diode) and verify both `vib_mag_rms` and relative `sound_rms` show a clear upward step crossing the dashboard indicator threshold line.

---

## 7. Laptop Commands, Firewall & Phone-Hotspot Fallback

> **Port & `sound_rms` Normalization Check:** `firmware/ingest_server.py` (`--port 5000`), `firmware/esp32_rig/secrets.example.h` (`http://192.168.1.100:5000/ingest`), and the Live Rig default URL (`http://127.0.0.1:5000/latest`) all use **port `5000`**. In `firmware/esp32_rig/esp32_rig.ino`, `analogRead(SOUND_ADC_PIN)` is divided by `ADC_MAX_COUNTS = 4095.0f` before mean subtraction and RMS, so `sound_rms` is normalised to `[0.0, 1.0]` (`<= 0.5` AC RMS) before JSON POST.

### Exact Run Commands (Windows PowerShell from repo root)

1. **Start the Flask ingest server (listening on all interfaces, port `5000`):**
   ```powershell
   venv\Scripts\python.exe firmware\ingest_server.py --host 0.0.0.0 --port 5000
   ```
2. **Start the ESP32 window simulator (optional offline test without hardware):**
   ```powershell
   venv\Scripts\python.exe scripts\simulate_esp32_post.py --url http://127.0.0.1:5000/ingest --count 30
   ```
3. **Start the Streamlit dashboard:**
   ```powershell
   venv\Scripts\python.exe -m streamlit run app/main.py
   ```
   Open **Live Rig** -> **Live Ingest Server Feed** (`http://127.0.0.1:5000/latest`). If multiple runs are concatenated in `data/live/rig_log.csv`, the Live Rig splits runs whenever `timestamp_ms` resets backwards and plots only the **latest session** by default (use the **Session** selector to view earlier runs).
4. **Reset / Clear `data/live/rig_log.csv`:**
   - Click the **Clear log** button in Live Rig (`Live Ingest Server Feed`), **or** run in PowerShell:
     ```powershell
     Remove-Item data\live\rig_log.csv -ErrorAction SilentlyContinue
     ```

### Windows Firewall Step (Allow ESP32 -> Laptop Port 5000)

If the ESP32 connects to Wi-Fi but `POST /ingest` times out, Windows Defender Firewall is blocking incoming TCP traffic on port `5000`. Allow it on your Private/Hotspot network:

```powershell
# Run PowerShell as Administrator:
New-NetFirewallRule -DisplayName "ToolWearAI ESP32 Ingest (TCP 5000)" -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Allow -Profile Private
```
Or via **Windows Defender Firewall -> Advanced settings -> Inbound Rules -> New Rule -> Port -> TCP `5000` -> Allow the connection**.

### Phone-Hotspot Fallback (If Lab/College Wi-Fi Blocks Device-to-Device Traffic)

College/campus Wi-Fi networks often enable client isolation so an ESP32 cannot reach your laptop directly. For a reliable viva demo:
1. Enable a **2.4 GHz mobile hotspot** on your phone (ESP32 does not support 5 GHz Wi-Fi).
2. Connect **both** your laptop and the ESP32 (`secrets.h`) to that hotspot.
3. Run `ipconfig` on the laptop, find the Wireless LAN IPv4 address (for example `192.168.43.10` or `172.20.10.2`), set `#define INGEST_URL "http://<LAPTOP_IP>:5000/ingest"` in `firmware/esp32_rig/secrets.h`, and re-upload the sketch.
4. Keep the Windows Firewall inbound rule enabled for port `5000`.
