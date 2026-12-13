/*
 * ToolWearAI — Phase 7 ESP32 Live Rig Acquisition Firmware
 *
 * Sensors:
 *   - MPU6050 3-axis accelerometer over I2C (raw Wire register access, no external MPU library)
 *   - Analog sound sensor module on ADC1 (GPIO34, safe while Wi-Fi is active)
 *   - NO current sensor. NO motor-control code.
 *
 * Honest Hardware Scope (Rule R8):
 *   This rig measures 3-axis vibration (~800-1000 Hz max) and relative sound level.
 *   It CANNOT feed the 7-channel, 50 kHz PHM2010 ML wear models and NEVER outputs
 *   predicted flank wear in micrometres (um). It serves as a live vibration & acoustic
 *   level trend indicator only.
 *
 * Modes over Serial (115200 baud):
 *   - Default MODE_FEATURE: outputs one CSV line per 256-sample burst window with header:
 *       timestamp_ms,vib_rms_x,vib_rms_y,vib_rms_z,vib_dom_hz,sound_rms,vib_mag_rms
 *     and POSTs the same fields as JSON over Wi-Fi to INGEST_URL.
 *   - MODE_RAW: streams per-sample raw readings for bring-up & debugging.
 *   - Send 'R' over Serial for RAW mode, 'F' for FEATURE mode.
 *
 * Copy `secrets.example.h` to `secrets.h` before compiling in Arduino IDE.
 */

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <math.h>
#include "secrets.h"

// ============================================================================
// Pin & Acquisition Constants (confirm wiring against docs/ESP32_RIG.md)
// ============================================================================
static const int SDA_PIN                = 21;       // I2C SDA -> MPU6050 SDA
static const int SCL_PIN                = 22;       // I2C SCL -> MPU6050 SCL
static const int SOUND_ADC_PIN          = 34;       // ADC1_CH6 (input-only, works with Wi-Fi ON)

static const uint32_t SERIAL_BAUD       = 115200;
static const uint32_t I2C_CLOCK_HZ      = 400000;   // 400 kHz Fast I2C
static const uint8_t MPU6050_ADDR       = 0x68;     // AD0 wired to GND (0x69 if AD0=3.3V)

// MPU6050 Register Addresses (raw register access, no external sensor library)
static const uint8_t REG_SMPLRT_DIV     = 0x19;
static const uint8_t REG_CONFIG         = 0x1A;
static const uint8_t REG_ACCEL_CONFIG   = 0x1C;
static const uint8_t REG_ACCEL_XOUT_H   = 0x3B;
static const uint8_t REG_PWR_MGMT_1     = 0x6B;
static const uint8_t REG_WHO_AM_I       = 0x75;
static const uint8_t MPU6050_ID_PRIMARY = 0x68;     // Standard MPU6050 WHO_AM_I

// Full-scale +-2g sensitivity = 16384 LSB/g; 12-bit ESP32 ADC = 4095 counts max
static const float ACCEL_LSB_PER_G      = 16384.0f;
static const float ADC_MAX_COUNTS       = 4095.0f;

// Burst window settings (power of 2 enables self-contained radix-2 FFT)
static const int WINDOW_SAMPLES         = 256;
// Target ~1000 us/sample (~1 kHz target); real achieved rate is measured dynamically each burst.
static const uint32_t TARGET_SAMPLE_US  = 1000;

static const uint32_t WIFI_CONNECT_TIMEOUT_MS = 10000;
static const uint32_t HTTP_POST_TIMEOUT_MS    = 1500;
static const uint32_t WIFI_RETRY_INTERVAL_MS  = 15000;

enum StreamMode {
  MODE_FEATURE = 0,
  MODE_RAW     = 1
};

// Change default here if you prefer starting in MODE_RAW, or send 'R'/'F' in Serial Monitor.
static StreamMode current_mode = MODE_FEATURE;

// Buffers for one burst window + in-place radix-2 FFT
static float ax_buf[WINDOW_SAMPLES];
static float ay_buf[WINDOW_SAMPLES];
static float az_buf[WINDOW_SAMPLES];
static float snd_buf[WINDOW_SAMPLES];
static float fft_re[WINDOW_SAMPLES];
static float fft_im[WINDOW_SAMPLES];

static uint32_t last_wifi_retry_ms = 0;

// ============================================================================
// Raw I2C Helpers
// ============================================================================
bool mpu_write_reg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return (Wire.endTransmission() == 0);
}

bool mpu_read_reg(uint8_t reg, uint8_t *out_val) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  uint8_t received = Wire.requestFrom((int)MPU6050_ADDR, 1, (int)true);
  if (received != 1 || !Wire.available()) {
    return false;
  }
  *out_val = Wire.read();
  return true;
}

bool mpu_read_accel_raw(int16_t *ax, int16_t *ay, int16_t *az) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(REG_ACCEL_XOUT_H);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  uint8_t received = Wire.requestFrom((int)MPU6050_ADDR, 6, (int)true);
  if (received != 6) {
    return false;
  }
  uint8_t xh = Wire.read();
  uint8_t xl = Wire.read();
  uint8_t yh = Wire.read();
  uint8_t yl = Wire.read();
  uint8_t zh = Wire.read();
  uint8_t zl = Wire.read();

  *ax = (int16_t)((xh << 8) | xl);
  *ay = (int16_t)((yh << 8) | yl);
  *az = (int16_t)((zh << 8) | zl);
  return true;
}

bool init_mpu6050() {
  uint8_t who_am_i = 0xFF;
  if (!mpu_read_reg(REG_WHO_AM_I, &who_am_i)) {
    Serial.printf("ERROR: No I2C ACK from MPU6050 at 0x%02X (SDA=GPIO%d, SCL=GPIO%d). Check wiring and VCC=3.3V.\n",
                  MPU6050_ADDR, SDA_PIN, SCL_PIN);
    return false;
  }
  if (who_am_i != MPU6050_ID_PRIMARY) {
    Serial.printf("ERROR: Unexpected MPU6050 WHO_AM_I = 0x%02X (expected 0x%02X). Sensor not verified.\n",
                  who_am_i, MPU6050_ID_PRIMARY);
    return false;
  }

  // Wake device and select PLL with X-axis gyro reference clock
  if (!mpu_write_reg(REG_PWR_MGMT_1, 0x01)) {
    Serial.println("ERROR: Failed to write MPU6050 PWR_MGMT_1 register.");
    return false;
  }
  delay(50);

  // DLPF_CFG = 1 -> 184 Hz accel bandwidth, 1 kHz internal sample base
  if (!mpu_write_reg(REG_CONFIG, 0x01)) {
    Serial.println("ERROR: Failed to configure MPU6050 DLPF (CONFIG=0x1A).");
    return false;
  }

  // SMPLRT_DIV = 0 -> 1 kHz output data rate (1000 Hz / (1 + 0))
  if (!mpu_write_reg(REG_SMPLRT_DIV, 0x00)) {
    Serial.println("ERROR: Failed to configure MPU6050 SMPLRT_DIV (0x19).");
    return false;
  }

  // AFS_SEL = 0 -> +-2g full-scale range (16384 LSB/g)
  if (!mpu_write_reg(REG_ACCEL_CONFIG, 0x00)) {
    Serial.println("ERROR: Failed to configure MPU6050 +-2g range (ACCEL_CONFIG=0x1C).");
    return false;
  }

  Serial.printf("MPU6050 initialized: WHO_AM_I=0x%02X, range=+-2g, DLPF=184Hz (CONFIG=0x01), I2C=%lu Hz.\n",
                who_am_i, (unsigned long)I2C_CLOCK_HZ);
  return true;
}

// ============================================================================
// Self-Contained 256-Point Radix-2 FFT (dominant frequency estimator)
// ============================================================================
// Computes real-signal FFT magnitudes up to bin N/2 (Nyquist = real_fs_hz / 2).
void compute_radix2_fft(float *re, float *im, int n) {
  // Bit-reversal permutation
  int j = 0;
  for (int i = 0; i < n; i++) {
    if (i < j) {
      float tr = re[i]; re[i] = re[j]; re[j] = tr;
      float ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
    int m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  // Cooley-Tukey butterfly stages
  for (int size = 2; size <= n; size <<= 1) {
    float angle = -2.0f * (float)M_PI / (float)size;
    float wlen_r = cosf(angle);
    float wlen_i = sinf(angle);
    int half = size >> 1;
    for (int start = 0; start < n; start += size) {
      float wr = 1.0f;
      float wi = 0.0f;
      for (int k = 0; k < half; k++) {
        int even = start + k;
        int odd  = even + half;
        float tr = wr * re[odd] - wi * im[odd];
        float ti = wr * im[odd] + wi * re[odd];
        re[odd]  = re[even] - tr;
        im[odd]  = im[even] - ti;
        re[even] += tr;
        im[even] += ti;

        float next_wr = wr * wlen_r - wi * wlen_i;
        wi = wr * wlen_i + wi * wlen_r;
        wr = next_wr;
      }
    }
  }
}

float estimate_dominant_hz(const float *ac_signal, int n, float real_fs_hz) {
  for (int i = 0; i < n; i++) {
    fft_re[i] = ac_signal[i];
    fft_im[i] = 0.0f;
  }
  compute_radix2_fft(fft_re, fft_im, n);

  // Search positive AC bins [1 .. n/2 - 1]; skip DC bin 0.
  // Resulting frequency is strictly limited by Nyquist = real_fs_hz / 2.0.
  int best_bin = 1;
  float best_mag2 = -1.0f;
  int nyq_bin = n / 2;
  for (int k = 1; k < nyq_bin; k++) {
    float mag2 = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
    if (mag2 > best_mag2) {
      best_mag2 = mag2;
      best_bin = k;
    }
  }
  return ((float)best_bin * real_fs_hz) / (float)n;
}

// ============================================================================
// Wi-Fi Helpers
// ============================================================================
void connect_wifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("Connecting to Wi-Fi SSID '%s'...\n", WIFI_SSID);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - t0) < WIFI_CONNECT_TIMEOUT_MS) {
    delay(250);
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("Wi-Fi connected. ESP32 IP = %s, target ingest = %s\n",
                  WiFi.localIP().toString().c_str(), INGEST_URL);
  } else {
    Serial.println("WARNING: Wi-Fi connection timed out; Serial logging continues and Wi-Fi will retry periodically.");
  }
}

void post_window_json(
    uint32_t ts_ms,
    float vx,
    float vy,
    float vz,
    float dom_hz,
    float snd_rms,
    float vmag
) {
  if (WiFi.status() != WL_CONNECTED) {
    uint32_t now = millis();
    if ((now - last_wifi_retry_ms) >= WIFI_RETRY_INTERVAL_MS) {
      last_wifi_retry_ms = now;
      WiFi.reconnect();
    }
    return;
  }

  HTTPClient http;
  http.setTimeout(HTTP_POST_TIMEOUT_MS);
  if (!http.begin(INGEST_URL)) {
    return;
  }
  http.addHeader("Content-Type", "application/json");

  char json_buf[256];
  snprintf(
      json_buf,
      sizeof(json_buf),
      "{\"timestamp_ms\":%lu,\"vib_rms_x\":%.5f,\"vib_rms_y\":%.5f,"
      "\"vib_rms_z\":%.5f,\"vib_dom_hz\":%.2f,\"sound_rms\":%.5f,\"vib_mag_rms\":%.5f}",
      (unsigned long)ts_ms,
      vx,
      vy,
      vz,
      dom_hz,
      snd_rms,
      vmag
  );
  http.POST(json_buf);
  http.end();
}

// ============================================================================
// Acquisition & Burst Window Processing
// ============================================================================
float acquire_burst_window(uint32_t *out_elapsed_us) {
  uint32_t t_start_us = micros();
  uint32_t next_tick_us = t_start_us;

  for (int i = 0; i < WINDOW_SAMPLES; i++) {
    while ((int32_t)(micros() - next_tick_us) < 0) {
      // Tight microsecond pacing for steady sample interval
    }
    next_tick_us += TARGET_SAMPLE_US;

    int16_t rx = 0, ry = 0, rz = 0;
    if (mpu_read_accel_raw(&rx, &ry, &rz)) {
      ax_buf[i] = (float)rx / ACCEL_LSB_PER_G;
      ay_buf[i] = (float)ry / ACCEL_LSB_PER_G;
      az_buf[i] = (float)rz / ACCEL_LSB_PER_G;
    } else {
      ax_buf[i] = (i > 0) ? ax_buf[i - 1] : 0.0f;
      ay_buf[i] = (i > 0) ? ay_buf[i - 1] : 0.0f;
      az_buf[i] = (i > 0) ? az_buf[i - 1] : 0.0f;
    }

    // Sound sensor on ADC1 (GPIO34): normalized [0.0, 1.0] relative level, NOT calibrated dB
    snd_buf[i] = (float)analogRead(SOUND_ADC_PIN) / ADC_MAX_COUNTS;

    if (current_mode == MODE_RAW) {
      Serial.printf("%lu,%.5f,%.5f,%.5f,%.5f\n",
                    (unsigned long)(micros() - t_start_us),
                    ax_buf[i], ay_buf[i], az_buf[i], snd_buf[i]);
    }
  }

  uint32_t elapsed_us = micros() - t_start_us;
  if (elapsed_us == 0) {
    elapsed_us = 1;
  }
  *out_elapsed_us = elapsed_us;
  return ((float)WINDOW_SAMPLES * 1000000.0f) / (float)elapsed_us;
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(400);
  Serial.println("\n=== ToolWearAI ESP32 Rig (MPU6050 + Sound Sensor Indicator) ===");
  Serial.println("NOTE: Vibration + relative sound indicator ONLY; NOT calibrated dB or wear in um.");

  analogReadResolution(12);
  analogSetPinAttenuation(SOUND_ADC_PIN, ADC_11db);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(I2C_CLOCK_HZ);

  while (!init_mpu6050()) {
    delay(2000);
  }

  connect_wifi();

  // Measure and report true sustained sampling rate before streaming features
  uint32_t cal_elapsed_us = 0;
  StreamMode saved_mode = current_mode;
  current_mode = MODE_FEATURE;
  float achieved_fs_hz = acquire_burst_window(&cal_elapsed_us);
  current_mode = saved_mode;

  Serial.printf("Measured sample rate: %.1f Hz (window=%d samples in %lu us, Nyquist limit=%.1f Hz)\n",
                achieved_fs_hz, WINDOW_SAMPLES, (unsigned long)cal_elapsed_us, achieved_fs_hz * 0.5f);
  Serial.println("Serial commands: 'F' = FEATURE mode, 'R' = RAW debug mode");
  Serial.println("timestamp_ms,vib_rms_x,vib_rms_y,vib_rms_z,vib_dom_hz,sound_rms,vib_mag_rms");
}

void loop() {
  while (Serial.available() > 0) {
    char cmd = (char)Serial.read();
    if (cmd == 'r' || cmd == 'R') {
      current_mode = MODE_RAW;
      Serial.println("# Switched to RAW mode: elapsed_us,ax_g,ay_g,az_g,sound_norm");
    } else if (cmd == 'f' || cmd == 'F') {
      current_mode = MODE_FEATURE;
      Serial.println("# Switched to FEATURE mode:");
      Serial.println("timestamp_ms,vib_rms_x,vib_rms_y,vib_rms_z,vib_dom_hz,sound_rms,vib_mag_rms");
    }
  }

  uint32_t elapsed_us = 0;
  float real_fs_hz = acquire_burst_window(&elapsed_us);
  uint32_t ts_ms = millis();

  if (current_mode == MODE_RAW) {
    return;
  }

  // 1. Compute per-window means (removes gravity on X/Y/Z accel and DC bias on sound ADC)
  float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f, sum_s = 0.0f;
  for (int i = 0; i < WINDOW_SAMPLES; i++) {
    sum_x += ax_buf[i];
    sum_y += ay_buf[i];
    sum_z += az_buf[i];
    sum_s += snd_buf[i];
  }
  float mean_x = sum_x / (float)WINDOW_SAMPLES;
  float mean_y = sum_y / (float)WINDOW_SAMPLES;
  float mean_z = sum_z / (float)WINDOW_SAMPLES;
  float mean_s = sum_s / (float)WINDOW_SAMPLES;

  // 2. Subtract means and compute AC RMS per axis + relative sound_rms
  float sq_x = 0.0f, sq_y = 0.0f, sq_z = 0.0f, sq_s = 0.0f;
  for (int i = 0; i < WINDOW_SAMPLES; i++) {
    ax_buf[i] -= mean_x;
    ay_buf[i] -= mean_y;
    az_buf[i] -= mean_z;
    snd_buf[i] -= mean_s;

    sq_x += ax_buf[i] * ax_buf[i];
    sq_y += ay_buf[i] * ay_buf[i];
    sq_z += az_buf[i] * az_buf[i];
    sq_s += snd_buf[i] * snd_buf[i];
  }

  float vib_rms_x = sqrtf(sq_x / (float)WINDOW_SAMPLES);
  float vib_rms_y = sqrtf(sq_y / (float)WINDOW_SAMPLES);
  float vib_rms_z = sqrtf(sq_z / (float)WINDOW_SAMPLES);
  float sound_rms = sqrtf(sq_s / (float)WINDOW_SAMPLES);  // Relative AC ADC level, NOT calibrated dB
  float vib_mag_rms = sqrtf(vib_rms_x * vib_rms_x + vib_rms_y * vib_rms_y + vib_rms_z * vib_rms_z);

  // 3. Dominant vibration frequency via 256-pt FFT on the highest-RMS axis (bounded by Nyquist = real_fs_hz / 2)
  const float *dom_axis = ax_buf;
  if (vib_rms_y >= vib_rms_x && vib_rms_y >= vib_rms_z) {
    dom_axis = ay_buf;
  } else if (vib_rms_z >= vib_rms_x && vib_rms_z >= vib_rms_y) {
    dom_axis = az_buf;
  }
  float vib_dom_hz = estimate_dominant_hz(dom_axis, WINDOW_SAMPLES, real_fs_hz);

  // 4. Emit exact CSV feature row over Serial and POST JSON to ingest server
  Serial.printf("%lu,%.5f,%.5f,%.5f,%.2f,%.5f,%.5f\n",
                (unsigned long)ts_ms,
                vib_rms_x,
                vib_rms_y,
                vib_rms_z,
                vib_dom_hz,
                sound_rms,
                vib_mag_rms);

  post_window_json(ts_ms, vib_rms_x, vib_rms_y, vib_rms_z, vib_dom_hz, sound_rms, vib_mag_rms);
}
