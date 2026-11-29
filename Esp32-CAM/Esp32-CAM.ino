#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include "img_converters.h"

// =====================================================
// WIFI
// =====================================================

const char* WIFI_SSID = "BroadBand_7353";
const char* WIFI_PASSWORD = "broadband_7353";

// =====================================================
// AWS API
// =====================================================

const char* PENDING_CAPTURE_API =
  "https://k9j07d7w06.execute-api.ap-south-1.amazonaws.com/pending-camera-capture?device_id=CAR001";

const char* UPLOAD_URL_API =
  "https://k9j07d7w06.execute-api.ap-south-1.amazonaws.com/camera-upload-url";

// =====================================================
// DEVICE
// =====================================================

const char* DEVICE_ID = "CAR001";

const unsigned long CHECK_INTERVAL = 3000;
unsigned long lastCheck = 0;

// =====================================================
// AI THINKER ESP32-CAM PINS
// =====================================================

#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5

#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// =====================================================
// MANUAL JSON PARSING
// No ArduinoJson required
// =====================================================

String getJsonString(String json, String key) {

  String search = "\"" + key + "\"";

  int keyIndex = json.indexOf(search);

  if (keyIndex == -1) {
    return "";
  }

  int colonIndex = json.indexOf(':', keyIndex);

  if (colonIndex == -1) {
    return "";
  }

  int startIndex = json.indexOf('"', colonIndex + 1);

  if (startIndex == -1) {
    return "";
  }

  String result = "";

  bool escaped = false;

  for (int i = startIndex + 1; i < json.length(); i++) {

    char c = json.charAt(i);

    if (escaped) {
      result += c;
      escaped = false;
      continue;
    }

    if (c == '\\') {
      escaped = true;
      continue;
    }

    if (c == '"') {
      return result;
    }

    result += c;
  }

  return "";
}

bool getJsonBoolean(String json, String key) {

  String search = "\"" + key + "\"";

  int keyIndex = json.indexOf(search);

  if (keyIndex == -1) {
    return false;
  }

  int colonIndex = json.indexOf(':', keyIndex);

  if (colonIndex == -1) {
    return false;
  }

  int valueIndex = colonIndex + 1;

  while (valueIndex < json.length() &&
         (json.charAt(valueIndex) == ' ' ||
          json.charAt(valueIndex) == '\n' ||
          json.charAt(valueIndex) == '\r' ||
          json.charAt(valueIndex) == '\t')) {
    valueIndex++;
  }

  return json.substring(valueIndex).startsWith("true");
}

// =====================================================
// GET PENDING CAMERA REQUEST
// =====================================================

bool getPendingCapture(
  String &eventID,
  float &latitude,
  float &longitude
) {

  WiFiClientSecure client;
  client.setInsecure();

  HTTPClient https;

  Serial.println();
  Serial.println("Checking AWS for capture request...");

  if (!https.begin(client, PENDING_CAPTURE_API)) {

    Serial.println("Connection failed");
    return false;
  }

  int httpCode = https.GET();

  if (httpCode != 200) {

    Serial.print("HTTP error: ");
    Serial.println(httpCode);

    https.end();
    return false;
  }

  String response = https.getString();

  https.end();

  Serial.println("AWS Response:");
  Serial.println(response);

  bool success = getJsonBoolean(response, "success");
  bool pending = getJsonBoolean(response, "pending");

  if (!success || !pending) {

    Serial.println("No pending capture request.");
    return false;
  }

  eventID = getJsonString(response, "event_id");

  latitude = getJsonString(response, "latitude").toFloat();
  longitude = getJsonString(response, "longitude").toFloat();

  if (eventID.length() == 0) {

    Serial.println("Missing event ID.");
    return false;
  }

  Serial.println();
  Serial.println("CAPTURE REQUEST RECEIVED");

  Serial.print("Event ID: ");
  Serial.println(eventID);

  Serial.print("Latitude: ");
  Serial.println(latitude, 6);

  Serial.print("Longitude: ");
  Serial.println(longitude, 6);

  return true;
}

// =====================================================
// GET S3 PRESIGNED URL
// =====================================================

String getUploadURL(String eventID) {

  WiFiClientSecure client;
  client.setInsecure();

  HTTPClient https;

  Serial.println();
  Serial.println("Requesting S3 upload URL...");

  if (!https.begin(client, UPLOAD_URL_API)) {

    Serial.println("Failed to connect to upload API.");
    return "";
  }

  https.addHeader("Content-Type", "application/json");

  // Construct JSON manually.

  String requestBody = "{";

  requestBody += "\"device_id\":\"";
  requestBody += DEVICE_ID;
  requestBody += "\",";

  requestBody += "\"event_id\":\"";
  requestBody += eventID;
  requestBody += "\"";

  requestBody += "}";

  Serial.println("Request body:");
  Serial.println(requestBody);

  int httpCode = https.POST(requestBody);

  String response = https.getString();

  https.end();

  Serial.print("Upload API HTTP response: ");
  Serial.println(httpCode);

  Serial.println(response);

  if (httpCode != 200) {
    return "";
  }

  bool success = getJsonBoolean(response, "success");

  if (!success) {
    Serial.println("AWS rejected upload request.");
    return "";
  }

  String returnedEventID =
    getJsonString(response, "event_id");

  if (returnedEventID != eventID) {

    Serial.println("Event ID mismatch!");
    return "";
  }

  String uploadURL =
    getJsonString(response, "upload_url");

  if (uploadURL.length() == 0) {

    Serial.println("Upload URL not found.");
    return "";
  }

  Serial.println("S3 upload URL received.");

  return uploadURL;
}

// =====================================================
// RGB565 TO JPEG
// =====================================================

bool convertRGB565ToJPEG(
  camera_fb_t* fb,
  uint8_t** jpgBuf,
  size_t* jpgLen
) {

  Serial.println("Converting RGB565 to JPEG...");

  bool converted = frame2jpg(
    fb,
    80,
    jpgBuf,
    jpgLen
  );

  if (!converted) {

    Serial.println("JPEG conversion failed!");
    return false;
  }

  Serial.println("JPEG conversion successful.");

  Serial.print("JPEG size: ");
  Serial.print(*jpgLen);
  Serial.println(" bytes");

  return true;
}

// =====================================================
// UPLOAD JPEG TO S3
// =====================================================

bool uploadJPEGToS3(
  String uploadURL,
  uint8_t* jpgBuf,
  size_t jpgLen
) {

  WiFiClientSecure client;
  client.setInsecure();

  HTTPClient https;

  Serial.println("Uploading JPEG to S3...");

  if (!https.begin(client, uploadURL)) {

    Serial.println("Failed to connect to S3.");
    return false;
  }

  https.addHeader("Content-Type", "image/jpeg");

  int httpCode = https.PUT(jpgBuf, jpgLen);

  Serial.print("S3 response: ");
  Serial.println(httpCode);

  if (httpCode >= 200 && httpCode < 300) {

    Serial.println("IMAGE UPLOADED SUCCESSFULLY!");

    https.end();
    return true;
  }

  Serial.println("S3 upload failed.");

  if (httpCode > 0) {
    Serial.println(https.getString());
  }

  https.end();

  return false;
}

// =====================================================
// CAPTURE AND UPLOAD
// =====================================================

bool captureAndUpload(
  String eventID,
  float latitude,
  float longitude
) {

  Serial.println();
  Serial.println("================================");
  Serial.println("STARTING CAMERA CAPTURE");
  Serial.println("================================");

  Serial.print("Event ID: ");
  Serial.println(eventID);

  Serial.print("Latitude: ");
  Serial.println(latitude, 6);

  Serial.print("Longitude: ");
  Serial.println(longitude, 6);

  // Capture image.

  camera_fb_t* fb = esp_camera_fb_get();

  if (!fb) {

    Serial.println("Camera capture failed!");
    return false;
  }

  Serial.println("Camera capture successful.");

  Serial.print("Width: ");
  Serial.println(fb->width);

  Serial.print("Height: ");
  Serial.println(fb->height);

  // Convert to JPEG.

  uint8_t* jpgBuf = NULL;
  size_t jpgLen = 0;

  bool jpegSuccess = convertRGB565ToJPEG(
    fb,
    &jpgBuf,
    &jpgLen
  );

  esp_camera_fb_return(fb);

  if (!jpegSuccess) {
    return false;
  }

  // Get S3 upload URL.

  String uploadURL = getUploadURL(eventID);

  if (uploadURL.length() == 0) {

    Serial.println("No upload URL received.");

    free(jpgBuf);
    return false;
  }

  // Upload image.

  bool success = uploadJPEGToS3(
    uploadURL,
    jpgBuf,
    jpgLen
  );

  free(jpgBuf);

  if (success) {

    Serial.println("CAMERA IMAGE UPLOAD COMPLETE");
    return true;
  }

  return false;
}

// =====================================================
// CAMERA INITIALIZATION
// =====================================================

bool initializeCamera() {

  camera_config_t config;

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;

  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;

  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;

  config.pixel_format = PIXFORMAT_RGB565;
  config.frame_size = FRAMESIZE_VGA;
  config.fb_count = 1;

  esp_err_t err = esp_camera_init(&config);

  if (err != ESP_OK) {

    Serial.print("Camera initialization failed: ");
    Serial.println(err, HEX);

    return false;
  }

  Serial.println("Camera initialized successfully.");

  return true;
}

// =====================================================
// WIFI CONNECTION
// =====================================================

bool connectWiFi() {

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting to WiFi");

  unsigned long startTime = millis();

  while (WiFi.status() != WL_CONNECTED) {

    delay(500);
    Serial.print(".");

    if (millis() - startTime > 30000) {

      Serial.println();
      Serial.println("WiFi connection timeout.");

      return false;
    }
  }

  Serial.println();
  Serial.println("WiFi connected!");

  Serial.print("ESP32-CAM IP: ");
  Serial.println(WiFi.localIP());

  return true;
}

// =====================================================
// SETUP
// =====================================================

void setup() {

  Serial.begin(115200);

  delay(1000);

  Serial.println();
  Serial.println("================================");
  Serial.println("ROADWATCH ESP32-CAM");
  Serial.println("================================");

  if (!initializeCamera()) {
    return;
  }

  if (!connectWiFi()) {
    return;
  }

  Serial.println();
  Serial.println("SYSTEM READY");
  Serial.println("Waiting for AWS capture requests...");

  lastCheck = millis();
}

// =====================================================
// LOOP
// =====================================================

void loop() {

  if (WiFi.status() != WL_CONNECTED) {

    Serial.println("WiFi disconnected. Reconnecting...");

    WiFi.reconnect();

    delay(1000);
    return;
  }

  if (millis() - lastCheck >= CHECK_INTERVAL) {

    lastCheck = millis();

    String eventID;

    float latitude = 0.0;
    float longitude = 0.0;

    bool requestAvailable = getPendingCapture(
      eventID,
      latitude,
      longitude
    );

    if (requestAvailable) {

      captureAndUpload(
        eventID,
        latitude,
        longitude
      );

      lastCheck = millis();
    }
  }

  delay(10);
}