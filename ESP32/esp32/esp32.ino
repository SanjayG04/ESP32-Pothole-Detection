
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <TinyGPS++.h>

// ===============================
// WiFi
// ===============================

const char* WIFI_SSID = "BroadBand_7353";
const char* WIFI_PASSWORD = "broadband_7353";

// ===============================
// AWS API Gateway
// ===============================

const char* API_URL =
  "https://k9j07d7w06.execute-api.ap-south-1.amazonaws.com/sensor-data";

// ===============================
// Device
// ===============================

const char* DEVICE_ID = "CAR001";

// ===============================
// Ultrasonic pins
// ===============================

#define TRIG_PIN 5
#define ECHO_PIN 18

// ===============================
// GPS
// ===============================

#define GPS_RX_PIN 16
#define GPS_TX_PIN 17

HardwareSerial GPS_Serial(2);
TinyGPSPlus gps;

// ===============================
// Timing
// ===============================

unsigned long lastSendTime = 0;

const unsigned long SEND_INTERVAL = 1000;


// ======================================================
// SETUP
// ======================================================

void setup() {

  Serial.begin(115200);
  delay(1000);

  // Ultrasonic
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  digitalWrite(TRIG_PIN, LOW);

  // GPS
  GPS_Serial.begin(
    115200,
    SERIAL_8N1,
    GPS_RX_PIN,
    GPS_TX_PIN
  );

  Serial.println();
  Serial.println("================================");
  Serial.println("   POTHOLE DETECTION SYSTEM");
  Serial.println("================================");

  // WiFi
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting to WiFi");

  while (WiFi.status() != WL_CONNECTED) {

    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("WiFi connected!");

  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());
}


// ======================================================
// READ ULTRASONIC DISTANCE
// ======================================================

float readDistance() {

  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);

  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);

  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(
    ECHO_PIN,
    HIGH,
    30000
  );

  if (duration == 0) {
    return -1;
  }

  float distance =
    duration * 0.0343 / 2.0;

  return distance;
}


// ======================================================
// READ GPS DATA
// ======================================================

void readGPS() {

  while (GPS_Serial.available()) {

    gps.encode(
      GPS_Serial.read()
    );
  }
}


// ======================================================
// SEND DATA TO AWS
// ======================================================

void sendData(float distance) {

  if (WiFi.status() != WL_CONNECTED) {

    Serial.println("WiFi disconnected!");
    return;
  }

  WiFiClientSecure client;

  // Prototype only
  client.setInsecure();

  HTTPClient https;

  Serial.println();
  Serial.println("Sending data to AWS...");

  if (!https.begin(client, API_URL)) {

    Serial.println("HTTPS connection failed!");
    return;
  }

  https.addHeader(
    "Content-Type",
    "application/json"
  );

  // ===============================
  // GPS values
  // ===============================

  String latitude = "null";
  String longitude = "null";

  if (gps.location.isValid()) {

    latitude = String(
      gps.location.lat(),
      6
    );

    longitude = String(
      gps.location.lng(),
      6
    );
  }

  // ===============================
  // JSON
  // ===============================

  String jsonData = "{";

  jsonData += "\"device_id\":\"";
  jsonData += DEVICE_ID;
  jsonData += "\",";

  jsonData += "\"distance_cm\":";
  jsonData += String(distance, 2);
  jsonData += ",";

  jsonData += "\"latitude\":";
  jsonData += latitude;
  jsonData += ",";

  jsonData += "\"longitude\":";
  jsonData += longitude;

  jsonData += "}";

  Serial.println("JSON:");
  Serial.println(jsonData);

  // ===============================
  // POST
  // ===============================

  int httpCode = https.POST(jsonData);

  Serial.print("HTTP Response: ");
  Serial.println(httpCode);

  if (httpCode > 0) {

    String response = https.getString();

    Serial.println("AWS Response:");
    Serial.println(response);

  } else {

    Serial.print("HTTP Error: ");
    Serial.println(
      https.errorToString(httpCode)
    );
  }

  https.end();
}


// ======================================================
// LOOP
// ======================================================

void loop() {

  // //Continuously read GPS
  readGPS();

  // Send sensor data every 2 seconds
  if (
    millis() - lastSendTime
    >= SEND_INTERVAL
  ) {

    lastSendTime = millis();

    // Read ultrasonic
    float distance = readDistance();
    if (distance < 0) {
      Serial.println("Invalid ultrasonic reading. Skipping.");
      return;
      }

    Serial.println();
    Serial.println("-----------------------------");

    Serial.print("Distance: ");
    Serial.print(distance);
    Serial.println(" cm");

    // GPS information
    if (gps.location.isValid()) {

      Serial.print("Latitude: ");
      Serial.println(
        gps.location.lat(),
        6
      );

      Serial.print("Longitude: ");
      Serial.println(
        gps.location.lng(),
        6
      );

      Serial.print("Satellites: ");
      Serial.println(
        gps.satellites.value()
      );

    } else {

      Serial.println("GPS: Waiting for fix...");
    }

    // Send to AWS
    sendData(distance);
  }
}