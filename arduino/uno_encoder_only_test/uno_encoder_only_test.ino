// Minimal quadrature encoder test for Arduino Uno.
//
// Wiring:
//   Encoder VCC -> 5V
//   Encoder GND -> GND
//   Encoder A   -> D2
//   Encoder B   -> D3
//
// Open Serial Monitor at 115200 baud.
// Rotate the shaft by hand and watch the count change.

const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;

volatile long encoderCount = 0;

void handleEncoderA() {
  bool a = digitalRead(ENC_A_PIN);
  bool b = digitalRead(ENC_B_PIN);
  encoderCount += (a == b) ? 1 : -1;
}

void handleEncoderB() {
  bool a = digitalRead(ENC_A_PIN);
  bool b = digitalRead(ENC_B_PIN);
  encoderCount += (a != b) ? 1 : -1;
}

void setup() {
  pinMode(ENC_A_PIN, INPUT_PULLUP);
  pinMode(ENC_B_PIN, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(ENC_A_PIN), handleEncoderA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B_PIN), handleEncoderB, CHANGE);

  Serial.begin(115200);
  delay(1200);
  Serial.println(F("Encoder-only test ready."));
}

void loop() {
  static unsigned long lastPrintMs = 0;
  unsigned long now = millis();
  if (now - lastPrintMs >= 300) {
    lastPrintMs = now;
    noInterrupts();
    long count = encoderCount;
    interrupts();
    Serial.print(F("count="));
    Serial.println(count);
  }
}
