// Speed measurement test for Arduino Uno + DC motor + quadrature encoder.
//
// Verified wiring:
//   ENA/PWMA -> D5
//   IN1      -> D7
//   IN2      -> D6
//   Encoder A -> D2
//   Encoder B -> D3
//   Encoder VCC -> 5V
//   Encoder GND -> GND
//
// Behavior:
//   - wait 2 seconds
//   - run motor forward at fixed PWM
//   - every 250 ms print encoder count delta and counts/sec in CSV form
//   - after 8 seconds stop and keep printing the final count

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;

const int TEST_PWM = 150;
const unsigned long REPORT_MS = 250;
const unsigned long RUN_MS = 8000;

volatile long encoderCount = 0;

unsigned long runStartMs = 0;
unsigned long lastReportMs = 0;
long lastReportCount = 0;
bool motorStopped = false;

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

long readEncoderCount() {
  noInterrupts();
  long count = encoderCount;
  interrupts();
  return count;
}

void stopMotor() {
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);
}

void startMotorForward(int pwmValue) {
  digitalWrite(IN1_PIN, HIGH);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, pwmValue);
}

void printReport(const char* tag, long count, long deltaCount, unsigned long dtMs) {
  float countsPerSecond = 0.0f;
  if (dtMs > 0) {
    countsPerSecond = (1000.0f * deltaCount) / dtMs;
  }

  Serial.print(F("DATA,"));
  Serial.print(tag);
  Serial.print(F(","));
  Serial.print(millis());
  Serial.print(F(","));
  Serial.print(count);
  Serial.print(F(","));
  Serial.print(deltaCount);
  Serial.print(F(","));
  Serial.println(countsPerSecond, 2);
}

void setup() {
  pinMode(PWM_PIN, OUTPUT);
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(ENC_A_PIN, INPUT_PULLUP);
  pinMode(ENC_B_PIN, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(ENC_A_PIN), handleEncoderA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B_PIN), handleEncoderB, CHANGE);

  stopMotor();

  Serial.begin(115200);
  delay(2000);

  noInterrupts();
  encoderCount = 0;
  interrupts();

  startMotorForward(TEST_PWM);
  runStartMs = millis();
  lastReportMs = runStartMs;
  lastReportCount = 0;
  Serial.println(F("META,experiment,speed_measurement"));
  Serial.println(F("META,columns,phase,time_ms,total_count,delta_count,counts_per_sec"));
}

void loop() {
  unsigned long now = millis();
  long count = readEncoderCount();

  if (!motorStopped && (now - runStartMs >= RUN_MS)) {
    stopMotor();
    motorStopped = true;
    long deltaCount = count - lastReportCount;
    unsigned long dtMs = now - lastReportMs;
    printReport("STOP", count, deltaCount, dtMs);
    lastReportMs = now;
    lastReportCount = count;
  }

  if (!motorStopped && (now - lastReportMs >= REPORT_MS)) {
    long deltaCount = count - lastReportCount;
    unsigned long dtMs = now - lastReportMs;
    printReport("RUN", count, deltaCount, dtMs);
    lastReportMs = now;
    lastReportCount = count;
  }

  if (motorStopped && (now - lastReportMs >= 1000)) {
    printReport("FINAL", count, 0, 1000);
    lastReportMs = now;
  }
}
