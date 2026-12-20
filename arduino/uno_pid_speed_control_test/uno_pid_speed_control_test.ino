// First PID speed-control test for Arduino Uno + DC motor + quadrature encoder.
//
// Wiring:
//   ENA/PWMA -> D5
//   IN1      -> D7
//   IN2      -> D6
//   Encoder A -> D2
//   Encoder B -> D3
//   Encoder VCC -> 5V
//   Encoder GND -> GND
//
// Control idea:
//   - Estimate speed as encoder counts per second over a fixed sample window.
//   - Use a basic PID controller to hold a target counts/sec value.
//   - Print target, measured speed, and PWM command each sample.

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;

const unsigned long SAMPLE_MS = 100;
const unsigned long START_DELAY_MS = 2000;
const unsigned long RUN_MS = 12000;

// Positive speed magnitude target. We compare against the magnitude of measured speed
// so the controller does not care whether the encoder sign is positive or negative.
const float TARGET_COUNTS_PER_SEC = 2500.0f;

// Conservative first gains. We can tune these from the log.
const float KP = 0.045f;
const float KI = 0.020f;
const float KD = 0.0004f;

const int PWM_MIN = 0;
const int PWM_MAX = 255;
const int PWM_START = 120;

volatile long encoderCount = 0;

unsigned long runStartMs = 0;
unsigned long lastSampleMs = 0;
long lastSampleCount = 0;
float integralTerm = 0.0f;
float previousError = 0.0f;
int pwmCommand = PWM_START;
bool started = false;
bool stopped = false;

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

void setMotorForwardPWM(int pwmValue) {
  digitalWrite(IN1_PIN, HIGH);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, pwmValue);
}

void stopMotor() {
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);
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
  delay(START_DELAY_MS);

  noInterrupts();
  encoderCount = 0;
  interrupts();

  pwmCommand = PWM_START;
  integralTerm = 0.0f;
  previousError = 0.0f;
  lastSampleCount = 0;
  runStartMs = millis();
  lastSampleMs = runStartMs;
  started = true;

  setMotorForwardPWM(pwmCommand);
  Serial.println(F("PID speed control test started."));
}

void loop() {
  if (!started) {
    return;
  }

  unsigned long now = millis();
  if (!stopped && (now - runStartMs >= RUN_MS)) {
    stopMotor();
    stopped = true;
    Serial.println(F("PID test complete. Motor stopped."));
  }

  if (stopped) {
    delay(200);
    return;
  }

  if (now - lastSampleMs < SAMPLE_MS) {
    return;
  }

  long count = readEncoderCount();
  long deltaCount = count - lastSampleCount;
  unsigned long dtMs = now - lastSampleMs;
  float measuredCountsPerSec = 0.0f;
  if (dtMs > 0) {
    measuredCountsPerSec = (1000.0f * deltaCount) / dtMs;
  }
  float measuredMagnitude = abs(measuredCountsPerSec);

  float dt = dtMs / 1000.0f;
  float error = TARGET_COUNTS_PER_SEC - measuredMagnitude;
  integralTerm += error * dt;

  // Anti-windup clamp.
  if (integralTerm > 4000.0f) {
    integralTerm = 4000.0f;
  } else if (integralTerm < -4000.0f) {
    integralTerm = -4000.0f;
  }

  float derivative = 0.0f;
  if (dt > 0.0f) {
    derivative = (error - previousError) / dt;
  }

  float control = KP * error + KI * integralTerm + KD * derivative;
  pwmCommand += (int)control;
  if (pwmCommand > PWM_MAX) {
    pwmCommand = PWM_MAX;
  } else if (pwmCommand < PWM_MIN) {
    pwmCommand = PWM_MIN;
  }

  setMotorForwardPWM(pwmCommand);

  Serial.print(F("target="));
  Serial.print(TARGET_COUNTS_PER_SEC, 1);
  Serial.print(F(" measured="));
  Serial.print(measuredCountsPerSec, 1);
  Serial.print(F(" absMeasured="));
  Serial.print(measuredMagnitude, 1);
  Serial.print(F(" error="));
  Serial.print(error, 1);
  Serial.print(F(" pwm="));
  Serial.println(pwmCommand);

  previousError = error;
  lastSampleCount = count;
  lastSampleMs = now;
}
