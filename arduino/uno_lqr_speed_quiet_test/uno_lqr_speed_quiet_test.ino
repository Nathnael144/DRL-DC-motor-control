// Quiet hardware LQR speed-control test for Arduino Uno.
//
// This is the practical hardware translation of the simulation LQR backbone.
// Simulation LQR used x = [armature_current, speed]^T. With ACS712 connected,
// this sketch now uses:
//   1. measured current from ACS712 on A0,
//   2. measured speed from the encoder,
//   3. the simulation LQR law u = -Kx + nbar*r,
//   4. quiet summary reporting after the motor stops.
//
// Verified wiring:
//   ENA/PWMA -> D5
//   IN1      -> D7
//   IN2      -> D6
//   Encoder A -> D2
//   Encoder B -> D3
//   Encoder VCC -> 5V
//   Encoder GND -> GND
//   ACS712 OUT -> A0
//   ACS712 VCC -> 5V
//   ACS712 GND -> GND

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;
const uint8_t CURRENT_PIN = A0;

const unsigned long START_DELAY_MS = 2000;
const unsigned long SAMPLE_MS = 50;
const unsigned long RUN_MS = 8000;

// Motor model from the simulation environment.
const float LA = 0.58e-3f;
const float RA = 2.59f;
const float J = 5.69e-4f;
const float BM = 1.0e-6f;
const float KT = 28.6e-3f;
const float KE = 28.6e-3f;

// Hardware experiment assumptions.
const float SUPPLY_VOLTAGE = 12.0f;
const float ENCODER_COUNTS_PER_REV = 408.0f;  // Approximate from measured speed vs. motor label.
const float TARGET_RPM = 250.0f;
const float ADC_REF_V = 5.0f;
const float ADC_COUNTS = 1023.0f;
const float ACS712_SENSITIVITY_V_PER_A = 0.185f;
const int CURRENT_ZERO_SAMPLES = 200;

// LQR constants from the existing simulation design:
// Q = diag([0.003, 2.8]), R = [[0.045]]
const float K_I = 0.09942727f;
const float K_W = 7.85946452f;
const float NBAR = 7.88815855f;

volatile long encoderCount = 0;

unsigned long runStartMs = 0;
unsigned long lastSampleMs = 0;
long lastSampleCount = 0;
bool stopped = false;

float currentZeroVoltage = 2.5f;
float measuredCurrentA = 0.0f;
float appliedVoltage = 0.0f;
float lastMeasuredCps = 0.0f;
float lastMeasuredRpm = 0.0f;
int finalPwm = 0;
float meanAbsSpeedErrorRpm = 0.0f;
float maxAbsSpeedErrorRpm = 0.0f;
unsigned long sampleCount = 0;
long finalCount = 0;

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
  appliedVoltage = 0.0f;
  finalPwm = 0;
}

float readCurrentSensorVoltage() {
  int raw = analogRead(CURRENT_PIN);
  return (raw * ADC_REF_V) / ADC_COUNTS;
}

float readCurrentSensorAmps() {
  float voltage = readCurrentSensorVoltage();
  return (voltage - currentZeroVoltage) / ACS712_SENSITIVITY_V_PER_A;
}

float cpsToRpm(float cps) {
  return (cps / ENCODER_COUNTS_PER_REV) * 60.0f;
}

float cpsToRadPerSec(float cps) {
  return (cps / ENCODER_COUNTS_PER_REV) * 2.0f * 3.14159265f;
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

  float zeroSum = 0.0f;
  for (int i = 0; i < CURRENT_ZERO_SAMPLES; ++i) {
    zeroSum += readCurrentSensorVoltage();
    delay(2);
  }
  currentZeroVoltage = zeroSum / CURRENT_ZERO_SAMPLES;

  noInterrupts();
  encoderCount = 0;
  interrupts();

  measuredCurrentA = 0.0f;
  lastSampleCount = 0;
  runStartMs = millis();
  lastSampleMs = runStartMs;
  meanAbsSpeedErrorRpm = 0.0f;
  maxAbsSpeedErrorRpm = 0.0f;
  sampleCount = 0;
}

void loop() {
  unsigned long now = millis();

  if (!stopped && (now - runStartMs >= RUN_MS)) {
    stopMotor();
    stopped = true;
    finalCount = readEncoderCount();
    delay(300);
    Serial.println(F("META,experiment,lqr_speed_quiet"));
    Serial.println(F("META,columns,target_rpm,last_measured_rpm,last_measured_cps,final_pwm,final_count,mean_abs_error_rpm,max_abs_error_rpm,measured_current_a,current_zero_voltage"));
  }

  if (stopped) {
    Serial.print(F("SUMMARY,"));
    Serial.print(TARGET_RPM, 1);
    Serial.print(F(","));
    Serial.print(lastMeasuredRpm, 1);
    Serial.print(F(","));
    Serial.print(lastMeasuredCps, 1);
    Serial.print(F(","));
    Serial.print(finalPwm);
    Serial.print(F(","));
    Serial.print(finalCount);
    Serial.print(F(","));
    Serial.print(meanAbsSpeedErrorRpm, 1);
    Serial.print(F(","));
    Serial.print(maxAbsSpeedErrorRpm, 1);
    Serial.print(F(","));
    Serial.print(measuredCurrentA, 3);
    Serial.print(F(","));
    Serial.println(currentZeroVoltage, 4);
    delay(1000);
    return;
  }

  if (now - lastSampleMs < SAMPLE_MS) {
    return;
  }

  long count = readEncoderCount();
  long deltaCount = count - lastSampleCount;
  unsigned long dtMs = now - lastSampleMs;
  float dt = dtMs / 1000.0f;

  float measuredCpsSigned = 0.0f;
  if (dtMs > 0) {
    measuredCpsSigned = (1000.0f * deltaCount) / dtMs;
  }
  float measuredCps = abs(measuredCpsSigned);
  float measuredRpm = cpsToRpm(measuredCps);
  float measuredOmega = cpsToRadPerSec(measuredCps);
  float refOmega = (TARGET_RPM / 60.0f) * 2.0f * 3.14159265f;
  measuredCurrentA = readCurrentSensorAmps();
  if (measuredCurrentA > 8.0f) {
    measuredCurrentA = 8.0f;
  } else if (measuredCurrentA < -8.0f) {
    measuredCurrentA = -8.0f;
  }

  float controlVoltage = -K_I * measuredCurrentA - K_W * measuredOmega + NBAR * refOmega;
  if (controlVoltage < 0.0f) {
    controlVoltage = 0.0f;
  } else if (controlVoltage > SUPPLY_VOLTAGE) {
    controlVoltage = SUPPLY_VOLTAGE;
  }

  finalPwm = (int)(255.0f * controlVoltage / SUPPLY_VOLTAGE);
  if (finalPwm < 0) {
    finalPwm = 0;
  } else if (finalPwm > 255) {
    finalPwm = 255;
  }

  appliedVoltage = controlVoltage;
  setMotorForwardPWM(finalPwm);

  float absSpeedErrorRpm = abs(TARGET_RPM - measuredRpm);
  sampleCount += 1;
  meanAbsSpeedErrorRpm += (absSpeedErrorRpm - meanAbsSpeedErrorRpm) / sampleCount;
  if (absSpeedErrorRpm > maxAbsSpeedErrorRpm) {
    maxAbsSpeedErrorRpm = absSpeedErrorRpm;
  }

  lastMeasuredCps = measuredCps;
  lastMeasuredRpm = measuredRpm;
  lastSampleCount = count;
  lastSampleMs = now;
}
