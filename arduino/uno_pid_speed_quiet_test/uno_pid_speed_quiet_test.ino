// Quiet PID speed-control validation for Arduino Uno.
//
// It runs the PID controller without live serial spam, then reports summary
// values only after the motor stops in a CSV-friendly format.

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;
const uint8_t CURRENT_PIN = A0;

const unsigned long START_DELAY_MS = 2000;
const unsigned long SAMPLE_MS = 100;
const unsigned long RUN_MS = 8000;

const float TARGET_COUNTS_PER_SEC = 1700.0f;
const float KP = 0.045f;
const float KI = 0.020f;
const float KD = 0.0004f;

const int PWM_MIN = 0;
const int PWM_MAX = 255;
const int PWM_START = 120;
const float ADC_REF_V = 5.0f;
const float ADC_COUNTS = 1023.0f;
const float ACS712_SENSITIVITY_V_PER_A = 0.185f;
const int CURRENT_ZERO_SAMPLES = 200;

volatile long encoderCount = 0;

unsigned long runStartMs = 0;
unsigned long lastSampleMs = 0;
long lastSampleCount = 0;
float integralTerm = 0.0f;
float previousError = 0.0f;
int pwmCommand = PWM_START;
bool stopped = false;

float currentZeroVoltage = 2.5f;
float measuredCurrentA = 0.0f;
float lastMeasuredMagnitude = 0.0f;
float meanAbsError = 0.0f;
float maxAbsError = 0.0f;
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
}

float readCurrentSensorVoltage() {
  int raw = analogRead(CURRENT_PIN);
  return (raw * ADC_REF_V) / ADC_COUNTS;
}

float readCurrentSensorAmps() {
  float voltage = readCurrentSensorVoltage();
  return (voltage - currentZeroVoltage) / ACS712_SENSITIVITY_V_PER_A;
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

  pwmCommand = PWM_START;
  integralTerm = 0.0f;
  previousError = 0.0f;
  lastSampleCount = 0;
  runStartMs = millis();
  lastSampleMs = runStartMs;
  meanAbsError = 0.0f;
  maxAbsError = 0.0f;
  sampleCount = 0;

  setMotorForwardPWM(pwmCommand);
}

void loop() {
  unsigned long now = millis();

  if (!stopped && (now - runStartMs >= RUN_MS)) {
    stopMotor();
    stopped = true;
    finalCount = readEncoderCount();
    delay(300);
    Serial.println(F("META,experiment,pid_speed_quiet"));
    Serial.println(F("META,columns,target_cps,last_measured_cps,final_pwm,final_count,mean_abs_error,max_abs_error,measured_current_a,current_zero_voltage"));
  }

  if (stopped) {
    Serial.print(F("SUMMARY,"));
    Serial.print(TARGET_COUNTS_PER_SEC, 1);
    Serial.print(F(","));
    Serial.print(lastMeasuredMagnitude, 1);
    Serial.print(F(","));
    Serial.print(pwmCommand);
    Serial.print(F(","));
    Serial.print(finalCount);
    Serial.print(F(","));
    Serial.print(meanAbsError, 1);
    Serial.print(F(","));
    Serial.print(maxAbsError, 1);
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
  float measuredCountsPerSec = 0.0f;
  if (dtMs > 0) {
    measuredCountsPerSec = (1000.0f * deltaCount) / dtMs;
  }
  float measuredMagnitude = abs(measuredCountsPerSec);
  measuredCurrentA = readCurrentSensorAmps();
  float dt = dtMs / 1000.0f;
  float error = TARGET_COUNTS_PER_SEC - measuredMagnitude;

  integralTerm += error * dt;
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

  float absError = abs(error);
  sampleCount += 1;
  meanAbsError += (absError - meanAbsError) / sampleCount;
  if (absError > maxAbsError) {
    maxAbsError = absError;
  }

  lastMeasuredMagnitude = measuredMagnitude;
  previousError = error;
  lastSampleCount = count;
  lastSampleMs = now;
}
