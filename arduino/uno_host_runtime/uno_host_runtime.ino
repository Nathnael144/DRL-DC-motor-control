// Host-driven motor runtime for Arduino Uno.
//
// Purpose:
//   - keep the existing motor driver / encoder / ACS712 wiring,
//   - accept voltage commands from the laptop or Jetson over serial,
//   - stream measured speed/current telemetry back each sample,
//   - support safe first hardware rollout for Residual SAC-LQR.
//
// Wiring:
//   ENA/PWMA -> D5
//   IN1      -> D7
//   IN2      -> D6
//   Encoder A -> D2
//   Encoder B -> D3
//   ACS712 OUT -> A0
//   ACS712 VCC -> 5V
//   ACS712 GND -> GND

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;
const uint8_t CURRENT_PIN = A0;

const unsigned long STARTUP_DELAY_MS = 2000;
const unsigned long SAMPLE_MS = 10;

const float SUPPLY_VOLTAGE = 12.0f;
const float ENCODER_COUNTS_PER_REV = 408.0f;
const int ENCODER_DIRECTION_SIGN = -1;
const float ADC_REF_V = 5.0f;
const float ADC_COUNTS = 1023.0f;
const float ACS712_SENSITIVITY_V_PER_A = 0.185f;  // Use 0.100 for a 20 A board, 0.066 for 30 A.
const int CURRENT_ZERO_SAMPLES = 200;
const float CURRENT_LIMIT_A = 4.0f;

volatile long encoderCount = 0;

unsigned long episodeStartMs = 0;
unsigned long lastSampleMs = 0;
long lastSampleCount = 0;
float currentZeroVoltage = 2.5f;
float commandedVoltage = 0.0f;
float appliedVoltage = 0.0f;
float measuredCurrentA = 0.0f;
float measuredRpm = 0.0f;
float measuredOmega = 0.0f;
bool faultLatched = false;
int pwmCommand = 0;

char commandBuffer[48];
uint8_t commandLength = 0;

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

float readCurrentSensorVoltage() {
  int raw = analogRead(CURRENT_PIN);
  return (raw * ADC_REF_V) / ADC_COUNTS;
}

float readCurrentSensorAmps() {
  float voltage = readCurrentSensorVoltage();
  return (voltage - currentZeroVoltage) / ACS712_SENSITIVITY_V_PER_A;
}

float countsPerSecondToRpm(float countsPerSecond) {
  return (countsPerSecond / ENCODER_COUNTS_PER_REV) * 60.0f;
}

float countsPerSecondToRadPerSecond(float countsPerSecond) {
  return (countsPerSecond / ENCODER_COUNTS_PER_REV) * 2.0f * 3.14159265f;
}

float clampFloat(float value, float low, float high) {
  if (value < low) {
    return low;
  }
  if (value > high) {
    return high;
  }
  return value;
}

void applyMotorVoltage(float voltage) {
  float clippedVoltage = clampFloat(voltage, -SUPPLY_VOLTAGE, SUPPLY_VOLTAGE);
  appliedVoltage = clippedVoltage;

  int pwm = (int)(255.0f * abs(clippedVoltage) / SUPPLY_VOLTAGE + 0.5f);
  if (pwm < 0) {
    pwm = 0;
  } else if (pwm > 255) {
    pwm = 255;
  }
  pwmCommand = pwm;

  if (pwmCommand == 0) {
    digitalWrite(IN1_PIN, LOW);
    digitalWrite(IN2_PIN, LOW);
    analogWrite(PWM_PIN, 0);
    return;
  }

  if (clippedVoltage >= 0.0f) {
    digitalWrite(IN1_PIN, HIGH);
    digitalWrite(IN2_PIN, LOW);
  } else {
    digitalWrite(IN1_PIN, LOW);
    digitalWrite(IN2_PIN, HIGH);
  }
  analogWrite(PWM_PIN, pwmCommand);
}

void stopMotor() {
  commandedVoltage = 0.0f;
  applyMotorVoltage(0.0f);
}

void resetEpisodeState() {
  stopMotor();
  faultLatched = false;
  noInterrupts();
  encoderCount = 0;
  interrupts();
  lastSampleCount = 0;
  measuredCurrentA = 0.0f;
  measuredRpm = 0.0f;
  measuredOmega = 0.0f;
  episodeStartMs = millis();
  lastSampleMs = episodeStartMs;
}

void calibrateCurrentZero() {
  float zeroSum = 0.0f;
  for (int i = 0; i < CURRENT_ZERO_SAMPLES; ++i) {
    zeroSum += readCurrentSensorVoltage();
    delay(2);
  }
  currentZeroVoltage = zeroSum / CURRENT_ZERO_SAMPLES;
}

void handleCommand(const char* line) {
  if (strcmp(line, "PING") == 0) {
    Serial.println(F("PONG"));
    return;
  }

  if (strcmp(line, "STOP") == 0) {
    stopMotor();
    Serial.println(F("ACK,STOP"));
    return;
  }

  if (strcmp(line, "RESET") == 0) {
    resetEpisodeState();
    Serial.println(F("ACK,RESET"));
    return;
  }

  if (strncmp(line, "SETV,", 5) == 0) {
    float requestedVoltage = atof(line + 5);
    commandedVoltage = clampFloat(requestedVoltage, -SUPPLY_VOLTAGE, SUPPLY_VOLTAGE);
    if (faultLatched) {
      commandedVoltage = 0.0f;
    }
    applyMotorVoltage(commandedVoltage);
    Serial.print(F("ACK,SETV,"));
    Serial.println(commandedVoltage, 4);
  }
}

void processSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      commandBuffer[commandLength] = '\0';
      if (commandLength > 0) {
        handleCommand(commandBuffer);
      }
      commandLength = 0;
      continue;
    }
    if (commandLength + 1 < sizeof(commandBuffer)) {
      commandBuffer[commandLength++] = c;
    } else {
      commandLength = 0;
    }
  }
}

void publishData(unsigned long now, long count) {
  Serial.print(F("DATA,"));
  Serial.print(now - episodeStartMs);
  Serial.print(F(","));
  Serial.print(measuredRpm, 4);
  Serial.print(F(","));
  Serial.print(measuredOmega, 6);
  Serial.print(F(","));
  Serial.print(measuredCurrentA, 6);
  Serial.print(F(","));
  Serial.print(appliedVoltage, 4);
  Serial.print(F(","));
  Serial.print(faultLatched ? 1 : 0);
  Serial.print(F(","));
  Serial.print(pwmCommand);
  Serial.print(F(","));
  Serial.println(count);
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
  delay(STARTUP_DELAY_MS);
  calibrateCurrentZero();
  resetEpisodeState();

  Serial.println(F("READY,host_runtime"));
  Serial.print(F("INFO,current_zero_voltage,"));
  Serial.println(currentZeroVoltage, 6);
}

void loop() {
  processSerial();

  unsigned long now = millis();
  if (now - lastSampleMs < SAMPLE_MS) {
    return;
  }

  long count = readEncoderCount();
  long deltaCount = ENCODER_DIRECTION_SIGN * (count - lastSampleCount);
  unsigned long dtMs = now - lastSampleMs;
  float countsPerSecond = 0.0f;
  if (dtMs > 0) {
    countsPerSecond = (1000.0f * deltaCount) / dtMs;
  }

  measuredRpm = countsPerSecondToRpm(countsPerSecond);
  measuredOmega = countsPerSecondToRadPerSecond(countsPerSecond);
  measuredCurrentA = readCurrentSensorAmps();

  if (abs(measuredCurrentA) >= CURRENT_LIMIT_A) {
    faultLatched = true;
    stopMotor();
  } else if (!faultLatched) {
    applyMotorVoltage(commandedVoltage);
  }

  publishData(now, count);
  lastSampleCount = count;
  lastSampleMs = now;
}
