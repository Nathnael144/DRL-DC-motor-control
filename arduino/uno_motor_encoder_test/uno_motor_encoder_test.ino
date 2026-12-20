// Arduino Uno test for:
// - JGB37-520 DC motor with quadrature encoder
// - L298N motor driver
//
// Default wiring assumptions:
//   L298N ENA -> D5  (PWM)
//   L298N IN1 -> D7
//   L298N IN2 -> D6
//   Encoder A -> D2
//   Encoder B -> D3
//
// Open Serial Monitor at 115200 baud and send:
//   f : forward
//   b : backward
//   s : stop
//   + : increase PWM
//   - : decrease PWM
//   p : print status immediately

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;

volatile long encoderCount = 0;

int pwmCommand = 0;
int directionCommand = 0;  // 1 = forward, -1 = backward, 0 = stop

unsigned long lastReportMs = 0;
unsigned long lastSpeedMs = 0;
long lastSpeedCount = 0;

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

void applyMotorCommand() {
  if (directionCommand > 0) {
    digitalWrite(IN1_PIN, HIGH);
    digitalWrite(IN2_PIN, LOW);
    analogWrite(PWM_PIN, pwmCommand);
  } else if (directionCommand < 0) {
    digitalWrite(IN1_PIN, LOW);
    digitalWrite(IN2_PIN, HIGH);
    analogWrite(PWM_PIN, pwmCommand);
  } else {
    digitalWrite(IN1_PIN, LOW);
    digitalWrite(IN2_PIN, LOW);
    analogWrite(PWM_PIN, 0);
  }
}

void printHelp() {
  Serial.println(F("Commands:"));
  Serial.println(F("  f = forward"));
  Serial.println(F("  b = backward"));
  Serial.println(F("  s = stop"));
  Serial.println(F("  + = increase PWM by 15"));
  Serial.println(F("  - = decrease PWM by 15"));
  Serial.println(F("  p = print status"));
}

void printStatus() {
  noInterrupts();
  long count = encoderCount;
  interrupts();

  unsigned long now = millis();
  unsigned long dtMs = now - lastSpeedMs;
  long delta = count - lastSpeedCount;
  float countsPerSecond = 0.0;
  if (dtMs > 0) {
    countsPerSecond = (1000.0f * delta) / dtMs;
  }

  Serial.print(F("dir="));
  Serial.print(directionCommand);
  Serial.print(F(" pwm="));
  Serial.print(pwmCommand);
  Serial.print(F(" encoderCount="));
  Serial.print(count);
  Serial.print(F(" countsPerSecond="));
  Serial.println(countsPerSecond, 2);

  lastSpeedMs = now;
  lastSpeedCount = count;
}

void setup() {
  pinMode(PWM_PIN, OUTPUT);
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(ENC_A_PIN, INPUT_PULLUP);
  pinMode(ENC_B_PIN, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(ENC_A_PIN), handleEncoderA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B_PIN), handleEncoderB, CHANGE);

  applyMotorCommand();

  Serial.begin(115200);
  delay(1200);
  Serial.println(F("Uno motor + encoder test ready."));
  printHelp();
  printStatus();
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == 'f' || c == 'F') {
      directionCommand = 1;
      if (pwmCommand == 0) {
        pwmCommand = 180;
      }
      applyMotorCommand();
      Serial.println(F("Forward command applied."));
    } else if (c == 'b' || c == 'B') {
      directionCommand = -1;
      if (pwmCommand == 0) {
        pwmCommand = 180;
      }
      applyMotorCommand();
      Serial.println(F("Backward command applied."));
    } else if (c == 's' || c == 'S') {
      directionCommand = 0;
      applyMotorCommand();
      Serial.println(F("Motor stopped."));
    } else if (c == '+') {
      pwmCommand += 15;
      if (pwmCommand > 255) {
        pwmCommand = 255;
      }
      applyMotorCommand();
      Serial.println(F("PWM increased."));
    } else if (c == '-') {
      pwmCommand -= 15;
      if (pwmCommand < 0) {
        pwmCommand = 0;
      }
      if (pwmCommand == 0) {
        directionCommand = 0;
      }
      applyMotorCommand();
      Serial.println(F("PWM decreased."));
    } else if (c == 'p' || c == 'P') {
      printStatus();
    } else if (c == 'h' || c == 'H' || c == '?') {
      printHelp();
    }
  }

  unsigned long now = millis();
  if (now - lastReportMs >= 500) {
    lastReportMs = now;
    printStatus();
  }
}
