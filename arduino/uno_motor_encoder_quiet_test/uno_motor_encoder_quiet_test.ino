// Quiet motor + encoder validation for Arduino Uno.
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
// Behavior:
//   - wait 2 seconds after reset
//   - zero the encoder count
//   - run forward for 3 seconds
//   - stop
//   - print final encoder count every second

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t ENC_A_PIN = 2;
const uint8_t ENC_B_PIN = 3;

const int TEST_PWM = 160;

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
  pinMode(PWM_PIN, OUTPUT);
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(ENC_A_PIN, INPUT_PULLUP);
  pinMode(ENC_B_PIN, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(ENC_A_PIN), handleEncoderA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B_PIN), handleEncoderB, CHANGE);

  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);

  Serial.begin(115200);
  delay(2000);

  noInterrupts();
  encoderCount = 0;
  interrupts();

  digitalWrite(IN1_PIN, HIGH);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, TEST_PWM);
  delay(3000);

  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);

  delay(300);
  Serial.println(F("Quiet test complete."));
}

void loop() {
  noInterrupts();
  long count = encoderCount;
  interrupts();

  Serial.print(F("finalCount="));
  Serial.println(count);
  delay(1000);
}
