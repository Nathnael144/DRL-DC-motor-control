// Simple standalone motor test for Arduino Uno + L298N.
//
// Wiring:
//   ENA/PWMA -> D5
//   IN1      -> D7
//   IN2      -> D6
//
// Behavior:
//   wait 2 seconds after reset
//   run forward at strong PWM for 10 seconds
//   stop

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;

const int TEST_PWM = 200;

void setup() {
  pinMode(PWM_PIN, OUTPUT);
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);

  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);

  delay(2000);

  digitalWrite(IN1_PIN, HIGH);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, TEST_PWM);
  delay(10000);

  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);
}

void loop() {
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);
  delay(1000);
}
