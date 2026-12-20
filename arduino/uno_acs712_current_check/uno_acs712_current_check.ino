// Safe ACS712 current sensor check for Arduino Uno.
//
// Wiring:
//   ACS712 VCC -> 5V
//   ACS712 GND -> GND
//   ACS712 OUT -> A0
//
// Motor driver control pins are forced LOW so the motor stays off.
// The sketch reports raw ADC and estimated voltage/current once per second.

const uint8_t PWM_PIN = 5;
const uint8_t IN1_PIN = 7;
const uint8_t IN2_PIN = 6;
const uint8_t CURRENT_PIN = A0;

// For common ACS712-05B modules:
//   sensitivity ~185 mV/A
//   zero-current output ~ Vcc/2
const float ADC_REF_V = 5.0f;
const float ADC_COUNTS = 1023.0f;
const float ACS712_ZERO_V = 2.5f;
const float ACS712_SENSITIVITY_V_PER_A = 0.185f;

void setup() {
  pinMode(PWM_PIN, OUTPUT);
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);

  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  analogWrite(PWM_PIN, 0);

  Serial.begin(115200);
  delay(1500);
  Serial.println(F("META,experiment,acs712_current_check"));
  Serial.println(F("META,columns,time_ms,raw_adc,voltage_v,current_a"));
}

void loop() {
  int raw = analogRead(CURRENT_PIN);
  float voltage = (raw * ADC_REF_V) / ADC_COUNTS;
  float current = (voltage - ACS712_ZERO_V) / ACS712_SENSITIVITY_V_PER_A;

  Serial.print(F("DATA,"));
  Serial.print(millis());
  Serial.print(F(","));
  Serial.print(raw);
  Serial.print(F(","));
  Serial.print(voltage, 4);
  Serial.print(F(","));
  Serial.println(current, 4);

  delay(1000);
}
