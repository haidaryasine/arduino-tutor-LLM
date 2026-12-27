const int BUTTON_PIN = 2;
const int BUZZER_PIN = 9;

void setup() {
  pinMode(BUTTON_PIN, INPUT_PULLUP);
}

void loop() {
  if (digitalRead(BUTTON_PIN) == LOW) {
    tone(BUZZER_PIN, 262);
  } else {
    noTone(BUZZER_PIN);
  }
}
