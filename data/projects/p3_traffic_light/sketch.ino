const int GREEN_PIN = 8;
const int YELLOW_PIN = 9;
const int RED_PIN = 10;

void setLights(int g, int y, int r) {
  digitalWrite(GREEN_PIN, g);
  digitalWrite(YELLOW_PIN, y);
  digitalWrite(RED_PIN, r);
}

void setup() {
  pinMode(GREEN_PIN, OUTPUT);
  pinMode(YELLOW_PIN, OUTPUT);
  pinMode(RED_PIN, OUTPUT);
}

void loop() {
  setLights(HIGH, LOW, LOW);
  delay(3000);
  setLights(LOW, HIGH, LOW);
  delay(1000);
  setLights(LOW, LOW, HIGH);
  delay(3000);
}
