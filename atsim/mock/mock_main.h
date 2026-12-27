// mock_main.h — included after the sketch; runs setup() once and loop() forever
// in virtual time until SIM_MS is reached.
#pragma once
int main() {
  __sim::init();
  setup();
  for (;;) {
    loop();
    __sim::advance(50);  // each pass through loop() costs a little time
    __sim::tick();
  }
  return 0;
}
