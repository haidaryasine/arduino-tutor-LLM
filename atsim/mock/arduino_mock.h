// arduino_mock.h — minimal host-side emulation of the Arduino Uno API.
//
// The sketch is compiled with g++ together with this header and executed on
// the host in *virtual time*. Every observable action (pinMode, digitalWrite,
// analogWrite, tone, Serial output, input reads) is written to stdout as a
// trace line that the Python side interprets against the circuit netlist.
//
// Input pins are driven by a stimulus file produced from the circuit model
// (env SIM_STIM):
//   PULL <pin> U|D|N          external pull-up / pull-down / none
//   D <pin> <t_ms> H|L|Z      pin driven High / Low / not driven (open)
//   AN <pin> <t_ms> <0..1023> analog level on pin; AZ <pin> = floating
// Simulated duration: env SIM_MS (default 6000).
//
// Known simplifications (documented in the thesis): host `int` is 32-bit
// (AVR is 16-bit); no interrupts, timers or libraries beyond the core API.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

typedef uint8_t byte;
typedef bool boolean;

#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define INPUT_PULLUP 2
#define LED_BUILTIN 13
#define A0 14
#define A1 15
#define A2 16
#define A3 17
#define A4 18
#define A5 19

namespace __sim {
struct Stim { int pin; uint64_t t_us; char kind; int value; };
static uint64_t now_us = 0;
static uint64_t limit_us = 6000000ULL;
static int mode[20];
static bool mode_set[20];
static int out_level[20];
static int last_logged_write[20];
static int last_read[20];
static int last_tone[20];
static char pull[20];
static std::vector<Stim> dstim, astim;
static unsigned long rng = 12345;
static bool serial_begun = false;
static bool serial_warned = false;
static long serial_lines = 0;
static unsigned long api_calls = 0;
static std::string serial_buf;
static bool inited = false;


static inline bool is_pwm(int p) { return p == 3 || p == 5 || p == 6 || p == 9 || p == 10 || p == 11; }
static inline unsigned long rnd() { rng = rng * 1103515245UL + 12345UL; return (rng >> 16) & 0x7fff; }
static inline double t_ms() { return now_us / 1000.0; }
static int float_d[20];          // current random level of a floating digital pin
static uint64_t float_d_next[20];
static int float_a[20];          // current value of a floating analog pin
static uint64_t float_a_next[20];
// A floating input picks up noise/hand capacitance: it holds a random level for
// tens to hundreds of milliseconds, then changes unpredictably.
static int floating_digital(int pin) {
  if (now_us >= float_d_next[pin]) { float_d[pin] = (rnd() >> 4) & 1; float_d_next[pin] = now_us + (uint64_t)(40 + rnd() % 600) * 1000; }
  return float_d[pin];
}
static int floating_analog(int pin) {
  if (now_us >= float_a_next[pin]) { float_a[pin] = 250 + (int)(rnd() % 520); float_a_next[pin] = now_us + (uint64_t)(30 + rnd() % 300) * 1000; }
  return float_a[pin];
}

static void flush_serial() {
  if (!serial_buf.empty()) {
    if (serial_lines < 300) printf("S %.3f %s\n", t_ms(), serial_buf.c_str());
    serial_lines++;
    serial_buf.clear();
  }
}
static void finish(const char* why) {
  flush_serial();
  printf("E %.3f %s\n", t_ms(), why);
  fflush(stdout);
  exit(0);
}
static void advance(uint64_t us) {
  now_us += us;
  if (now_us >= limit_us) finish("time_limit");
}
static void tick() {
  if (++api_calls > 20000000UL) finish("call_limit");
}
static void init() {
  if (inited) return;
  inited = true;
  for (int i = 0; i < 20; i++) { mode[i] = INPUT; out_level[i] = 0; last_logged_write[i] = -1; last_read[i] = -1; last_tone[i] = -1; pull[i] = 'N'; mode_set[i] = false; float_d[i] = 0; float_d_next[i] = 0; float_a[i] = 0; float_a_next[i] = 0; }
  const char* ms = getenv("SIM_MS");
  if (ms) limit_us = (uint64_t)(atof(ms) * 1000.0);
  const char* f = getenv("SIM_STIM");
  if (f) {
    FILE* fp = fopen(f, "r");
    if (fp) {
      char kind[8]; int pin; double t; char val[16];
      while (fscanf(fp, "%7s", kind) == 1) {
        if (!strcmp(kind, "PULL")) { if (fscanf(fp, "%d %15s", &pin, val) == 2 && pin >= 0 && pin < 20) pull[pin] = val[0]; }
        else if (!strcmp(kind, "D")) { if (fscanf(fp, "%d %lf %15s", &pin, &t, val) == 3) dstim.push_back({pin, (uint64_t)(t * 1000), val[0], 0}); }
        else if (!strcmp(kind, "AN")) { if (fscanf(fp, "%d %lf %15s", &pin, &t, val) == 3) astim.push_back({pin, (uint64_t)(t * 1000), 'A', atoi(val)}); }
        else if (!strcmp(kind, "AZ")) { if (fscanf(fp, "%d %lf", &pin, &t) == 2) astim.push_back({pin, (uint64_t)(t * 1000), 'Z', 0}); }
      }
      fclose(fp);
    }
  }
}
static const Stim* latest(const std::vector<Stim>& v, int pin) {
  const Stim* best = nullptr;
  for (const auto& s : v) if (s.pin == pin && s.t_us <= now_us && (!best || s.t_us >= best->t_us)) best = &s;
  return best;
}
}  // namespace __sim

inline void pinMode(int pin, int m) {
  using namespace __sim; init(); tick();
  if (pin < 0 || pin >= 20) { printf("BADPIN %.3f pinMode %d\n", t_ms(), pin); return; }
  if (mode[pin] != m || !mode_set[pin]) printf("M %.3f %d %d\n", t_ms(), pin, m);
  mode[pin] = m; mode_set[pin] = true;
}
inline void digitalWrite(int pin, int v) {
  using namespace __sim; init(); tick();
  if (pin < 0 || pin >= 20) { printf("BADPIN %.3f digitalWrite %d\n", t_ms(), pin); return; }
  v = v ? 1 : 0;
  if (last_tone[pin] > 0) { last_tone[pin] = 0; printf("X %.3f %d\n", t_ms(), pin); }
  out_level[pin] = v;
  if (last_logged_write[pin] != v) { printf("W %.3f %d %d\n", t_ms(), pin, v); last_logged_write[pin] = v; }
}
inline int digitalRead(int pin) {
  using namespace __sim; init(); tick(); advance(5);
  if (pin < 0 || pin >= 20) { printf("BADPIN %.3f digitalRead %d\n", t_ms(), pin); return 0; }
  int v;
  if (mode[pin] == OUTPUT) v = out_level[pin];
  else {
    const Stim* s = latest(dstim, pin);
    char k = s ? s->kind : 'Z';
    if (k == 'H') v = 1;
    else if (k == 'L') v = 0;
    else if (mode[pin] == INPUT_PULLUP || (mode[pin] == INPUT && out_level[pin])) v = 1;  // internal pull-up
    else if (pull[pin] == 'U') v = 1;
    else if (pull[pin] == 'D') v = 0;
    else v = floating_digital(pin);  // floating input
  }
  if (last_read[pin] != v) { printf("R %.3f %d %d\n", t_ms(), pin, v); last_read[pin] = v; }
  return v;
}
inline int analogRead(int pin) {
  using namespace __sim; init(); tick(); advance(112);
  if (pin >= 0 && pin <= 5) pin += 14;  // analogRead(0) == analogRead(A0)
  if (pin < 14 || pin >= 20) { printf("BADPIN %.3f analogRead %d\n", t_ms(), pin); return 0; }
  const Stim* s = latest(astim, pin);
  int v;
  if (!s || s->kind == 'Z') v = floating_analog(pin);  // floating analog input
  else { v = s->value + (int)(rnd() % 5) - 2; if (v < 0) v = 0; if (v > 1023) v = 1023; }
  if (last_read[pin] < 0 || std::abs(last_read[pin] - v) > 8) { printf("N %.3f %d %d\n", t_ms(), pin, v); last_read[pin] = v; }
  return v;
}
inline void analogWrite(int pin, int val) {
  using namespace __sim; init(); tick();
  if (pin < 0 || pin >= 20) { printf("BADPIN %.3f analogWrite %d\n", t_ms(), pin); return; }
  if (mode[pin] != OUTPUT) { printf("M %.3f %d %d\n", t_ms(), pin, OUTPUT); mode[pin] = OUTPUT; }
  int eff;
  if (!is_pwm(pin)) {  // Uno core: non-PWM pins are on/off at 128
    eff = (val < 128) ? 0 : 255;
  } else if (val == 0 || val == 255) eff = val;
  else eff = val & 0xFF;  // the 8-bit compare register silently wraps values > 255
  if (last_logged_write[pin] != 1000 + eff) { printf("A %.3f %d %d %d\n", t_ms(), pin, eff, val); last_logged_write[pin] = 1000 + eff; }
  out_level[pin] = eff >= 128;
}
inline void tone(int pin, unsigned int freq, unsigned long duration = 0) {
  using namespace __sim; init(); tick();
  if (mode[pin] != OUTPUT) { mode[pin] = OUTPUT; }
  if (last_tone[pin] != (int)freq || duration) { printf("T %.3f %d %u %lu\n", t_ms(), pin, freq, duration); last_tone[pin] = (int)freq; }
}
inline void noTone(int pin) {
  using namespace __sim; init(); tick();
  if (last_tone[pin] > 0) printf("X %.3f %d\n", t_ms(), pin);
  last_tone[pin] = 0;
}
inline void delay(unsigned long ms) { __sim::init(); __sim::tick(); __sim::advance((uint64_t)ms * 1000); }
inline void delayMicroseconds(unsigned int us) { __sim::init(); __sim::tick(); __sim::advance(us); }
inline unsigned long millis() { __sim::init(); __sim::tick(); __sim::advance(1); return (unsigned long)(__sim::now_us / 1000); }
inline unsigned long micros() { __sim::init(); __sim::tick(); __sim::advance(1); return (unsigned long)__sim::now_us; }
inline long map(long x, long in_min, long in_max, long out_min, long out_max) {
  if (in_max == in_min) return out_min;
  return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min;
}
inline long random(long howbig) { return howbig <= 0 ? 0 : (long)(__sim::rnd() % howbig); }
inline long random(long lo, long hi) { return hi <= lo ? lo : lo + random(hi - lo); }
inline void randomSeed(unsigned long s) { __sim::rng = s; }
#define constrain(amt, low, high) ((amt) < (low) ? (low) : ((amt) > (high) ? (high) : (amt)))

struct __SerialMock {
  void begin(long) { __sim::init(); if (!__sim::serial_begun) printf("SB %.3f\n", __sim::t_ms()); __sim::serial_begun = true; }
  void end() {}
  int available() { return 0; }
  int read() { return -1; }
  operator bool() { return true; }
  void emit(const std::string& s, bool nl) {
    using namespace __sim; init(); tick();
    if (!serial_begun) {
      if (!serial_warned) { printf("SNB %.3f\n", t_ms()); serial_warned = true; }
      return;  // without Serial.begin() nothing reaches the Serial Monitor
    }
    serial_buf += s;
    if (nl) flush_serial();
  }
  static std::string num(double v) { char b[64]; if (std::fabs(v - std::llround(v)) < 1e-9) snprintf(b, 64, "%lld", (long long)std::llround(v)); else snprintf(b, 64, "%.2f", v); return b; }
  void print(const char* s) { emit(s, false); }
  void print(const std::string& s) { emit(s, false); }
  void print(char c) { emit(std::string(1, c), false); }
  void print(int v) { emit(num(v), false); }
  void print(unsigned int v) { emit(num(v), false); }
  void print(long v) { emit(num(v), false); }
  void print(unsigned long v) { emit(num(v), false); }
  void print(double v) { emit(num(v), false); }
  void println() { emit("", true); }
  void println(const char* s) { emit(s, true); }
  void println(const std::string& s) { emit(s, true); }
  void println(char c) { emit(std::string(1, c), true); }
  void println(int v) { emit(num(v), true); }
  void println(unsigned int v) { emit(num(v), true); }
  void println(long v) { emit(num(v), true); }
  void println(unsigned long v) { emit(num(v), true); }
  void println(double v) { emit(num(v), true); }
};
static __SerialMock Serial;

void setup();
void loop();
