// door_logic.h -- how the doorbell turns model outputs into decisions. THIS IS THE FILE TO IMPROVE.
//
// Two steps:
//   1. Detector: the models run on sliding windows many times a second. A Detector decides when a
//      run of outputs really is a word or a gesture: sure enough (thr), several runs in a row agree
//      (need), and not too soon after the last one (cool).
//   2. Door: the rules of the door. A wave or knock wakes it ("visitor"); within `awake` seconds
//      one command is taken; tilt is the owner's do-not-disturb; everything else is ignored.
//
// All the numbers live in Settings and can be changed without re-uploading:  SET word_thr=0.9
// doorbell_twin.py runs exactly this logic on your laptop, so you can try settings in seconds.
//
// TEAM 25's IMPROVEMENT (DOOR_LOGIC_V2 = 1): average, then decide ONCE per movement.
//   The kit's Detector fires when `need` outputs in a row agree. On our day 1 that failed in two ways:
//   a tilt that has only just entered the 2 s window looks like a confident "knock", and one wave stays in the
//   window longer than the 2 s cool-down, so it counts twice. Higher thresholds do not help: the wrong
//   outputs are confident. V2 averages the last `need` outputs (short confusions are outvoted), and after a
//   detection it stays locked until the average says idle / silence again (one movement, one event).
//   One exception to the lock: a SHAKE may follow a wave or knock at once. An urgent visitor often starts shaking
//   before the wake-up gesture has left the 2 s window. After a tilt the lock always holds, because turning the
//   device back can look like a shake. (Added after days 3 to 12 showed missed urgents; tested on days 13 to 32.)
//   The setting names are the same, but with V2 `need` means "how many outputs to average".
//   Set DOOR_LOGIC_V2 to 0 and upload again to get the kit's original logic for the "before" runs.
#pragma once
#include <string.h>
#ifndef DOOR_LOGIC_V2
#define DOOR_LOGIC_V2 1
#endif

#if DOOR_LOGIC_V2
// Chosen on day 1 only, then frozen. 1 run = 5 hops = 0.1 s, so gestures average 1.1 s and words 0.4 s.
struct Settings {
  int   word_hop = 5;       // run the word model every N feature frames (1 frame = 20 ms)
  float word_thr = 0.80f;   // how sure the AVERAGE must be (softmax probability)
  int   word_need = 4;      // how many runs to average
  float word_cool = 0.0f;   // extra seconds to ignore words after one is found (the lock already does this)
  int   gest_hop = 5;       // run the gesture model every N motion samples (1 sample = 20 ms)
  float gest_thr = 0.50f;
  int   gest_need = 11;
  float gest_cool = 0.0f;
  float awake = 6.0f;       // seconds the door stays awake after a visitor
};
#else
struct Settings {
  int   word_hop = 10;      // run the word model every N feature frames (1 frame = 20 ms)
  float word_thr = 0.80f;   // how sure (softmax probability)
  int   word_need = 2;      // this many runs in a row must agree
  float word_cool = 1.0f;   // seconds to ignore words after one is found
  int   gest_hop = 10;      // run the gesture model every N motion samples (1 sample = 20 ms)
  float gest_thr = 0.80f;
  int   gest_need = 2;
  float gest_cool = 2.0f;
  float awake = 6.0f;       // seconds the door stays awake after a visitor
};
#endif
static Settings S;

// SET name=value. Returns false if the name is unknown.
static bool settingsSet(const char *name, const char *val) {
  float v = atof(val);
  if (!strcmp(name, "word_hop")) S.word_hop = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "word_thr")) S.word_thr = v;
  else if (!strcmp(name, "word_need")) S.word_need = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "word_cool")) S.word_cool = v;
  else if (!strcmp(name, "gest_hop")) S.gest_hop = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "gest_thr")) S.gest_thr = v;
  else if (!strcmp(name, "gest_need")) S.gest_need = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "gest_cool")) S.gest_cool = v;
  else if (!strcmp(name, "awake")) S.awake = v;
  else return false;
  return true;
}

#if DOOR_LOGIC_V2
struct Detector {
  static const int MAX_AVG = 32, MAX_CLASSES = 8;
  int ignoreA = -1, ignoreB = -1;    // classes that are never an event (_unknown/_silence, or idle)
  float hist[MAX_AVG][MAX_CLASSES] = {};   // the last outputs, a ring buffer (1 KB)
  int pos = 0;
  bool locked = false;
  int lastClass = -1;                // what fired last
  float lastFire = -1e9f;
  // returns the class if this run of the model completes a detection, else -1
  int step(float t, const float *p, int n, float thr, int need, float cool) {
    if (need > MAX_AVG) need = MAX_AVG;
    if (n > MAX_CLASSES) n = MAX_CLASSES;
    for (int i = 0; i < n; i++) hist[pos][i] = p[i];
    pos = (pos + 1) % MAX_AVG;
    float avg[MAX_CLASSES];
    int k = 0;
    for (int i = 0; i < n; i++) {                        // average of the last `need` outputs (zeros before the start)
      float s = 0;
      for (int j = 1; j <= need; j++) s += hist[(pos - j + MAX_AVG) % MAX_AVG][i];
      avg[i] = s / need;
      if (avg[i] > avg[k]) k = i;
    }
    float quiet = (ignoreA >= 0 ? avg[ignoreA] : 0) + (ignoreB >= 0 ? avg[ignoreB] : 0);
    if (locked && quiet >= 0.5f) locked = false;         // the movement (or word) is over: ready for the next one
    // the gesture detector is the one with a single ignored class; there 1 = wave, 4 = knock, 3 = shake
    bool urgent = ignoreB < 0 && k == 3 && (lastClass == 1 || lastClass == 4);
    if ((locked && !urgent) || k == ignoreA || k == ignoreB || avg[k] < thr || t - lastFire < cool - 1e-3f) return -1;
    locked = true; lastFire = t; lastClass = k;
    return k;
  }
};
#else
struct Detector {
  int ignoreA = -1, ignoreB = -1;    // classes that are never an event (_unknown/_silence, or idle)
  int last = -1, run = 0;
  float lastFire = -1e9f;
  // returns the class if this run of the model completes a detection, else -1
  int step(float t, const float *p, int n, float thr, int need, float cool) {
    int k = 0;
    for (int i = 1; i < n; i++) if (p[i] > p[k]) k = i;
    if (k == ignoreA || k == ignoreB || p[k] < thr) { last = -1; run = 0; return -1; }
    run = (k == last) ? run + 1 : 1;
    last = k;
    if (run >= need && t - lastFire >= cool - 1e-3f) { lastFire = t; run = 0; return k; }   // 1 ms tolerance: float rounding
    return -1;
  }
};
#endif

// actions, in the order the laptop knows them
enum Action { A_NONE = -1, A_VISITOR = 0, A_RING, A_MESSAGE, A_CANCEL, A_URGENT, A_DND };
static const char *ACTION_NAMES[] = {"visitor", "ring", "message", "cancel", "urgent", "dnd"};

// word classes:    0 on, 1 off, 2 stop, 3 go, 4 _unknown, 5 _silence
// gesture classes: 0 idle, 1 wave, 2 circle, 3 shake, 4 knock, 5 tilt
struct Door {
  float awakeUntil = -1.0f;
  int onWord(float t, int w) {
    if (t > awakeUntil + 1e-3f) return A_NONE;            // asleep: a passer-by, ignore
    int a = (w == 3) ? A_RING : (w == 0) ? A_MESSAGE : (w == 1 || w == 2) ? A_CANCEL : A_NONE;
    if (a != A_NONE) awakeUntil = -1.0f;                  // one command, then sleep
    return a;
  }
  int onGesture(float t, int g) {
    if (g == 1 || g == 4) { awakeUntil = t + S.awake; return A_VISITOR; }   // wave, knock
    if (g == 5) return A_DND;                                                // tilt
    if (t > awakeUntil + 1e-3f) return A_NONE;
    int a = (g == 2) ? A_MESSAGE : (g == 3) ? A_URGENT : A_NONE;
    if (a != A_NONE) awakeUntil = -1.0f;
    return a;
  }
};
