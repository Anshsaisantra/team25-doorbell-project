"""make_report.py -- builds the project report. Team 25.
    .venv/bin/python make_report.py
Board numbers come only from run_25*_before*.json, run_25*_final*.json (valid runs) and board_check.json; twin numbers from
report/twin_results.json. While anything is missing the file is called ..._DRAFT.pdf and the gaps are red."""
import csv, glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak
from doorbell_twin import Model, GESTURES
from score_scene import score

MISSING = []
BLUE = colors.HexColor("#1f5fa8")
B = ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, leading=15, spaceAfter=7)
H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=14.5, leading=19, textColor=BLUE, spaceBefore=12, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=14, spaceBefore=5, spaceAfter=3)
C = ParagraphStyle("c", fontName="Helvetica", fontSize=9, leading=11.8)
CH = ParagraphStyle("ch", parent=C, fontName="Helvetica-Bold", textColor=colors.white)
CAP = ParagraphStyle("cap", parent=C, textColor=colors.HexColor("#555555"), spaceAfter=7)
story = []
def P(t, s=B): story.append(Paragraph(t, s))
def bullets(*xs):
    for x in xs: story.append(Paragraph(x, ParagraphStyle("li", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=3), bulletText="•"))
def need(what):
    MISSING.append(what); return f'<font color="red"><b>[{what}]</b></font>'
def table(rows, widths, cap=None):
    t = Table([[Paragraph(str(x), CH if i == 0 else C) for x in r] for i, r in enumerate(rows)], colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), BLUE), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3fa")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#c5cfdd")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(KeepTogether([t, Spacer(1, 2), Paragraph(cap, CAP)] if cap else [t, Spacer(1, 6)]))

# ---------------------------------------------------------------- data
def board(day, tag):
    fs = [f for f in glob.glob(f"run_25{'' if day == 1 else '_day2'}_{tag}*.json") if not f.endswith("_score.json")]
    rs = [r for r in (json.load(open(f)) for f in fs) if r.get("valid") and r["source"] == "board" and r.get("speed") == 1.0 and r["seconds"] >= 299]
    if not rs: return None
    r = max(rs, key=lambda r: r["created"])
    r["score"] = score(r, json.load(open(f"scene_25{'' if day == 1 else '_day2'}_truth.json")))
    return r
RUN = {(d, t): board(d, t) for d in (1, 2) for t in ("before", "final")}
BC = json.load(open("board_check.json")) if os.path.exists("board_check.json") else None
TW = json.load(open("report/twin_results.json"))
fin, fin2 = RUN[1, "final"], RUN[2, "final"]
s = fin["summary"] if fin else None
def f1(a): return 2 * a["correct"] / (a["true"] + a["taken"])
def rp(a): return f"{a['correct'] / a['true']:.2f} / {a['correct'] / a['taken']:.2f}"

# figure: the tilt that looked like a knock (day 1)
z = np.load("scene_25.npz"); M = Model("model_gesture.npz")
js = np.arange(int(57.8 * 50), int(63.2 * 50), 5); hist = np.array([M(z["imu"][j - 99:j + 1]) for j in range(js[0] - 50, js[-1] + 1, 5)])
raw = hist[10:]; avg = np.array([hist[i:i + 11].mean(0) for i in range(len(js))]); t = (js + 1) / 50
fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.3), sharex=True)
for a, d, ti in ((ax[0], raw, "each model output"), (ax[1], avg, "average of 11 outputs (1.1 s)")):
    for c, col in (("idle", "#9aa4b1"), ("knock", "#d1495b"), ("tilt", "#1f5fa8")): a.plot(t, d[:, GESTURES.index(c)], color=col, lw=1.8, label=c)
    a.set_ylim(-.03, 1.05); a.set_ylabel("probability", fontsize=8); a.set_title(ti, fontsize=8.5, loc="left"); a.tick_params(labelsize=7.5); a.spines[["top", "right"]].set_visible(False)
ax[1].axhline(.5, color="k", lw=.7, ls=":"); fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7.5, ncol=3, frameon=False, loc="upper right"); ax[1].set_xlabel("time in day 1 (s); true tilt at 59.1 s", fontsize=8)
fig.tight_layout(); fig.savefig("figures/tilt_trace.png", dpi=180); plt.close(fig)

# ---------------------------------------------------------------- 1
story.append(Paragraph("The Complete Smart Doorbell", ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=20, leading=25)))
P("AI255TBD Edge AI, Course Project. <b>Team 25, HotBox</b>: " + ", ".join(r["member"] for r in csv.DictReader(open("report/who_did_what.csv"))))
P("<b>Summary.</b> Our ESP32-S3 doorbell computes MFCC features, runs a word model and a gesture model, and turns their outputs into door actions. A hub on the "
  "laptop adds the battery estimate of our Assignment 1 model and a reply. Our improvement is in <i>door_logic.h</i>: average the model outputs and decide once "
  f"per movement. On 20 simulated days used for no decision, action F1 rose from {f1(TW['days13_32']['kit']):.2f} to {f1(TW['days13_32']['v3']):.2f} and false wake-ups fell from "
  f"{TW['days13_32']['kit']['false_wakes_per_hour']:.0f} to {TW['days13_32']['v3']['false_wakes_per_hour']:.0f} per streamed hour (laptop twin).")
P("1. The system and our decisions", H)
table([["Part", "Our choice", "Why"],
 ["Word model", "QAT, 8-bit, 637-64-32-6, 43,416 B", "Held-out accuracy 0.903 against 0.889 for float. That is 1 clip of 72, so we call it equal to float at a quarter of the size."],
 ["Gesture model", "QAT, 8-bit, 600-64-32-6, 41,048 B", "0.925 against 0.908 for float (2 windows of 120). Same reasoning."],
 ["Not 2-bit", "QAT 2-bit rejected", "Stored one weight per byte, it is no smaller and no faster. It is also less sure: with the kit's settings on day 1 it found 10/17 words and 15/25 gestures, against 16/17 and 22/25 at 8 bits. Packed, its 81,000 weights would need about a quarter of the space, but also a new kernel that unpacks them."],
 ["Placement, kernel", "Both in SRAM, ESP-NN SIMD", "In Assignment 4 our 8-bit gesture model took 641 us this way and 3,892 us from flash with the C loop. Both models together need about 84 KB of SRAM."],
 ["Detection", "Word: every 0.1 s, average 4, threshold 0.8. Gesture: every 0.1 s, average 11, threshold 0.5", "Chosen on day 1 from the middle of a region of good settings, not a single best point."],
 ["MFCC features", "<i>features.h</i> from our Assignment 2", "It skips the empty part of each mel filter. On 60 s of day 1 sound it gives the kit's features to within 0.0001, in well under half the time (section 3)."],
 ["Reply", "Template", "Instant, offline, and can only say what we wrote."]], [28, 50, 96], "Table 1. Choices. Held-out accuracy is from project_models.ipynb.")
P("<b>What runs where.</b> The laptop streams 16 kHz sound and 50 Hz motion over USB. The board turns every 20 ms of sound into 13 MFCCs and keeps the last 49 frames and the last 100 motion samples. Ten times a second each model reads its window. The detectors turn the outputs into events, the door rules turn events into actions, and only those leave the board. The hub keeps do not disturb, counts visitors, asks the Assignment 1 server for the days of battery left, and writes the reply.")

# ---------------------------------------------------------------- 2 improvement
P("2. The deliberate improvement: decide once per movement", H)
P("With the kit's logic most mistakes were false gestures, and they had two causes we could see in the model outputs. <b>Half-filled windows:</b> the window is 2 s long, so a "
  "tilt that has only just entered it looks like a knock, with probability up to 0.98 (figure, top). <b>Repeats:</b> one wave stays in the window for longer than the 2 s cool-down, "
  "so it counted twice. A higher threshold cannot fix this, because the wrong outputs are confident.")
story.append(Image("figures/tilt_trace.png", width=160 * mm, height=160 * mm * 3.3 / 7.2))
P("Figure 1. A tilt on day 1. Top: the kit's logic sees two confident knock outputs and wakes the door. Bottom: in the average, knock never reaches 0.5 before tilt does, and the lock then covers the movement back.", CAP)
bullets("<b>Average</b> the last N outputs, so a short confusion is outvoted.",
        "<b>Lock</b> after a detection until the average says idle (or silence) again: one movement, one event.",
        "<b>One exception:</b> a shake may follow a wave or knock at once. Our first version locked these out and missed urgent visitors. After a tilt the lock always holds.")
table([["Same models, twin", "Day 1", "Day 2", "Days 3-12", "Days 13-32", "Urgent, days 13-32", "False wake-ups/h, days 13-32"]] +
 [[n, rp(TW["day1"][k]), rp(TW["day2"][k]), f"F1 {f1(TW['days3_12'][k]):.3f}", f"F1 {f1(TW['days13_32'][k]):.3f}",
   "{correct}/{true}, {false} false".format(**TW["days13_32"][k]["per_action"]["urgent"]), TW["days13_32"][k]["false_wakes_per_hour"]]
  for n, k in (("Before: kit logic", "kit"), ("Our first version", "v2"), ("After: final", "v3"))], [34, 22, 22, 22, 22, 28, 24],
 "Table 2. Actions, recall / precision or F1, from the twin. Models identical in every row. The logic and its own settings are what changed.")
P("<b>How the days were used.</b> Settings were chosen on day 1 and then frozen, so the perfect day 1 score is optimistic. Day 2 and days 3-12 were unseen for our first version. Days 3-12 "
  "then showed the missed urgent shakes, and we used them to design the exception. That is a change to the logic after the day 1 freeze, so days 3-12 are no longer a fair test of it. "
  "We froze the rule and tested it once on 20 new days (13-32). To check that the gain was not only tuning, we also tuned the kit's logic on day 1: it reached F1 0.860 on days 13-32, "
  "where our final version reached 0.952.")

pa_ = lambda k, a: "{correct}/{true}, {false} false".format(**TW["days13_32"][k]["per_action"][a])
table([["Action, days 13-32", "Kit logic", "Our first version", "Final"]] + [[a] + [pa_(k, a) for k in ("kit", "v2", "v3")] for a in ("visitor", "ring", "message", "cancel", "urgent", "dnd")], [40, 44, 44, 44],
 "Table 3. The same 20 days by action (correct / true). The largest gain is 84 false visitors down to 8.")
P("<b>Choosing the settings.</b> We tried averages of 0.6 to 1.8 s and thresholds of 0.4 to 0.7 on day 1. At threshold 0.5, averages of 10 and 11 outputs gave a gesture F1 of 1.000 and averages of 12 to 14 gave 0.980, so our choice does not depend on one exact value. "
  "Much shorter averages let the short confusions through again (0.880 at 6 outputs). Much longer ones miss short gestures (0.889 at 18 outputs) and add delay.")

# ---------------------------------------------------------------- 3 cost
P("3. Cost breakdown", H)
def us(k): return f"{s[k]:,} us" if s else need("board run")
def share(k): return f"{100 * s[k] / 1e6 / fin['seconds']:.3f} %" if s else need("board run")
other = s and max(s["busy_total_us"] - sum(s[k] for k in ("feat_total_us", "word_total_us", "gest_total_us", "detect_total_us", "send_total_us")), 0)
hub = [r for r in (fin["hub_replies"] if fin else []) if "error" not in r]
med = lambda k: f"{np.median([r['timings_ms'][k] for r in hub]):.1f} ms" if hub else need("board run with hub")
runs = s and s["word_runs"] + s["gest_runs"]
table([["Stage", "Where", "Memory (bytes, where)", "Time per run", "Runs per second", "Share of processor"],
 ["MFCC features (A2)", "board", "61,988 (tables and work space; 8,192 of it only for the old slow mode) + 1,920 sound buffer, SRAM", us("feat_avg_us"), "50", share("feat_total_us")],
 ["Word model (A3)", "board", "43,416 weights, SRAM + 2,548 input window", us("word_avg_us"), "10", share("word_total_us")],
 ["Gesture model (A4)", "board", "41,048 weights, SRAM + 2,400 input window", us("gest_avg_us"), "10", share("gest_total_us")],
 ["Both models, shared", "board", "2,048 activation buffers, SRAM", "-", "-", "-"],
 ["Detection + door rules", "board", "about 2,100 (two histories of 32 x 8 floats)", f"{s['detect_total_us'] / runs:.1f} us" if s else need("board run"), "20", share("detect_total_us")],
 ["Sending results", "board", "under 1 KB, stack", f"{s['send_total_us'] / max(s['events'] + s['actions'], 1):.0f} us per frame" if s else need("board run"), f"{(s['events'] + s['actions']) / fin['seconds']:.2f}" if s else need("board run"), share("send_total_us")],
 ["Framing, CRC, buffers", "board", "2,061 frame buffer + 1,024 CRC table", f"{other / s['frames_ok']:.0f} us per frame" if s else need("board run"), "100", f"{100 * other / 1e6 / fin['seconds']:.3f} %" if s else need("board run")],
 ["<b>Total busy</b>", "board", "", "", "", share("busy_total_us")],
 ["Link: board to hub", "USB", f"{s['bytes_out']:,} bytes per day" if s else need("board run"), "", "", ""],
 ["Battery model (A1)", "laptop", "1,540 (385 float32 parameters)", med("battery"), "per decision", "-"],
 ["Reply (template)", "laptop", "negligible", med("reply"), "per decision", "-"]], [33, 14, 49, 28, 24, 26],
 "Table 4. Final system, day 1. Times are measured on the board; laptop rows are medians over the day's decisions and include the HTTP call. Memory is computed from the code.")
if BC:
    g = {}
    for r in BC["bench"]:
        if r["warm"] and r["cold"]: g[r["model"], r["place"], r["kernel"]] = f"{r['warm']['avg_us']:,.0f} / {r['cold']['avg_us']:,.0f}"
    ks = ("c", "ansi", "simd")
    table([["Model, weights in"] + [f"{k}: warm / cold (us)" for k in ks]] + [[f"{m}, {p}"] + [g.get((m, p, k), "did not fit") for k in ks] for m in ("word", "gesture") for p in ("flash", "sram", "psram")],
          [40, 44, 44, 44], "Table 5. board_check.py: every placement and kernel.")
bf = RUN[1, "before"]
if BC: P("SRAM with SIMD is the fastest of the nine combinations for both models: 5.2 times faster than flash with the C loop for the word model and 5.5 times for the gesture model. Warm and cold times are nearly equal even from flash, "
        "probably because each model is larger than the data cache, so its weights are fetched again in every run. SIMD gains most from SRAM, because then the arithmetic and not the memory is the limit.")
if s and bf: P(f"<b>Features.</b> The largest computing stage was not a model but the MFCCs: {bf['summary']['feat_avg_us']:,} us per frame with the kit's <i>features.h</i> (baseline runs), {s['feat_avg_us']:,} us with ours from Assignment 2, "
        f"{bf['summary']['feat_avg_us'] / s['feat_avg_us']:.1f} times faster. They run 50 times a second, so this saves more processor time than both models use together. \"Framing, CRC, buffers\" is now the largest share. It is the price of simulating the sensors over USB and would not exist with a real microphone.")
if not BC: P(need("board_check.json: table of both models in every placement and kernel"))
P(f"<b>Bytes.</b> Into the board on day 1: {format(s['bytes_in'], ',') if s else need('board run')}. Out: {format(s['bytes_out'], ',') if s else need('board run')}. The raw sound alone is 300 s x 16,000 samples x 2 bytes = "
  "9,600,000 bytes, and that is what would leave the house if the board sent it.")
pi, pa = 3.3 * 0.0476, 3.3 * 0.0879
if s:
    busy = s["busy_total_us"] / 1e6; ex = (pa - pi) * busy; ba = pi * fin["seconds"]; ai = sum(s[k] for k in ("feat_total_us", "word_total_us", "gest_total_us")) / 1e6
    e = f"With {busy:.2f} s busy in {fin['seconds']:.0f} s, the day costs {pi:.3f} x {fin['seconds']:.0f} + {pa - pi:.3f} x {busy:.2f} = <b>{ba + ex:.1f} J</b>, of which {ex:.2f} J ({100 * ex / (ba + ex):.1f} %) is processing. Most of that is receiving the simulated sensors over USB: the features and both models together account for only {(pa - pi) * ai:.1f} J."
else: e = f"Idle baseline: {pi:.3f} x 300 = {pi * 300:.1f} J per day. Processing: {pa - pi:.3f} W x busy time, " + need("busy time from the board run") + "."
P(f"<b>Energy (estimate from datasheet values, not a measurement).</b> ESP32-S3 datasheet v2.2, Table 5-9, 240 MHz, radios off, peripheral clocks on, 3.3 V: idle (WAITI) 47.6 mA = {pi:.3f} W; one core running "
  f"128-bit instructions 87.9 mA = {pa:.3f} W. {e} We use the active value for every stage, which overstates the stages that do not use SIMD. The idle value is probably too low for this sketch, because it polls for "
  "bytes instead of sleeping. The external flash and PSRAM are not included.")
P(f"<b>Battery.</b> Most of the energy (about 85 %) is the idle baseline. At {pi:.3f} W, a 10 Wh battery (an example size) would last about {10 / pi / 24:.1f} days however fast our models are. A faster kernel saves little unless "
  "the chip sleeps in the time it frees, and our board never sleeps. More visitors add very little compute, because both models run 10 times a second whether or not anyone is there; in a real product they "
  "would cost radio and chime energy. Our A1 model sees none of this: its inputs are voltage, temperature, rings per day, signal and age. It would see more visitors, but not a change of kernel or hop. "
  "The estimate also falls during a day (from 59 to 18 days between the first and the last decision of day 2). The battery did not drain: the hub passes the visitors <i>so far</i> as rings per day, so that input keeps growing.")
lat = f"{np.mean([r['from_board_ms'] for r in hub]):.0f} ms on average (at most {max(r['from_board_ms'] for r in hub):.0f} ms)" if hub else need("board run with hub")
P(f"<b>Latency.</b> From the true moment to the board's decision: {str(fin['score']['actions']['latency_avg_s']) + ' s' if fin else need('board run')} on average on day 1. From the decision to the hub's reply: {lat}. "
  "Averaging costs almost nothing here: on the twin the final logic takes 0.69 s against 0.63 s for the kit. The wait is for the movement to fill the window, not for the processor.")

# ---------------------------------------------------------------- 4 evaluation
P("4. Evaluation", H)
def br(d, tg):
    r = RUN[d, tg]
    if not r: return [need("board run")] * 5
    a = r["score"]["actions"]; return [rp({**a, "taken": a["taken"]}), f"{r['score']['word']['recall']:.2f} / {r['score']['word']['precision']:.2f}", f"{r['score']['gesture']['recall']:.2f} / {r['score']['gesture']['precision']:.2f}", r["score"]["false_wakes_per_hour"], a["latency_avg_s"]]
table([["Board, SRAM + SIMD", "Actions R / P", "Words R / P", "Gestures R / P", "False wake-ups/h", "Delay (s)"]] +
 [[f"Day {d}, {n}"] + br(d, tg) for d in (1, 2) for n, tg in (("baseline", "before"), ("final", "final"))], [38, 28, 28, 28, 28, 24],
 "Table 6. Board runs, recall / precision. Only valid runs are used.")
P("<b>Board against twin.</b> In all four runs the board gave exactly the detections that the laptop twin predicted, also with the SIMD kernel. That is why we trust the twin for the 30 further days, which would take 2.5 hours per version on the board. Two earlier tries of the final runs were invalid and were repeated: "
  "day 1 never started, and day 2 lost only the board's closing summary after all its decisions had arrived.")
P("<b>Two kinds of numbers.</b> On clips and windows the models get 0.90 and 0.93. On the stream, the same models with the kit's logic give a false gesture about every minute of the day. A test window always holds one complete "
  "gesture. The stream mostly shows windows that hold half of one, or the movement back, which the model never saw in training. Each event also gives many chances to be wrong, and the logic must turn them into one decision. "
  "In the other direction, the logic can beat the model, because it combines many outputs.")
P(f"<b>Operating point.</b> We chose high precision, and accept a little less recall. A doorbell that rings for nobody gets switched off, and then it protects no one. On days 13-32 precision is "
  f"{TW['days13_32']['v3']['correct'] / TW['days13_32']['v3']['taken']:.2f} and recall {TW['days13_32']['v3']['correct'] / TW['days13_32']['v3']['true']:.2f}. Urgent is the exception, where we lean towards recall. "
  "One day has about 40 actions, so one action moves recall by 2 to 3 points. We therefore rely on the 20 days together and not on the difference between two single days.")
P("Three mistakes (day 2, final logic, from the twin)", H2)
bullets("<b>9.8 s, a tilt taken for a wave.</b> The model said wave (0.98) for the first 0.7 s and tilt only from 10.4 s, so the average crossed 0.5 on the wrong class. This one error has three costs: a false visitor, a missed "
        "do not disturb (so the hub's state is the wrong way round for the rest of the day), and a false urgent at 12.7 s, when the movement back looked like a shake.",
        "<b>230.2 s, \"go\" missed, so no ring.</b> The model says <i>_unknown</i> with 0.91 to 1.00 for almost the whole word. No threshold fixes this. The word model has not learned this voice.",
        "<b>254.6 s, \"go\" missed, so no ring.</b> The outputs flip between <i>_unknown</i> and go, so the average never reaches 0.8. A lower threshold would catch it, but would also let in more chatter.")
P("\"Ring\" is our weakest action on days 13-32 (43 of 56), but usually for another reason than these two. In 12 of the 13 misses the model did favour \"go\": 8 times the average stayed under our 0.8 threshold, and 4 times the door was asleep because "
  "the wake-up gesture had been missed. So the high word threshold, part of our high-precision choice, costs rings. We found this after the final test and did not change the threshold, because that would need another set of new days.")

P("What broke on the real board", H2)
P("Our first runs on the board were all invalid, although the same sketch had worked against a simulated port. There were three causes, all in the connection and none in the detection.")
bullets("<b>Receive buffer.</b> The ESP32 core keeps 256 bytes of USB input and drops the rest without a warning, but one sound frame is 653 bytes. Sent in one burst, every sound frame failed its CRC. We added one line to <i>doorbell_system.ino</i>: "
        "<i>Serial.setRxBufferSize(4096)</i>. This is our only change to that file, and it is in both the baseline and the final version.",
        "<b>Port set up again while sending.</b> On macOS, each change of the read timeout makes pyserial reconfigure the port, and the kit's reader does this many times a second. That corrupted about 35 frames in 5 s. It also lost a command in the timing script. <i>board_link.py</i> now only stores the new timeout.",
        "<b>A reply of exactly 128 bytes.</b> That is two full USB packets, so the laptop waited for more and the kit's settings reply seemed to vanish. <i>play_scene.py</i> now sends a PING after it.")
P("<b>One fault we could only work around.</b> In our stress test about 1 start in 5 stayed stuck: the board received 0 bytes and gave up after 3 s. Pausing first, or a tiny first write, did not help, and we did not find the cause. "
  "Since nothing has been played at that point, <i>play_scene.py</i> now starts the day again and records how often. Of the last 60 short starts 59 ended valid, one of them after such a restart. The other stopped on a garbled settings reply.")
P("<b>Kit files we changed.</b> <i>board_link.py</i> (one line of code, although the brief says not to change it: without this, every full-stream test failed on our Mac), <i>doorbell_system.ino</i> (one line), <i>features.h</i> (ours from Assignment 2), "
  "<i>play_scene.py</i>, <i>door_logic.h</i>, <i>doorbell_twin.py</i> and <i>hub/reply.py</i>. The scene, the scorer, the export script and <i>features.py</i> are untouched. The lesson for us: a simulated port tests the logic, but not the link.")

# ---------------------------------------------------------------- 5 RAI
P("5. Responsible AI", H)
pu = TW["days13_32"]["v3"]["per_action"]["urgent"]
P(f"<b>1. A visitor ignored, or a false \"urgent\"?</b> Ignoring someone who needs help is worse, and the visitor pays for it. A false urgent costs the owner a walk to the door, even during do not disturb. If it happens often, the owner stops "
  f"reacting, and then real urgent visitors pay too. Our first logic had no false urgents but missed 31 of 79. We allowed shakes through the lock: now {pu['true'] - pu['correct']} of {pu['true']} are missed, with {pu['false']} false on those 20 days and one false on day 2. "
  "It still must not be used as an emergency alarm.")
P("<b>2. Sending decisions, not sound.</b> It protects what people say at the door, including passers-by who never agreed to be recorded. Times and actions still show when people come and go, so the hub's log needs care too. The cost is debugging: "
  "for the missed \"go\" we could only find the cause because the twin has the sound. On a real door we would see nothing at all, and could not collect the hard cases for training.")
P("<b>3. What the reply must not say.</b> It must not guess who is there, why they came, or that it is safe to open. The doorbell cannot know any of that. Our template can only say fixed sentences plus the battery estimate. An optional language model "
  "is off by default. If it is used, its sentence is rejected when it contains numbers or words such as friend, package or safe, and urgent and do not disturb messages never go through it. A word list cannot catch everything, which is why the template is our default.")
P("<b>4. Who might it fail for?</b> The voices are synthetic, with American, British, Scottish and Caribbean accents. Indian accents, children, other languages and speech impairments were never tested, and the misses on \"go\" show that even a new synthetic voice can fail. "
  "The gestures come from a model of a steady hand: someone with a strong tremor, limited movement or a slow knock may not wake it. A real product needs an ordinary button as well, and tests with the people who will use it.")

# ---------------------------------------------------------------- 6 LLM, who
P("6. LLM log", H)
P("We used Claude (Claude Code), and used it heavily.")
bullets("<b>What it did:</b> put our five functions from Assignments 3 and 4 into the notebook, trained and compared the models, traced the detection mistakes, wrote the new detector in <i>door_logic.h</i> and the twin, rewrote the reply, and drafted this report and the script that fills in its tables.",
        "<b>Where it was wrong:</b> its first detector scored 100 % on day 1 but stayed locked after a wave, so it missed 31 of 79 urgent shakes on days 13-32. We asked for a fix and for a test on new days.",
        "<b>How it was checked:</b> the sketch's C++ was compiled for the laptop and gave the same detections and actions as the twin on days 1, 2, 19 and 31 (kernel c). Afterwards the real board matched the twin on days 1 and 2. Claude also ran the board sessions with us and traced the connection faults; several of its first explanations for those were wrong.")
P("7. Who did what", H)
rows = list(csv.DictReader(open("report/who_did_what.csv")))
table([["Member", "Part"]] + [[r["member"], r["part"] or need("fill in report/who_did_what.csv")] for r in rows], [50, 124])
P("Software: Python 3.13 with the kit's pinned packages (the kit's export_model.py does not run on 3.11), esp32 Arduino core 3.3.3.", CAP)

draft = bool(MISSING)
out = "Team25_HotBox_Project_Report" + ("_DRAFT" if draft else "") + ".pdf"
def foot(c, d):
    c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#666666")); c.drawString(18 * mm, 10 * mm, "AI255TBD Edge AI, Course Project, Team 25 HotBox" + ("   DRAFT: board measurements missing" if draft else "")); c.drawRightString(192 * mm, 10 * mm, f"Page {d.page}")
SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=17 * mm, title="Team 25 HotBox: The Complete Smart Doorbell", author="Team 25 HotBox").build(story, onFirstPage=foot, onLaterPages=foot)
print("wrote", out, f"({len(MISSING)} gaps: {sorted(set(MISSING))})" if draft else "(complete)")
