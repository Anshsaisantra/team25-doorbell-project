"""python -m frontend.test_app -- what the pages compute must agree with what our board recorded."""
import numpy as np
from fastapi import HTTPException

from frontend.app import BOARD, GESTURES, MODELS, SETTINGS, TESTS, a2_audio, a2_clip, a2_results, a34_results, a34_window, gesture_runs
from frontend.dsp import features
from frontend.app import received

# Assignments 3 and 4: same 120 answers as the board's plain C kernel, for all four models
_, scores, board = gesture_runs()
for n in MODELS:
    assert scores[n].argmax(1).tolist() == board[n]["answers"]["c"], n
    assert np.abs(scores[n] - np.array(board[n]["scores"])).max() < 1e-3, n
assert len(a34_results()["labels"]) == 120 and a34_window(i=0)["label"] in GESTURES

# Assignment 2: NumPy on the quantised clip is the board's log-mel to within the brief's 0.05 dB, on all 144 clips
try:
    worst = 0
    for c in range(144):
        b = BOARD["features"][(BOARD["clip_id"] == c) & ~BOARD["straddle"]]
        assert b.shape == (49, 40), b.shape
        worst = max(worst, np.abs(features(received(c, "i16_S1")[1], **SETTINGS["i16_S1"]["cfg"]) - b).max())
    assert worst < 0.05, worst
    # averaging the page's per-clip difference over all clips gives the board's own Mission 5 numbers
    for r in a2_results()["shift"]:
        mean = np.mean([a2_clip(setting=r["setting"], clip_id=c)["mean_db"] for c in range(144)])
        assert abs(mean - r["mean_db"]) < 0.01, (r["setting"], mean, r["mean_db"])
    assert a2_audio(setting="i8_S1", clip_id=0).body[:4] == b"RIFF"
    print(f"ok: 4 models x 120 windows match the board; 144 clips match to {worst:.5f} dB")
except HTTPException as e:
    print(f"Assignments 3 and 4 ok; Assignment 2 NOT checked: {e.detail}")
