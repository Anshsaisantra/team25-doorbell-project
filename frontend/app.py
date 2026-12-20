"""
frontend/app.py -- web pages for Assignment 2 (the ears) and Assignments 3 and 4 (gestures, quantisation, hardware).

    uvicorn frontend.app:app --port 8002        (in the project folder; then open http://localhost:8002)

Board numbers are the recorded runs in frontend/data (copied from our two assignment repositories).
Laptop numbers are computed here, by our own dsp.py and the integer forward pass of doorbell_gesture.ipynb.
Assignment 2 also needs speech_pool.npz next to team_audio.py.
"""
import io
import json
import wave
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Path as PathParam, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from frontend.dsp import TEAM, dequantise, features, quantise, sqnr_db
from team_audio import CLASSES, CLIPS_PER_CLASS, get_clip
from team_motion import ACC_LSB, GESTURES, GYRO_LSB, get_window, test_list

HERE = Path(__file__).parent
A2, A34 = HERE / "data" / "a2", HERE / "data" / "a34"
load = lambda p: json.loads(p.read_text())
app = FastAPI(title="Team 25: Assignments 2, 3 and 4")

# ---------------------------------------------------------------- Assignment 2
CFG16 = dict(fs=16000, win=480, hop=320, nfft=512)
CFG8 = dict(fs=8000, win=240, hop=160, nfft=256)
# The four settings of Mission 5, under the names used in m5_board.json
SETTINGS = {"i16_S1": dict(bits=16, S=1.0, antialias=True, cfg=CFG16),
            "i8_S1": dict(bits=8, S=1.0, antialias=True, cfg=CFG16),
            "i8_S0.75": dict(bits=8, S=0.75, antialias=True, cfg=CFG16),
            "8k_i16_nofilter": dict(bits=16, S=1.0, antialias=False, cfg=CFG8)}
Setting = Literal["i16_S1", "i8_S1", "i8_S0.75", "8k_i16_nofilter"]
ClipId = PathParam(ge=0, lt=len(CLASSES) * CLIPS_PER_CLASS)
BOARD = dict(np.load(A2 / "dataset_team25.npz"))


def received(clip_id, setting):
    """The clip as sampled, and as the board decodes it after quantisation."""
    s = SETTINGS[setting]
    try:
        x = get_clip(TEAM, clip_id, s["cfg"]["fs"], s["antialias"])
    except FileNotFoundError as e:
        raise HTTPException(503, f"{e}. Copy it from the course kit.")
    return x, dequantise(quantise(x, s["bits"], s["S"]), s["bits"], s["S"])


@app.get("/api/a2/clip/{clip_id}")
def a2_clip(setting: Setting, clip_id: int = ClipId):
    s = SETTINGS[setting]
    x, heard = received(clip_id, setting)
    laptop = features(get_clip(TEAM, clip_id, s["cfg"]["fs"], True), **s["cfg"])      # original floats, filter on
    recorded = setting == "i16_S1"          # the only setting whose per-frame board features are in the repository
    if recorded:
        device = BOARD["features"][(BOARD["clip_id"] == clip_id) & ~BOARD["straddle"]]
    else:
        device = features(heard, **s["cfg"])
    diff = np.abs(device - laptop)
    return dict(label=CLASSES[clip_id // CLIPS_PER_CLASS], recorded=recorded, fs=s["cfg"]["fs"],
                laptop=laptop.round(2).tolist(), device=np.round(device.astype(float), 2).tolist(),
                mean_db=float(diff.mean()), worst_db=float(diff.max()), sqnr_db=float(sqnr_db(x, heard)))


@app.get("/api/a2/clip/{clip_id}/audio.wav")
def a2_audio(setting: Setting, clip_id: int = ClipId):
    """What the board received, as a 16-bit WAV."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SETTINGS[setting]["cfg"]["fs"])
        w.writeframes(quantise(received(clip_id, setting)[1], 16).astype("<i2").tobytes())
    return Response(buf.getvalue(), media_type="audio/wav")


@app.get("/api/a2/results")
@lru_cache
def a2_results():
    m1, m3, m4 = load(A2 / "m1_board.json"), load(A2 / "m3_board.json"), load(A2 / "m4_board.json")
    fastest = {}
    for r in load(A2 / "m4_speed_limits.json"):
        if r["zero_loss"]:
            k = f"{r['port']} {r['baud']}"
            fastest[k] = max(fastest.get(k, 0), r["audio_seconds"] / r["send_seconds"])
    return dict(
        classes=CLASSES, clips_per_class=CLIPS_PER_CLASS,
        # a baud rate means nothing to the native USB port, so one USB row is enough
        throughput=[dict(port=r["port"], baud=r["baud"], Bps=r["rate_Bps"]) for r in m1["speed0"]
                    if r["port"] == "COM" or r["baud"] == 921600],
        fastest=fastest,
        compute=[dict(port=r["port"], slow=r["slow"], us=r["compute_us_mean"], frames=r["n_features"],
                      expected=r["expected_features"]) for r in m3["timing"]],
        counts=m4["full_counts"], frames_per_class=m4["frames_per_class"], straddling=m4["straddling_dropped"],
        skip=dict(missing=m4["skip"]["missing_frames"], predicted=m4["skip"]["missing_pred"]),
        replug=load(A2 / "m2_replug.json"),
        shift=[{k: r[k] for k in ("setting", "mean_db", "worst_db", "acc_laptop_test", "acc_device_test")}
               for r in load(A2 / "m5_board.json")])


# ---------------------------------------------------------------- Assignments 3 and 4
MODELS = ["float", "ptq8", "ptq2", "qat2"]
TESTS = test_list(TEAM)
# Printed by doorbell_gesture.ipynb (tasks 4 and 5); only the 8- and 2-bit models were saved to files.
BIT_SWEEP = dict(bits=[8, 6, 4, 3, 2], ptq=[0.917, 0.925, 0.917, 0.917, 0.458], qat=[0.942, 0.942, 0.933, 0.950, 0.917])


def forward(m, raw):
    """float_forward / quantise_input / int_forward from our notebook: raw int16 windows -> scores."""
    a = ((raw - m["mu"]) / m["sd"]).reshape(len(raw), -1).astype(np.float32)
    if str(m["kind"]) == "float":
        for i in range(3):
            a = a @ m[f"W{i}"].T + m[f"b{i}"]
            if i < 2: a = np.maximum(a, 0)
        return a
    a = np.clip(np.floor(a / m["in_scale0"] + 0.5), -127, 127).astype(np.int8)
    for i in range(3):
        acc = a.astype(np.int32) @ m[f"Wq{i}"].astype(np.int32).T + m[f"bq{i}"]
        scale = m[f"in_scale{i}"] * m[f"w_scale{i}"]
        if i == 2:
            return acc.astype(np.float32) * np.float32(scale)
        M = np.float32(scale / m[f"in_scale{i + 1}"])
        a = np.clip(np.floor(acc.astype(np.float32) * M + np.float32(0.5)), 0, 127).astype(np.int8)


@lru_cache
def gesture_runs():
    """(raw test windows, {model: laptop scores}, {model: recorded board results})"""
    raw = np.array([get_window(TEAM, w, test=True) for w, _ in TESTS])
    return (raw, {n: forward(dict(np.load(A34 / f"model_{n}.npz")), raw) for n in MODELS},
            {n: load(A34 / f"results_{n}.json") for n in MODELS})


@app.get("/api/a34/window/{i}")
def a34_window(i: int = PathParam(ge=0, lt=len(TESTS))):
    raw, scores, board = gesture_runs()
    models = {}
    for n in MODELS:
        s = scores[n][i].astype(float)
        p = np.exp(s - s.max()); p /= p.sum()
        models[n] = dict(answer=GESTURES[int(s.argmax())], share=p.round(4).tolist(),
                         board={k: GESTURES[a[i]] for k, a in board[n]["answers"].items()})
    return dict(label=TESTS[i][1], accel=(raw[i, :, :3] / ACC_LSB).round(3).tolist(),
                gyro=(raw[i, :, 3:] / GYRO_LSB).round(1).tolist(), models=models)


@app.get("/api/a34/results")
def a34_results():
    _, scores, board = gesture_runs()
    answers = np.array([scores[n].argmax(1) for n in MODELS])
    params = sum(v.size for k, v in np.load(A34 / "model_float.npz").items() if k[0] in "Wb")
    return dict(gestures=GESTURES, labels=[g for _, g in TESTS], bit_sweep=BIT_SWEEP,
                disagree=np.flatnonzero((answers != answers[0]).any(0)).tolist(),
                models={n: dict(bits=r["info"]["weight_bits"], bytes=r["info"]["model_bytes"],
                                packed=params * r["info"]["weight_bits"] // 8,
                                accuracy=r["accuracy"], bench=r["bench"]) for n, r in board.items()})


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("assignment2.html")


app.mount("/", StaticFiles(directory=HERE / "static"))
