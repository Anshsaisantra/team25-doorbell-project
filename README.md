# The Complete Smart Doorbell: Team 25 (HotBox)

AI255TBD Edge AI, Course Project. An ESP32-S3 doorbell that listens and senses motion, understands six word classes and six gestures with two
8-bit models, applies the rules of the door, and sends only its decisions to a hub on the laptop.

| What | Where |
|---|---|
| Notebook with outputs | `project_models.ipynb` |
| Models (QAT 8-bit) | `model_word.npz`, `model_gesture.npz` |
| Sketch as uploaded | `doorbell_system/` (our improvement: `door_logic.h`) |
| Hub and reply | `hub/` |
| Board runs | `run_25*_before*.json` (kit logic), `run_25*_final*.json` (ours), `board_check.json` |
| Laptop twin | `doorbell_twin.py`, `report/twin_results.json` |

**Our improvement.** Average the model outputs and decide once per movement; a shake may follow a wave or knock at once. On 20 simulated days used
for no decision (13 to 32, laptop twin), action F1 rose from 0.849 to 0.952 and false wake-ups fell from 50.4 to 4.8 per streamed hour.

**Built on our assignments**

| Assignment | Repository | How this project uses it |
|---|---|---|
| 1: battery model | [edge-ai-battery-api](https://github.com/Anshsaisantra/edge-ai-battery-api) | Runs as a separate server; the hub asks it for the days of battery left |
| 2: the doorbell's ears | [team25-doorbell-module2](https://github.com/Anshsaisantra/team25-doorbell-module2) | The MFCC code on the board is ours: `doorbell_system/features.h` (the laptop's `features.py` is the course kit's) |
| 3 and 4: quantisation and hardware | [team25-doorbell-gesture](https://github.com/Anshsaisantra/team25-doorbell-gesture) | Our five quantiser functions are in `project_models.ipynb`; its board results guided 8-bit, SRAM and SIMD |

The hub needs the Assignment 1 server running first:
```
git clone https://github.com/Anshsaisantra/edge-ai-battery-api
cd edge-ai-battery-api && uvicorn app.main:app --port 8001
A1_URL=http://127.0.0.1:8001 uvicorn hub.app:app --port 8000      # second terminal, in this folder
```

**Run it** (Python 3.12+, esp32 core 3.x; `speech_pool.npz` from the course kit is needed and is not included):
```
python door_scene.py --team 25
python doorbell_twin.py --team 25 --word model_word.npz --gesture model_gesture.npz          # add --logic kit for the original logic
python play_scene.py --team 25 --port <PORT> --hub http://localhost:8000                      # on the board
```
**Web pages for Assignments 2, 3 and 4** (no board needed: they show our recorded board runs; `speech_pool.npz` must be in this folder):
```
uvicorn frontend.app:app --port 8002      # then open http://localhost:8002
python -m frontend.test_app               # checks that the pages agree with the recorded board runs
```
Set-up of the board and the hub is in `KIT_README.md`. The kit files are the course's; see the report for what we changed.
