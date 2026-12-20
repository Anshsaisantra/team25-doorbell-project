"""
hub/reply.py -- the short reply for the owner. Team 25.

Default: a template. It is instant, works offline, and can only say what we wrote.
Optional: a small language model with Ollama (https://ollama.com):
    ollama pull qwen2.5:0.5b     then start the hub with  HUB_LM=qwen2.5:0.5b
The model may only phrase ordinary events. Its sentence is checked (see _safe) and the template answers
instead if it is slow, too long, or mentions anything the board did not report. URGENT, do not disturb and
held events always use the template, and the battery number is always added by us, never by the model.
"""
import os
import re
import time

import requests

LM = os.environ.get("HUB_LM", "none")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")

TIMEOUT_S = float(os.environ.get("HUB_LM_TIMEOUT", "5"))   # past this, the template answers instead
BACKOFF_S = 60          # after the language model fails or times out, use the template for this long,
_lm_down_until = 0.0    # so one slow model cannot make every later reply wait

TEMPLATES = {
    "visitor": "Someone is at the door (visitor {n} today).",
    "ring": "A visitor is asking you to come to the door.",
    "message": "A visitor wants to leave you a message.",
    "cancel": "The visitor cancelled; nothing to do.",
    "urgent": "URGENT: a visitor needs you at the door now.",
    "dnd_on": "Do not disturb is ON: rings and messages are held, urgent visitors still get through.",
    "dnd_off": "Do not disturb is OFF: you will be notified again.",
    "held_ring": "Held (do not disturb is on): a visitor rang.",
    "held_message": "Held (do not disturb is on): a visitor wants to leave a message.",
}
LM_MAY_PHRASE = ("visitor", "ring", "message", "cancel")

PROMPT = ("You are a smart doorbell talking to the owner of the house. Rewrite this as ONE short, friendly sentence "
          "(at most 20 words). Add no names, numbers, reasons or advice. Sentence: {fact}")
# things the doorbell cannot know, so a reply that mentions them is invented
_INVENTED = re.compile(r"\d|\b(he|she|his|her|man|woman|boy|girl|friend|neighbou?r|family|police|deliver\w*|courier|package|parcel|"
                       r"stranger|burglar|thief|danger\w*|safe|emergency|urgent\w*|unlock\w*|open(ed)? the door|battery)\b", re.I)


def _safe(text):
    return 0 < len(text.split()) <= 25 and not _INVENTED.search(text)


def _battery(days):
    if days is None: return "Battery: estimate not available."
    d = round(days)
    note = " Please charge it now." if d <= 3 else " Please charge it soon." if d < 14 else ""
    return f"Battery: about {d} day{'' if d == 1 else 's'} left.{note}"


def make_reply(action, cause, days_left, visitors, key=None):
    """Returns (reply, source, milliseconds). `key` is set by the hub for do not disturb: dnd_on, dnd_off, held."""
    global _lm_down_until
    t0 = time.perf_counter()
    name = f"held_{action}" if key == "held" else key or action
    text, source = TEMPLATES.get(name, f"Event: {action}.").format(n=visitors), "template"
    if LM.lower() != "none" and key is None and action in LM_MAY_PHRASE and time.monotonic() >= _lm_down_until:
        try:
            r = requests.post(f"{OLLAMA}/api/generate", timeout=TIMEOUT_S, json=dict(
                model=LM, prompt=PROMPT.format(fact=re.sub(r" \(.*\)", "", text)),
                stream=False, options=dict(num_predict=40, temperature=0.3)))
            r.raise_for_status()
            said = r.json().get("response", "").strip().split("\n")[0].strip('" ')
            if _safe(said): text, source = said, f"language model {LM}"
            else: source = "template (language model reply rejected)"
        except Exception:
            _lm_down_until = time.monotonic() + BACKOFF_S
    return f"{text} {_battery(days_left)}", source, round((time.perf_counter() - t0) * 1000, 1)
