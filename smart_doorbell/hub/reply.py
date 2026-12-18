"""Local, deterministic notifications. Never echo untrusted labels or infer intent."""
import time

MESSAGES = {
    "visitor": "Visitor signal detected.",
    "ring": "Someone may be asking you to come to the door.",
    "message": "A visitor signalled a message request.",
    "cancel": "The request was cancelled.",
    "urgent": "Urgent gesture detected. Please check the door.",
    "dnd_on": "Do not disturb is on. Urgent alerts still get through.",
    "dnd_off": "Do not disturb is off.",
}


def make_reply(action, cause, days_left, visitors, key=None):
    start = time.perf_counter()
    if key == "held":
        request = "Ring" if action == "ring" else "Message request"
        text = f"{request} held while do not disturb is on."
    else:
        text = MESSAGES.get(key or action, "Unrecognised door event.")
    battery = "estimate unavailable" if days_left is None else f"about {days_left:.0f} days left"
    text += f" Battery: {battery}."
    if days_left is not None and days_left < 14:
        text += " Charge soon."
    return text, "template", round((time.perf_counter() - start) * 1000, 5)
