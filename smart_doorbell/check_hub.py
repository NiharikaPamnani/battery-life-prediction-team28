"""Exercise DND in isolated hub state, without disturbing the live server."""
import json
from pathlib import Path

from hub.app import event, start


def main():
    truth = json.loads(Path("scene_28_truth.json").read_text())
    assert start(truth)["battery_ok"]
    for action, dnd, notify in [
        ("dnd", True, False),
        ("visitor", True, True),
        ("ring", True, False),
        ("visitor", True, True),
        ("message", True, False),
        ("visitor", True, True),
        ("urgent", True, True),
        ("dnd", False, False),
        ("visitor", False, True),
        ("ring", False, True),
    ]:
        result = event({"action": action})
        assert result["dnd"] == dnd and result["notified"] == notify
        assert result["battery_source"] == "A1 server http://127.0.0.1:8001"
        assert result["days_left"] is not None and result["reply_source"] == "template"
        print(action, "DND", dnd, "notify", notify, result["reply"])


if __name__ == "__main__":
    main()
