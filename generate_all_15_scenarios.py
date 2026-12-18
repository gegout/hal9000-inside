import re

# Helper to ensure words < 10
def check_under_10(turn):
    words = len(turn.strip().split())
    assert words < 10, f"Turn has {words} words (expected < 10): '{turn}'"

# Helper to ensure words > 15
def check_over_15(turn):
    words = len(turn.strip().split())
    assert words > 15, f"Turn has {words} words (expected > 15): '{turn}'"

print("Scenario generator helper defined")
