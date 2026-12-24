"""Shared experiment design, fixed before timing and also used to detect incomplete logs."""

# Decided before timing. Pick one policy on calibration only, then freeze it.
CAL = [(2048, 17), (512, 256), (32, 4096)]
HELD = [(3, 17), (1001, 19), (128, 1025), (2, 65537), (2048, 4096)]
WINDOWS = [(1, 0), (32, 0), (32, 100), (256, 0), (256, 100), (512, 50)]
SAMPLES = 13
SEED = 1701
