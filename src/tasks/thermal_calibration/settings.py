"""AM-Bench IN718 thermal calibration and the four held-out cases."""
DOMAIN_MM = 0.2
SHAPE_ZYX = (100, 100, 100)
DT = 2e-7
TOTAL_TIME = 1.5e-3
T_OFF = 1.5e-3
T_EVAL = 3e-4
INTEGRAL_STEPS = 100
TEMPERATURE_CAP = 2000.0
INITIAL_PARAMETERS = (0.5, 0.5, 0.5)
LEARNING_RATE = 0.005
MAX_UPDATES = 100
CASES = {0: (285., 960.), 1: (285., 1200.), 2: (285., 800.),
         3: (325., 960.), 4: (245., 960.)}
PREDICTION_TIMES = (1e-6, 1e-3, 120)
