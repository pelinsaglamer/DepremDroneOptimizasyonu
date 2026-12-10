"""Single source of truth for every parameter used in the paper."""
from uavnet.channel import coverage_radius

ALTITUDE = 120.0          # m, close to the 120 m regulatory ceiling for small UAVs
PL_MAX = 105.0            # dB, maximum tolerable mean path loss (link budget)
FREQ = 2e9                # Hz
ENV = "urban"             # Al-Hourani urban parameters
R_C = coverage_radius(ALTITUDE, PL_MAX, FREQ, ENV)

DEFAULT = dict(
    spacing=300.0,          # m, candidate grid
    gateway_xy=(4300.0, 300.0),  # SE outskirts staging area
    r_c=R_C,
    R_b=800.0,              # m, UAV-UAV / UAV-gateway backhaul range
    K=10,
    C=20_000.0,             # residents per UAV (= 300 active users / 1.5 % activity)
)

TL_MAIN = 600.0           # s, time limit for headline runs
TL_SWEEP = 120.0          # s, time limit for parameter sweeps
TL_SCALE = 300.0          # s, time limit for scaling runs
SA_ITERS = 20_000
SA_SEEDS = [0, 1, 2, 3, 4]

K_SWEEP = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
SPACING_SWEEP = [500.0, 400.0, 300.0, 250.0, 200.0]
ABLATION_SPACINGS = [500.0, 400.0, 300.0]
RB_SWEEP = [500.0, 650.0, 800.0, 1000.0, 1300.0]
C_SWEEP = [10_000.0, 15_000.0, 20_000.0, 30_000.0, float("inf")]
H_SWEEP = [60.0, 90.0, 120.0, 150.0, 200.0]
GATEWAYS = {"SE outskirts": (4300.0, 300.0), "W edge": (100.0, 2200.0),
            "city centre": (2400.0, 2400.0)}
