from t2xcpg.params import PARAMS
from t2xcpg.utils import poisson_to_parrot


class BrainStem:
    def __init__(self):
        self.bs_drive, bs_pg = poisson_to_parrot(PARAMS["n_bs"], PARAMS["bs_drive"])
        self.cortex_drive, motor_pg = poisson_to_parrot(PARAMS["n_motor"], PARAMS["cortex_drive"])




