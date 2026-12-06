from t2xcpg.params import PARAMS
from t2xcpg.utils import create_izhi_population


class Leg:
    def __init__(self, side: str):
        self.side = side,
        self.rg_e = create_izhi_population(PARAMS["n_rg_e"])
        self.rg_f = create_izhi_population(PARAMS["n_rg_f"])
