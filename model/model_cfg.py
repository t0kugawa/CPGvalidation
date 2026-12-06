from model.params import PARAMS

OBJECT_MASS: float = PARAMS["object_mass_kg"]
SIM_MS: float = PARAMS["sim_ms"]

# Treadmill/ground seating. The belt plane is placed this far (m) ABOVE the
# lowest surface point of the limb's foot at the reset pose. A small positive
# value (a slight penetration) guarantees a resting contact is generated;
# a positive *gap* (plane below the foot) suppresses contact entirely, which
# leaves the limb in permanent "swing" (no CUT/stance signal).
TREADMILL_PENETRATION_M: float = PARAMS["treadmill_penetration_m"]

# A target-limb foot used to be considered in stance when its lowest surface
# was within this distance (m) of the belt. Retired: the target limb now
# collides with the belt and its phase comes from the actual contacts.
CONTACT_Z_EPS: float = PARAMS["contact_z_eps_m"]

# Physical ankle range in this model's hinge convention, widened to the rat
# marker-derived range: the tied-belt trials span -0.20..1.99 rad in this
# convention (thigh/shank rest directions of the rig), so the old stop
# [0.19, 1.10] clipped 53-79 % of the rat cycle.  The limits now cover both the
# model and any dataset-driven target limb; the gait was re-validated with them.
ANKLE_RANGE_RAD: tuple[float, float] = (
    PARAMS["ankle_range_lo_rad"],
    PARAMS["ankle_range_hi_rad"],
)
