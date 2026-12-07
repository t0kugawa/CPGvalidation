from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class CPGInput:
    cut_L: float = 0.0
    cut_R: float = 0.0
    cut_sites_L: tuple[float, ...] = ()
    cut_sites_R: tuple[float, ...] = ()
    cut_active_L: tuple[bool, ...] = ()
    cut_active_R: tuple[bool, ...] = ()
    cut_site_names_L: tuple[str, ...] = ()
    cut_site_names_R: tuple[str, ...] = ()
    ia_len_E_L: float = 0.0
    ia_vel_E_L: float = 0.0
    ia_rate_E_L: float = 0.0
    ia_len_F_L: float = 0.0
    ia_vel_F_L: float = 0.0
    ia_rate_F_L: float = 0.0
    ia_len_E_R: float = 0.0
    ia_vel_E_R: float = 0.0
    ia_rate_E_R: float = 0.0
    ia_len_F_R: float = 0.0
    ia_vel_F_R: float = 0.0
    ia_rate_F_R: float = 0.0
    ib_act_E_L: float = 0.0
    ib_force_E_L: float = 0.0
    ib_rate_E_L: float = 0.0
    ib_act_F_L: float = 0.0
    ib_force_F_L: float = 0.0
    ib_rate_F_L: float = 0.0
    ib_act_E_R: float = 0.0
    ib_force_E_R: float = 0.0
    ib_rate_E_R: float = 0.0
    ib_act_F_R: float = 0.0
    ib_force_F_R: float = 0.0
    ib_rate_F_R: float = 0.0
    emg_E_L: float = 0.0
    emg_F_L: float = 0.0
    emg_E_R: float = 0.0
    emg_F_R: float = 0.0
    phase_L: str = "stance"
    phase_R: str = "swing"
    applied_mus_E_L: float = 0.0
    applied_mus_F_L: float = 0.0
    applied_mus_E_R: float = 0.0
    applied_mus_F_R: float = 0.0
    phase_period_L: float = 0.0
    phase_period_R: float = 0.0
    phase_confidence_L: float = 0.0
    phase_confidence_R: float = 0.0
    phase_error_L: float = 0.0
    phase_error_R: float = 0.0
    phase_clock_L: float = 0.0
    phase_clock_R: float = 0.0
    contact_m_L: float = 0.0
    contact_m_R: float = 0.0
    foot_x_m_L: float = 0.0
    foot_x_m_R: float = 0.0
    foot_z_m_L: float = 0.0
    foot_z_m_R: float = 0.0
    ankle_angle_m_L: float = 0.0
    knee_angle_m_L: float = 0.0
    hip_angle_m_L: float = 0.0
    ankle_angle_m_R: float = 0.0
    knee_angle_m_R: float = 0.0
    hip_angle_m_R: float = 0.0
    ankle_vel_m_L: float = 0.0
    knee_vel_m_L: float = 0.0
    hip_vel_m_L: float = 0.0
    ankle_vel_m_R: float = 0.0
    knee_vel_m_R: float = 0.0
    hip_vel_m_R: float = 0.0


@dataclass
class CPGOutput:
    mus_E_L: float = 0.0
    mus_F_L: float = 0.0
    mus_E_R: float = 0.0
    mus_F_R: float = 0.0
    t_ms: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


class CPGAdapter(ABC):

    @abstractmethod
    def update(self, cpg_in: CPGInput):
        pass

    @abstractmethod
    def step(self) -> CPGOutput:
        pass

    @abstractmethod
    def build_cpg(self):
        pass

    @abstractmethod
    def get_logs(self) -> Dict[str, Any]:
        pass
