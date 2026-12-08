"""Passive and switched device models for pwlsim. Quantities use SI units.

The registered piecewise-linear devices (diodes, zener / TVS, bridges, MOSFET, IGBT, BJT, Darlington,
opto-coupler, op-amp, comparator, TL431, gyrator, ...) are in ``library``: ``add_device(circuit, kind, name, *pins,
**params)``, ``describe()`` lists them with their parameters."""

from .charge import ChargeCurve
from .commutation import (HardCycle, ResonantTransition, hard_edge_loss, hard_switching_cycle,
                          node_charge, resonant_transition, zvs_energy)
from .diodes import (DiodeEnergy, DiodeLaw, ForwardRecovery, StackDivision, StackSection, add_diode, add_stack,
                     capacitive_sharing, dc_sharing, diode_energy, reverse_charge_sharing)
from .esr import ESRFit, ESRLadder, FosterBranch, add_esr_ladder, fit_esr
from .fitting import FitErrors, cv_fit_errors, fit_cv, fit_qv, qv_fit_errors
from .hysteresis import (LoopFit, MajorLoopFit, StopCell, StopLoop, add_stop_loop, fit_loop_loss,
                         fit_major_loop)
from .magnetics import (CoerciveLoop, FluxCurve, add_hysteresis, add_saturating_inductor,
                        effective_permeability, fit_bh)
from .mosfet import Channel, MillerGate, add_mosfet
from .parameters import ParameterVector, Parameters, read_parameters
from .passives import (add_capacitor, add_inductor, add_pcb_loop, add_resistor_network,
                       add_winding_capacitances, ceramic_curve, loop_inductance)
from .recovery import RecoveryFit, SnapRecovery, fit_recovery, snap_recovery, step_recovery
from .records import capacitor_parameters, magnetic_curve, magnetic_loop, mosfet_parameters, rectifier_parameters
from .terminal_charge import MosfetCaps, TerminalChargeSurface, align_terminal_cv
from .windings import (WindingFit, add_cantilever, add_coupled, add_transformer, cantilever_parameters,
                       fit_winding_matrix, leakage_matrix)
from .library import (DEVICES, Device, Param, Prim, Stamp, add_device, describe, diode_count, subcircuit_text)
