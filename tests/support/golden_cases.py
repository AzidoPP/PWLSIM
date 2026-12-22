"""The cases of tools/golden.py: functions that run the engine through its public calls.

A case takes the package P and runs on the backend set with P.set_backend; whatever its outermost calls (transient,
steady_state, steady_state_autonomous, continuation, period_map, replay, the constructor when it refuses) return or
raise is recorded by the caller, so a case returns nothing and checks nothing.  Four sources:

  frozen/   the converters of tests/regression/frozen from their stored starts
  bench/    the steady states and transients of tools/bench.py
  random/   the generator of tests/adversarial/randckt.py with fixed seeds: finite and ideal transients, steady states
  others    named circuits, one engine path each; many are the builders and closed-form cases of the test suites

A case whose discrete outcome is decided by rounding does not belong here."""
from __future__ import annotations

from functools import partial
import math

import numpy as np

INF = math.inf
CASES = {}          # name -> (function(P), backends)
BOTH = ('cpp', 'python')
CPP = ('cpp',)      # minutes on the Python backend, whose paths other cases reach


def add(name, fn, backends=BOTH):
    assert name not in CASES, name
    CASES[name] = (fn, backends)


def case(name, backends=BOTH):
    def register(fn):
        add(name, fn, backends)
        return fn
    return register


def refused(P, call, *args, **kw):
    """call a function the engine refuses; the refusal is recorded, the case goes on"""
    try:
        call(*args, **kw)
    except P.PWLError:
        pass


def chained(sim, cuts, t_end, nsamp=4, **start):
    """the run 0 -> t_end split at the cuts, each part continued from the full end data of the part before"""
    t0, kw = 0.0, start
    for t1 in [*cuts, t_end]:
        r = sim.transient(t1, t0=t0, nsamp=nsamp, **kw)
        t0 = t1
        kw = dict(x0=r.x1, key0=r.final_key, gv0=r.final_gv, pending0=r.final_pending, suppress0=r.final_suppress)
    return r


# ------------------------------------------------------------------------------------------------ stored converters
FROZEN = ('bridge_rectifier_fourier', 'cw3_ron0.001', 'cw3_ron10', 'dcx_warm', 'doubler_fourier',
          'doubler_jump_0p4171', 'doubler_jump_0p4213', 'fb_doubler_fourier', 'fb_tank_fourier', 'fb_tank_jump',
          'idle_winding_roff1e+06', 'idle_winding_roff1e+09', 'lcc_gate_start', 'lcc_tau_f185k', 'lcc_tau_f188k',
          'lcc_tau_f195k', 'lcc_tau_f210k', 'lcc_warm', 'prc_vin_warm', 'src_fixed', 'src_triggered',
          'src_xf_vf1e-03', 'src_xf_vf1e-04')


def frozen(name, P):
    """the steady state from the stored start (the circuit's own start where none is stored)"""
    from tests.support import frozen as FX
    d = FX.load(name)
    st = d['states']
    x0, key0 = (st.get('x0', st.get('x0_warm', st.get('pre'))), st.get('key0', st.get('key0_warm')))
    kw = {} if x0 is None else dict(x0=x0 if isinstance(x0, dict) else np.array(x0, float))
    if key0 is not None:
        kw['key0'] = tuple(key0)
    FX.load_sim(d, P).steady_state(nsamp=64, **kw)


MINUTES_ON_PYTHON = ('src_triggered', 'src_xf_vf1e-03', 'src_xf_vf1e-04')
for _name in FROZEN:
    add('frozen/' + _name, partial(frozen, _name), CPP if _name in MINUTES_ON_PYTHON else BOTH)


@case('frozen/current_fed_ninit')
def current_fed(P):
    """an unstable autonomous orbit with two delayed actions pending at the section, after a step of the sink: the
    retry without initial periods, one period and two periods per map"""
    from tests.support import frozen as FX
    d = FX.load('current_fed_ninit')
    o = d['states']['orbit4']
    sim = FX.load_sim(d, P)
    sim.ckt.set('Vo', 4750.0)
    kw = dict(gv0=o['gv0'], pending0=o['pending'], key0=tuple(o['key']), t_max=d['states']['t_max'], orbit='any',
              nsamp=64)
    r = sim.steady_state_autonomous('on1', x0=np.array(o['x0']), **kw)
    sim.steady_state_autonomous('on1', x0=r.x0, n_init=0, nper=2, **dict(
        kw, key0=r.info['key'], gv0=r.info['gv0'], pending0=r.info['pending'], t_max=6 * r.info['period']))
    sim.ckt.set('Vo', 5000.0)
    refused(P, sim.steady_state_autonomous, 'on1', x0=np.array(o['x0']), n_init=0, **kw)


# --------------------------------------------------------------------------------------------------------- benchmark
BENCH = ('buck_ccm_transient', 'buck_ccm_steady', 'buck_dcm_steady', 'boost_ccm_steady', 'boost_dcm_steady',
         'pcm_trigger_steady', 'buck_boundary_ladder', 'pcm_newton_unstable', 'pcm_sliding_transient',
         'pcm_sliding_steady', 'pcm_slope_steady', 'lcc_steady', 'llc_steady', 'resonant_hv_peaks',
         'stiff_doubler_steady', 'stiff_doubler_steady_fast', 'stiff_doubler_esr',
         'multiplier_steady', 'sampled_pi_steady', 'sampled_pi_transient', 'limiter_steady',
         'limiter_sine_transient', 'pwlmap_breakpoints', 'rc_ladder', 'hysteretic_autonomous',
         'lcc_frequency_ladder', 'llc_load_ladder', 'multiplier_continuation')


def bench(name, P):
    from tools import bench as B
    B.CASES[name]['fn'](P, P.get_backend())


for _name in BENCH:
    add('bench/' + _name, partial(bench, _name), CPP if _name in (
        'pcm_newton_unstable', 'lcc_frequency_ladder', 'llc_load_ladder') else BOTH)


# ---------------------------------------------------------------------------------------------------- random circuits
def random_transient(seeds, ideal, P):
    from tests.adversarial import randckt as RC
    for seed in seeds:
        spec = RC.generate(seed, ideal=ideal)
        sim = RC.simulator(spec, None)
        refused(P, sim.transient, 3 * spec['T'], nsamp=8)


def random_steady(seeds, P):
    from tests.adversarial import randckt as RC
    for seed in seeds:
        spec = RC.generate(seed, sine=False)
        refused(P, RC.simulator(spec, None).steady_state, tol=1e-10, nsamp=8)


for _k in range(4):
    add('random/transient_%d' % _k, partial(random_transient, range(1000 + 6 * _k, 1006 + 6 * _k), False))
    add('random/ideal_%d' % _k, partial(random_transient, range(3000 + 6 * _k, 3006 + 6 * _k), True))
    add('random/steady_%d' % _k, partial(random_steady, range(5000 + 4 * _k, 5004 + 4 * _k)))


# ------------------------------------------------------------------------------------- closed-form cases of the suites
def suite(module, function, P):
    """a closed-form case function(backend) of a test module"""
    import importlib
    getattr(importlib.import_module(module), function)(P.get_backend())


for _module, _group, _functions in (
        ('tests.core.test_discrete', 'discrete',
         ('lowpass_step', 'zoh_delay_quantizer', 'pid_antiwindup', 'delay_and_rates', 'event_driven_sampling',
          'clock_orbit', 'sampled_pi_buck', 'pwm_sampling', 'logic_gates', 'sequential', 'timing_nodes', 'logic_loop',
          'comparator_hysteresis', 'logic_source_rc', 'pcm_latch', 'refusals', 'integrator_reset',
          'fresh_start_levels', 'instant_rules', 'logic_only')),
        ('tests.core.test_segment_blocks', 'modes',
         ('integrator_limits', 'rate_limiter_ramp', 'rate_limiter_sine', 'reset_coincident', 'periodic_chains',
          'adversarial')),
        ('tests.core.test_source_boundaries', 'source',
         ('test_delayed_pulse', 'test_terminal_knot', 'test_terminal_trigger', 'test_comparator_at_knot',
          'test_comparator_cycle')),
        ('tests.core.test_time_sources', 'source',
         ('sine_rc_steady', 'square_rc_steady', 'pwl_rc', 'cap_across_sine', 'cap_step', 'comparator_triangle',
          'sawtooth_pwm', 'step_sensed', 'rl_pwl_switch', 'rl_sine_commensurate')),
        ('tests.core.test_instant_lcp', 'instant',
         ('single_turn_on', 'single_turn_off', 'bridge', 'switch_and_diode', 'six_phase_bridge', 'capacitive_jump',
          'derivative_ties', 'source_corner', 'nonunique'))):
    for _f in _functions:
        add('%s/%s' % (_group, _f.removeprefix('test_')), partial(suite, _module, _f))


# --------------------------------------------------------------------------------------------------- start of a run
@case('start/cut_runs')
def cut_runs(P):
    """a slope-compensated peak-current buck from its latch: one run, and the run cut at a comparator event, at a clock
    edge that coincides with the ramp's reset, at the falling clock edge and between events"""
    from tests.core import test_sliding as SL
    T, t_end = SL.T, 6.3 * SL.T
    sim = SL.buck_comp(None, 0.6, 0.02)
    r = sim.transient(t_end, nsamp=4)
    event = [e['t'] for e in r.events if e['kind'] == 'state' and e['t'] > 2 * T][0]
    for cuts in ([event], [3 * T], [3.5 * T], [2.25 * T], [event, 3 * T, 3.5 * T, 4.25 * T, 5 * T]):
        chained(sim, cuts, t_end)


@case('start/carrier_reset')
def carrier_reset(P):
    """the sampled PI loop continued at the instant where its clock ticks and its carrier resets, and inside a period"""
    from tests.support.circuits import pi_buck
    T = 0.1
    sim = P.Simulator(pi_buck(T), T, {})
    chained(sim, [T, 2 * T, 2.4 * T, 3 * T], 5 * T)


@case('start/source_knot')
def source_knot(P):
    """a switched RC under a PWL source with a corner and a step: runs continued at each knot, next to it and inside"""
    T = 1e-3
    c = P.Circuit()
    c.V('V', 'a', '0', P.PWL([0, 0.3e-3, 0.7e-3, 0.7e-3, 2e-3], [0.0, 3.0, 2.0, 5.0, 1.0]))
    c.SW('S', 'a', 'b', 1.0, 1e6, 'g')
    c.D('D', 'b', 'o', 0.5, 0.1, 1e6)
    c.R('R', 'o', '0', 1e3)
    c.C('C', 'o', '0', 1e-6)
    sim = P.Simulator(c, T, {'g': [(0.2 * T, 0.7 * T)]})
    chained(sim, [0.3e-3, 0.7e-3, 0.7e-3 + 1e-15, 1e-3, 1.3e-3], 2e-3)


@case('start/pending_actions')
def pending_actions(P):
    """a comparator delay of 0.6 T: runs of T and of 1.7 T continued with the turn-off pending and its trigger
    suppressed"""
    from tests.regression import test_continuation_triggers as CT
    CT.chained(CT.pcm(0.05 * CT.T, 0.0, 45.0, comp=True), [CT.T] * 5)
    CT.chained(CT.pcm(0.6 * CT.T, 0.5 * CT.T, 45.0, comp=True), [1.7 * CT.T] * 4)


@case('start/given_bits')
def given_bits(P):
    """a run started with a comparator bit its input contradicts, and one with bits whose inputs rest on their thresholds or
    lie within the tolerance of them"""
    from tests.core import test_sliding as SL
    sim = SL.buck_comp(None, 0.75, 0.02)
    sim.transient(SL.T, x0=np.zeros(len(sim.state_names)), gv0={'ck': 1, 'pk': 1, 'q': 0}, nsamp=4)
    c = P.Circuit()
    c.V('Ve', 'e', '0', 2.5)
    c.Comparator('eq', 'v(e)', 2.5)
    c.V('Vd', 'd', '0', 5.0)
    c.R('R1', 'd', 'z', 1e3)
    c.C('C1', 'z', '0', 1e-6)
    c.SW('S3', 'z', 'w', 0.0, INF, 'eq')
    c.R('R5', 'w', '0', 1e3)
    c.V('Vp', 'p', '0', P.Pulse(0.0, 1.0, delay=0.25e-3, width=0.25e-3, period=1e-3))
    c.R('Rp', 'p', '0', 1e3)
    c.Comparator('below', 'v(e)', 2.5 + 2e-10)
    c.Comparator('above', 'v(e)', 2.5 - 2e-10)
    sim = P.Simulator(c, 1e-3, {})
    for bit in (0, 1):
        sim.transient(2e-3, gv0={'eq': bit, 'below': bit, 'above': bit}, nsamp=4)


@case('start/register_at_knot')
def register_at_knot(P):
    """a source step on a clock edge: a held sample of the source moves a comparator without and one with delay, the
    first clocks a second hold, a comparator on the source itself a third; runs continued at that instant, a run that
    starts there without history, and the bits of a fresh start"""
    T = 1e-3
    c = P.Circuit()
    c.V('V', 's', '0', P.Steps([T, 2 * T, 3 * T], [0.2, 1.0, -0.5], initial=0.9))
    c.R('Rs', 's', '0', 1.0)
    c.Clock('ck', T, duty=0.5)
    c.ZOH('h', 'v(s)', 'ck')
    c.Comparator('up', 'h.y0', 0.5)
    c.Comparator('late', 'h.y0', 0.5, delay=0.1 * T)
    c.ZOH('h2', 'h.y0 + C.v', 'up')
    c.Comparator('direct', 'v(s)', 0.5)
    c.ZOH('h3', 'C.v', 'direct', edge='fall')
    c.SW('S', 's', 'a', 1.0, 1e6, 'late')
    c.R('R', 'a', 'b', 1e3)
    c.C('C', 'b', '0', 1e-7)
    sim = P.Simulator(c, T, {})
    chained(sim, [T, 2 * T, 2.1 * T, 3 * T], 4 * T)
    for t0 in (T, 2 * T):
        sim.transient(4 * T, t0=t0, nsamp=4)
    sim.period_map(np.zeros(len(sim.state_names)))


@case('start/clock_without_comparator')
def clock_without_comparator(P):
    """a clock that at one instant samples a hold and, through a logic gate, opens a switch, no comparator bit used"""
    T = 1e-3
    c = P.Circuit()
    c.V('V', 'a', '0', 5.0)
    c.Clock('ck', T, duty=0.4)
    c.Logic('inv', 'not', ['ck'])
    c.SW('S', 'a', 'b', 1.0, 1e6, 'inv')
    c.R('R', 'b', 'o', 1e3)
    c.C('C', 'o', '0', 1e-6)
    c.R('Rl', 'o', '0', 2e3)
    c.ZOH('h', 'v(o)', 'ck')
    c.Comparator('slow', 'v(o)', 1.0, delay=0.7 * T)
    sim = P.Simulator(c, T, {})
    chained(sim, [T, 1.4 * T], 3 * T)
    sim.steady_state(nsamp=8)


@case('start/near_threshold')
def near_threshold(P):
    """a clamp whose voltage starts a fraction of the event-time tolerance before and behind its threshold: the start is
    decided on the exact state, a crossing ahead of it is an event"""
    sim = ramp_clamp(P, 0)
    for ahead in (0.3, -0.3):
        sim.transient(1e-4, x0={'C.v': 0.7 - ahead * 1e3 * sim.timing.tolerance}, nsamp=4)


@case('start/replay')
def replay_starts(P):
    """raw runs: pending actions given out of order; a section whose trigger's function lies within rounding below its
    threshold at the start (at a late start its crossing has the start's own time)"""
    sim = switched_pair(P, {'g0': 0, 'g1': 0})
    for t_end in (8e-4, 3e-4):
        sim.replay(np.zeros(1), 0.0, t_end, pending0=[(4e-4, 0, 1), (2e-4, 1, 1)], jac=True)
    c = P.Circuit()
    c.I('I', '0', 'a', 1.0)
    c.C('C', 'a', '0', 1e-6)
    c.R('R', 'a', '0', 1e3)
    c.SW('S', 'a', 'b', 1.0, 1e9, 'g')
    c.R('Rb', 'b', '0', 0.1)
    sim = P.Simulator(c, 1e-6, {})
    sim.add_trigger('up', 'v(a)', 'g', 1, direction=1, const=-1.0)
    sim.add_trigger('dn', 'v(a)', 'g', 0, direction=-1, const=-0.5)
    for t0 in (0.0, 1.0):
        sim.replay([1.0 - 60 * 2.0 ** -53], t0, t0 + 1e-4, gv0=np.array([0], np.int8), section=0, jac=True)


@case('start/cut_in_delay')
def cut_in_delay(P):
    """a run cut between the crossing of a delayed comparator and its action"""
    sim = delayed_relay(P)
    r = sim.transient(6e-5, nsamp=4)
    t = next(e['t'] for e in r.events if ('trigger', 'hi.on') in [tuple(x) for x in e['triggered']])
    chained(sim, [t + 0.5e-6], 6e-5)


@case('start/impulsive')
def impulsive(P):
    """starts moved onto a capacitor loop and an inductor cut-set; a run that needs such a jump later is refused"""
    c = P.Circuit()
    c.C('C1', 'a', '0', 2e-6, v0=10.0)
    c.SW('S', 'a', 'b', 0.0, INF, 'g')
    c.C('C2', 'b', '0', 1e-6)
    c.R('R', 'b', '0', 1e3)
    P.Simulator(c, 1e-3, {'g': 1}).transient(1e-3, nsamp=4)
    refused(P, P.Simulator(c, 1e-3, {'g': [(0.5e-3, 1e-3)]}).transient, 1e-3, nsamp=4)
    c = P.Circuit()
    c.L('L1', 'a', '0', 1e-3, i0=2.0)
    c.L('L2', '0', 'a', 3e-3, i0=0.5)
    c.SW('S', 'a', '0', 0.0, INF, 'g')
    c.D('D', 'a', '0', 0.5, 0.0, INF)
    refused(P, P.Simulator(c, 1e-3, {'g': 0}).transient, 1e-3, nsamp=4)


# --------------------------------------------------------------------------------------------- instants of the run
def switched_pair(P, gates, source=5.0):
    """a source that two switches connect to a load each, one with a small capacitor"""
    c = P.Circuit()
    c.V('V', 'i', '0', source)
    for k in range(2):
        c.SW('S%d' % k, 'i', 'q%d' % k, 1.0, 1e9, 'g%d' % k)
        c.R('R%d' % k, 'q%d' % k, '0', 1e3)
    c.C('C', 'q0', '0', 1e-9)
    return P.Simulator(c, 1e-3, gates)


def delayed_relay(P):
    """a hysteretic buck by a comparator with a delay of 1 us; a second comparator switches within that delay"""
    c = P.Circuit()
    c.V('V', 'in', '0', 10.0)
    c.SW('S', 'in', 'x', 0.01, 1e6, 'on')
    c.D('D', '0', 'x', 0.5, 0.01, 1e6)
    c.L('L', 'x', 'o', 50e-6)
    c.C('C', 'o', '0', 10e-6)
    c.R('R', 'o', '0', 5.0)
    c.Comparator('hi', 'L.i', 1.2, hysteresis=0.4, delay=1e-6)
    c.Logic('on', 'not', ['hi'])
    c.Comparator('aux', 'L.i', 1.42, hysteresis=0.02)
    return P.Simulator(c, 2e-5, {})


def ramp_clamp(P, edges, t_corner=None):
    """1 mA into 1 uF clamped at 0.7 V (the diode turns on at 0.7 ms) next to a switched divider and, with t_corner, a
    source corner on the clamp's node"""
    c = P.Circuit()
    c.I('I', '0', 'a', 1e-3 if t_corner is None else P.PWL([0, t_corner, 2e-3], [1e-3, 1e-3, 3e-3]))
    c.C('C', 'a', '0', 1e-6)
    c.D('D', 'a', '0', 0.7, 1.0, INF)
    c.SW('S', 'a', 'b', 10.0, INF, 'g')
    c.R('R', 'b', '0', 1e4)
    return P.Simulator(c, 1e-3, {'g': edges})


@case('instant/event_joins_edge')
def event_joins_edge(P):
    """a diode event a fraction of the event-time tolerance before a gate edge, on it, and many tolerances before it"""
    for ahead in (0.3, 0.0, 50.0):
        tol = ramp_clamp(P, 0).timing.tolerance
        ramp_clamp(P, [(0.7e-3 + ahead * tol, 0.9e-3)]).transient(1.2e-3, nsamp=4)


@case('instant/event_at_corner')
def event_at_corner(P):
    """a diode event next to a corner of its source: inside the event-time tolerance on either side, and outside"""
    tol = ramp_clamp(P, 0).timing.tolerance
    for ahead in (-0.3, 0.3, 50.0):
        ramp_clamp(P, 0, 0.7e-3 + ahead * tol).transient(1.2e-3, nsamp=4)


@case('instant/coincident_events')
def coincident_events(P):
    """two equal clamps that switch at one instant, and a third 1 % later"""
    c = P.Circuit()
    for k, cap in enumerate((1e-6, 1e-6, 1.01e-6)):
        c.I('I%d' % k, '0', 'a%d' % k, 1e-3)
        c.C('C%d' % k, 'a%d' % k, '0', cap)
        c.D('D%d' % k, 'a%d' % k, '0', 0.7, 1.0, INF)
    sim = P.Simulator(c, 1e-3, {})
    sim.transient(1e-3, nsamp=4)
    sim.period_map(np.zeros(3))


@case('instant/simultaneous_kink')
def simultaneous_kink(P):
    """simultaneous diode transitions whose guards interact, in the orbit of a three-stage pump"""
    from tests.core import test_simultaneous_jacobian as SJ
    c, gates, seed = SJ.pump()
    P.Simulator(c, 1., gates, steps=24).steady_state(x0=seed, nsamp=16)


@case('instant/clocked_writes')
def clocked_writes(P):
    """registers and a counter clocked by logic outputs: a comparator through a one-shot, a gate of two clocks, and a
    register whose write moves the comparator that clocks the next one at the same instant"""
    T = 1e-4
    c = P.Circuit()
    c.V('Vs', 's', '0', P.Sine(1.0, 0.7e4, offset=0.2))
    c.R('Rs', 's', '0', 1.0)
    c.Clock('ck', T, duty=0.3)
    c.Clock('ck2', T / 2, offset=0.1 * T, duty=0.5)
    c.Comparator('cmp', 'v(s)', 0.5, hysteresis=0.1)
    c.Logic('both', 'and', ['ck', 'cmp'])
    c.OneShot('os', 'cmp', 0.13 * T)
    c.ZOH('h1', 'v(s)', 'os')
    c.ZOH('h2', 'v(s)', 'both', delay=0.05 * T)
    c.Counter('n', 'ck2', 3)
    c.ZOH('h3', 'v(s)', 'n.b1')
    c.Comparator('up', 'h3.y0', 0.4)
    c.ZOH('h4', 'h3.y0 + h1.y0', 'up')
    c.Logic('late', 'buf', ['cmp'], delay=0.2 * T, inertial=True)
    c.Logic('ship', 'buf', ['ck2'], delay=0.6 * T)
    P.Simulator(c, T, {}).transient(8 * T, nsamp=4)


@case('instant/step_into_ideal_diode')
def step_into_ideal_diode(P):
    """a stepping source across an ideal diode and a capacitor: the step turns the diode on and charges the capacitor
    impulsively; the same with a switch that closes at the step"""
    T = 1e-3
    c = P.Circuit()
    c.V('V', 'a', '0', P.Steps([0.3 * T, 0.6 * T], [2.0, 5.0], initial=1.0))
    c.D('D', 'a', 'b', 0.0, 0.0, INF)
    c.C('C', 'b', '0', 1e-6, v0=1.5)
    c.R('R', 'b', '0', 1e3)
    c.SW('S', 'a', 'm', 10.0, INF, 'g')
    c.R('Rm', 'm', '0', 1e3)
    sim = P.Simulator(c, T, {'g': [(0.6 * T, 0.8 * T)]})
    sim.transient(T, nsamp=4)
    sim.period_map(np.array([1.5] + [0.0] * (len(sim.state_names) - 1)))


@case('instant/delayed_coincidence')
def delayed_coincidence(P):
    """delayed actions due together with another event: two comparators on one threshold with equal delays, a delay that
    ends on a clock edge, and the period map through both"""
    T = 1e-4
    c = P.Circuit()
    c.V('Vs', 's', '0', P.Triangle(0.0, 1.0, T))
    c.R('Rs', 's', '0', 1.0)
    c.Clock('ck', T, duty=0.5)
    c.Comparator('a', 'v(s) + C.v', 0.5, delay=0.1 * T)
    c.Comparator('b', 'v(s) + C.v', 0.5, delay=0.1 * T)
    c.Comparator('d', 'v(s)', 0.5, delay=0.25 * T)
    for k, g in enumerate(('a', 'b', 'd', 'ck')):
        c.SW('S%d' % k, 's', 'n%d' % k, 1.0, 1e6, g)
        c.R('R%d' % k, 'n%d' % k, 'o', 1e3 * (k + 1))
    c.C('C', 'o', '0', 1e-6)
    c.R('Ro', 'o', '0', 100.0)
    c.ZOH('h', 'v(o)', 'a')
    sim = P.Simulator(c, T, {})
    r = sim.transient(3 * T, nsamp=4)
    sim.period_map(r.x1)
    sim.steady_state(nsamp=8)


@case('instant/exchange')
def exchange(P):
    """two switches that change over at one instant, each by its own delayed comparator: the period map where neither
    order of the two exists (a loop of the sources, an inductor left open), where one does not, and a register clocked
    at that instant"""
    T = 1e-3
    for load in ('L', 'R'):
        c = P.Circuit()
        c.V('Vs', 's', '0', P.Triangle(0.0, 1.0, T))
        c.R('Rs', 's', '0', 1.0)
        c.C('Cx', 'x', '0', 1e-6)
        c.R('Rx', 'x', '0', 1e3)
        c.Comparator('a', 'v(s) + v(x)', 0.5, delay=0.1 * T)
        c.Comparator('b', 'v(s) + 2*v(x)', 0.6, delay=0.05 * T)
        c.Logic('na', 'not', ['a'])
        c.V('V1', 'p', '0', 10.0)
        c.V('V2', 'q', '0', 4.0)
        c.SW('S1', 'p', 'm', 0.0, INF, 'na')
        c.SW('S2', 'q', 'm', 0.0, INF, 'b')
        if load == 'L':
            c.L('L', 'm', 'o', 1e-3)
        else:
            c.R('L', 'm', 'o', 1.0)
        c.C('Co', 'o', '0', 1e-4)
        c.R('Ro', 'o', '0', 10.0)
        if load == 'R':
            c.ZOH('h', 'v(o)', 'a')
        sim = P.Simulator(c, T, {})
        x0 = np.zeros(len(sim.state_names))
        refused(P, sim.transient, 0.5 * T, nsamp=4)
        refused(P, P.Simulator(c, 0.4 * T, {}).period_map, x0)


@case('instant/joined_sensitivity')
def joined_sensitivity(P):
    """the period map through a diode event that shares its instant with a gate edge or a corner of its source"""
    tol = ramp_clamp(P, 0).timing.tolerance
    for edges, corner in (([(0.7e-3, 0.9e-3)], None), ([(0.7e-3 + 0.3 * tol, 0.9e-3)], None), (0, 0.7e-3)):
        sim = ramp_clamp(P, edges, corner)
        sim.period_map(np.zeros(len(sim.state_names)))


@case('instant/event_at_end')
def event_at_end(P):
    """a clamp reached exactly at the end of a run, where a gate edge opens the next run (dyadic numbers: exact)"""
    T = 2.0 ** -10
    c = P.Circuit()
    c.I('I', '0', 'a', T)
    c.C('C', 'a', '0', T * T)
    c.D('D', 'a', '0', 0.75, 1.0, INF)
    c.SW('S', 'a', 'b', 10.0, INF, 'g')
    c.R('R', 'b', '0', 1e4)
    for gates in ({'g': [(0.75 * T, 0.875 * T)]}, {'g': 0}):
        chained(P.Simulator(c, T, gates, steps=256), [0.75 * T], T)


@case('instant/turn_at_threshold')
def turn_at_threshold(P):
    """a slow source that turns down, or steps down, within the event-time tolerance after it reached a diode's threshold:
    at the end of the run, and with a gate edge 0.9 tolerances after the turn"""
    T = 1e-3
    for tail in (1.0, 0.5):
        for ahead, edge in ((0.1, None), (0.9, 0.9)):
            c = P.Circuit()
            c.V('V', 's', '0', P.PWL([0.0, T, T, 2 * T], [1.0, 1.0001, 1.0001 if tail == 1.0 else tail, tail]))
            c.R('R', 's', 'a', 1e3)
            c.D('D', 'a', '0', 1.0001 - ahead * 1e-13, 0.0, INF)
            c.SW('S', 's', 'x', 1.0, 1e9, 'g')
            c.C('Cx', 'x', '0', 1e-9)
            c.R('Rx', 'x', '0', 1.0)
            gates = {'g': 0 if edge is None else [(T + edge * 1e-12, 1.5 * T)]}
            P.Simulator(c, 4 * T, gates).transient(T if edge is None else 1.2 * T, nsamp=4)


@case('instant/slow_threshold')
def slow_threshold(P):
    """a slowly rising source within the tolerance of a diode's threshold when its generator is anchored anew after a
    period, and when a gate switches"""
    T = 1e-3
    for law, edges in ((P.Sine(1e-6, 1 / T, offset=1.0), 0),
                       (P.PWL([0, 2 * T], [1.0 - 1e-6, 1.0 + 1e-6]), [(T, 1.5 * T)])):
        for below in (3e-11, 1e-10):
            c = P.Circuit()
            c.V('V', 's', '0', law)
            c.R('R', 's', 'a', 1.0)
            c.D('D', 'a', '0', 1.0 + below, 0.0, INF)
            c.V('Vx', 'x', '0', 1.0)
            c.SW('S', 'x', 'y', 1.0, 1e9, 'g')
            c.R('Ry', 'y', '0', 1e3)
            c.C('Cy', 'y', '0', 1e-9)
            P.Simulator(c, 2 * T, {'g': edges}).transient(2 * T, t0=0.0 if edges else 0.6 * T, nsamp=4)


@case('instant/top_at_threshold')
def top_at_threshold(P):
    """a parabola with dyadic coefficients whose top touches a trigger's threshold: no event, the trigger suppressed until
    its function has left the threshold; and a second, lower top of a decaying sine that crosses between two steps while
    the trigger fired at the first one"""
    c = P.Circuit()
    c.I('I', '0', 'a', P.PWL([0, 2, 4], [1.0, -1.0, -3.0]))
    c.C('C', 'a', '0', 1.0, v0=-0.5)
    c.V('Vx', 'x', '0', 1.0)
    c.SW('S', 'x', 'y', 1.0, 1e9, 'g')
    c.R('R', 'y', '0', 1e3)
    sim = P.Simulator(c, 4.0, {'g': 0}, steps=256)
    sim.add_trigger('up', 'v(a)', 'g', 1, direction=1)
    for end in (1.0 + 2.0 ** -20, 1.5):
        sim.transient(end, nsamp=4)
    T = 1e-3
    for height in (0.005, 0.01, 0.015):
        c = P.Circuit()
        c.V('V', 's', '0', P.Sine(1.0, 1 / T))
        c.R('R', 's', '0', 1.0)
        c.R('Re', 'e', '0', 1e3)
        c.C('C', 'e', '0', 0.5e-6, v0=1.0)
        c.SW('S', 's', 'y', 1.0, 1e9, 'g')
        c.R('Ry', 'y', '0', 1e3)
        sim = P.Simulator(c, 4 * T, {'g': 0}, steps=4)
        sim.add_trigger('up', 'v(s) + v(e)', 'g', 1, direction=1, const=height - 1.0 - math.exp(-2.5))
        sim.transient(2 * T, nsamp=4)


@case('instant/sensed_jump')
def sensed_jump(P):
    """a trigger's function that jumps over its threshold at a gate edge, or by another trigger's switching, and still
    rises at the end of the run; two triggers fired by one edge, the first with the longer delay"""
    for gate in ([(2e-4, 1e-3)], 0):
        c = P.Circuit()
        c.V('V', 'i', '0', 5.0)
        c.V('Vr', 'r', '0', P.PWL([0, 1e-3], [0.0, 1.0]))
        c.R('Rr', 'r', '0', 1.0)
        c.SW('S', 'i', 'a', 1.0, 1e9, 'g')
        c.R('R', 'a', 'b', 1e3)
        c.C('C', 'b', '0', 1e-6)
        c.R('Ra', 'a', '0', 100.0)
        c.SW('S2', 'i', 'q', 1.0, 1e9, 'g2')
        c.R('Rq', 'q', '0', 1e3)
        sim = P.Simulator(c, 1e-3, {'g': gate, 'g2': 0})
        if not gate:
            sim.add_trigger('on', 'v(r)', 'g', 1, direction=1, const=-0.2)
        sim.add_trigger('hi', 'v(a) + C.v', 'g2', 1, direction=1, const=-1.0)
        sim.transient(4e-4, nsamp=4)
    sim = switched_pair(P, {'g0': 0, 'g1': 0}, P.Steps([2e-4], [5.0], initial=0.0))
    sim.add_trigger('slow', 'v(i)', 'g0', 1, direction=1, const=-1.0, delay=2e-4)
    sim.add_trigger('quick', 'v(i)', 'g1', 1, direction=1, const=-2.0, delay=1e-4)
    sim.transient(8e-4, nsamp=4)


@case('instant/idle_write')
def idle_write(P):
    """a delayed action that writes the level its gate has, due within the tolerance of a diode's event"""
    sim = ramp_clamp(P, 0)
    sim.transient(1.2e-3, pending0=[(0.7e-3 + 0.3 * sim.timing.tolerance, 'g', 0)], nsamp=4)


@case('instant/delayed_clock_write')
def delayed_clock_write(P):
    """a ramp that reaches a held level at the instant at which a delayed clock renews the level: no event before it"""
    T = 2.0 ** -10
    c = P.Circuit()
    c.V('Vr', 'r', '0', P.PWL([0, 4 * T], [0.0, 4.0]))
    c.R('Rr', 'r', '0', 1.0)
    c.V('Vs', 's', '0', P.Steps([0.5 * T], [2.25], initial=1.25))
    c.R('Rs', 's', '0', 1.0)
    c.Clock('ck', T, duty=0.5)
    c.Logic('late', 'buf', ['ck'], delay=0.25 * T)
    c.ZOH('h', 'v(s)', 'late', y0=1.25)
    c.Comparator('q', 'v(r) - h.y0', 0.0)
    c.SW('S', 's', 'a', 1.0, 1e9, 'q')
    c.R('R', 'a', '0', 1e3)
    c.C('C', 'a', '0', 1e-9)
    P.Simulator(c, T, {}).transient(3 * T, nsamp=4)


@case('instant/bracket_allowance')
def bracket_allowance(P):
    """a coarsely located event on a fast ramp, later a switch that joins two capacitors with a small voltage difference:
    refused, the bracket of the event widens the allowance of its own transition only"""
    T = 1e-3
    for difference in (3e-8, 1e-6):
        c = P.Circuit()
        c.I('I', '0', 'a', P.PWL([0, 1e-7, 1e-7, T], [1.0, 1.0, 0.0, 0.0]))
        c.C('C1', 'a', '0', 1e-7)
        c.C('C2', 'b', '0', 1e-7, v0=1.0 + difference)
        c.SW('S', 'a', 'b', 0.0, INF, 'g')
        c.V('Vx', 'x', '0', 1.0)
        c.SW('S2', 'x', 'y', 1.0, 1e9, 'h')
        c.R('R', 'y', '0', 1e3)
        sim = P.Simulator(c, T, {'g': [(0.5 * T, 0.8 * T)], 'h': 0})
        sim.bisect_rtol = 1.0
        sim.add_trigger('half', 'v(a)', 'h', 1, direction=1, const=-0.5)
        refused(P, sim.transient, T, nsamp=4)


@case('instant/repeated_logic')
def repeated_logic(P):
    """a one-shot triggered again while its pulse lasts, plain and retriggerable; registers in a chain on one clock; an
    inertial delay whose pending rise is cancelled by a clock edge and wanted again by the register that a logic output
    clocks at the same instant"""
    T = 1e-4
    for again in (False, True):
        c = P.Circuit()
        c.V('V', 'i', '0', P.PWL([0.0, 1e-3], [0.0, 1.0]))
        c.R('Ri', 'i', '0', 1e3)
        c.Clock('ck', 0.2 * T, duty=0.5)
        c.OneShot('os', 'ck', 0.5 * T, retrigger=again)
        c.SW('S', 'i', 'a', 1.0, 1e9, 'os')
        c.R('R', 'a', '0', 1e3)
        c.ZOH('h1', 'v(i)', 'ck')
        c.ZOH('h2', 'h1.y0', 'ck')
        c.ZOH('h3', 'h2.y0', 'ck')
        P.Simulator(c, T, {}).transient(1.9 * T, nsamp=4)
    c = P.Circuit()
    c.V('V', 's', '0', 1.0)
    c.R('Rs', 's', '0', 1.0)
    c.Clock('ck', T, offset=0.3 * T, duty=0.4)
    c.Logic('nk', 'not', ['ck'])
    c.ZOH('h', 'v(s)', 'nk', edge='fall')
    c.Comparator('c', 'h.y0', 0.5)
    c.Logic('x', 'or', ['nk', 'c'])
    c.Logic('y', 'and', ['x', 'e'])
    c.Logic('d', 'buf', ['y'], delay=0.2 * T, inertial=True)
    c.SW('S', 's', 'a', 1.0, 1e9, 'd')
    c.R('R', 'a', '0', 1e3)
    P.Simulator(c, T, {'e': [(0.2 * T, 0.9 * T)]}).transient(0.95 * T, nsamp=4)


@case('instant/triggers')
def triggers(P):
    """a hysteretic loop by two triggers, without delay, with delays longer than the shorter phase, and two triggers on
    one threshold with different actions"""
    for d_off, d_on in ((0.0, 0.0), (3e-6, 1e-6)):
        c = P.Circuit()
        c.V('V', 'in', '0', 10.0)
        c.SW('S', 'in', 'x', 0.01, 1e6, 'g')
        c.SW('Sb', 'o', 'b', 0.01, 1e6, 'gb')
        c.D('D', '0', 'x', 0.5, 0.01, 1e6)
        c.L('L', 'x', 'o', 50e-6)
        c.C('C', 'o', '0', 10e-6)
        c.R('R', 'o', '0', 5.0)
        c.R('Rb', 'b', '0', 20.0)
        sim = P.Simulator(c, 2e-5, {'g': 1, 'gb': 0})
        sim.add_trigger('off', 'L.i', 'g', 0, direction=1, const=-1.5, delay=d_off)
        sim.add_trigger('load', 'L.i', 'gb', 1, direction=1, const=-1.5)
        sim.add_trigger('on', 'L.i', 'g', 1, direction=-1, const=-1.0, delay=d_on)
        sim.add_trigger('unload', 'L.i', 'gb', 0, direction=0, const=-1.2)
        r = sim.transient(2e-4, nsamp=8)
        sim.transient(3e-4, t0=2e-4, x0=r.x1, key0=r.final_key, gv0=r.final_gv, pending0=r.final_pending,
                      suppress0=r.final_suppress, nsamp=8)


@case('instant/own_input')
def own_input(P):
    """a comparator that switches its own input: consistent while the clock is low, refused as inconsistent when it is
    high; two comparators that move each other's inputs"""
    from tests.core.test_sliding import C, I, L, R, T, VIN
    c = P.Circuit()
    c.V('Vin', 'in', '0', VIN)
    c.SW('S1', 'in', 'sw', 0.0, INF, 'q')
    c.D('D1', '0', 'sw', 0.0, 0.0, INF)
    c.L('L1', 'sw', 'o', L)
    c.C('C1', 'o', '0', C)
    c.R('R1', 'o', '0', R)
    c.Clock('ck', T, duty=0.5)
    c.Comparator('pk', 'S1.i', I)
    c.Latch('q', 'ck', 'pk', dominant='reset')
    sim = P.Simulator(c, T, {})
    sim.transient(9e-6, nsamp=4)
    refused(P, sim.transient, 2e-5, nsamp=4)
    refused(P, sim.steady_state)
    c = P.Circuit()
    c.I('I1', '0', 'r', 1e-3)
    c.C('C1', 'r', '0', 1e-9)
    c.R('R1', 'r', 'a', 1e3)
    c.R('R2', 'a', '0', 1e3)
    c.SW('SB', 'a', '0', 1e-3, INF, 'B')
    c.Comparator('A', 'v(a)', 0.5)
    c.V('V2', 'p', '0', 5.0)
    c.SW('SA', 'p', 'b', 1e-3, INF, 'A')
    c.R('R3', 'b', '0', 1e3)
    c.Comparator('B', 'v(b)', 2.5)
    refused(P, P.Simulator(c, 1e-5, {}).transient, 2e-6, nsamp=4)


# --------------------------------------------------------------------------------------------------------- sliding
@case('sliding/one_surface')
def sliding_one(P):
    """a zero-hysteresis comparator on an inductor current: the run, the run cut at the entry, inside, at the exit of
    its segments and at a clock edge, the period-2 orbit, and the period-1 orbit refused"""
    from tests.core import test_sliding as SL
    sim = SL.buck(None)
    r = sim.transient(7.29e-5, nsamp=4)
    entry = [e['t'] for e in r.events if e['kind'] == 'sliding' and e['t'] > 3e-5][0]
    chained(sim, sorted([entry, 3.5e-5, 4.271e-5, 4.5e-5, 5e-5]), 7.29e-5)
    sim.period_map(r.x1)
    sim.steady_state(nsamp=16)
    refused(P, sim.steady_state, nper=1)


@case('sliding/two_surfaces')
def sliding_two(P):
    """two comparators sliding at once, entered in either order"""
    from tests.core import test_sliding as SL
    sim = SL.dual(None)
    sim.transient(1e-4, nsamp=4)
    for i1, i2 in ((2.1, 1.4), (2.0, 1.7)):
        initial = {'L1.i': i1, 'L2.i': i2, 'C1.v': 5., 'C2.v': 5.}
        sim.period_map(np.array([initial[name] for name in sim.state_names]))
    sim.steady_state(nsamp=8)


@case('sliding/not_affine')
def sliding_not_affine(P):
    """a boost whose segments have a state-dependent switching difference (integrated numerically)"""
    from tests.core import test_sliding as SL
    sim = SL.boost(None)
    r = sim.transient(1.2e-4, nsamp=4)
    sim.period_map(r.x1)


@case('sliding/exit_at_pole')
def sliding_exit_at_pole(P):
    """a node held on a triangle by a switch, left shortly before the voltage across the switch vanishes"""
    from tests.core import test_sliding as SL
    for vin in (3.0, 5.0):
        sim = SL.clamp(None, vin, lambda c: c.Limiter('lim', 'v(out)', 0, 1))
        r = sim.transient(1.4e-3, nsamp=4)
        sim.period_map(r.x1)
        sim.steady_state(nsamp=8)


@case('sliding/moving_load')
def sliding_load(P):
    """segments across the corners of a PWL load and under a sine load"""
    from tests.core import test_sliding as SL
    for load in (P.PWL([0.0, 1.23e-5, 1.27e-5, 2.5e-5, 3.31e-5, 5.52e-5, 1e-4], [0.0, 0.0, 0.6, 0.55, 0.6, -0.4, 0.3]),
                 P.Sine(0.5, 37e3)):
        SL.buck(None, load).transient(6e-5, nsamp=4)


@case('sliding/trigger_pair')
def trigger_pair(P):
    """a pair of opposite triggers on a node voltage: one segment to the end of the run, and the segment left when the
    source falls"""
    for value in (10.0, P.PWL([0.0, 4e-6, 6e-6, 1e-5], [10.0, 10.0, 0.5, 0.5])):
        c = P.Circuit()
        c.V('V1', 'in', '0', value)
        c.R('R1', 'in', 'a', 1e3)
        c.C('C1', 'a', '0', 1e-9)
        c.SW('S1', 'a', 'b', 1.0, 1e9, gate='g')
        c.R('R2', 'b', '0', 10.0)
        sim = P.Simulator(c, 1e-5, {})
        sim.add_trigger('up', 'v(a)', 'g', 1, direction=1, const=-1.0)
        sim.add_trigger('dn', 'v(a)', 'g', 0, direction=-1, const=-1.0)
        sim.transient(1e-5, nsamp=10)

@case('sliding/delayed_loop')
def delayed_loop(P):
    """the peak-current loop with a short comparator delay (a resolved relay cycle, no segment), alone and beside a
    converter that slides across the delayed bit writes"""
    from tests.core import test_sliding as SL
    for parts, t_end in (([(1.0, SL.I, SL.R, 5e-8)], 3e-5), ([(1.0, SL.I, SL.R, 0.0), (1.5, 2.0, 3.0, 2e-8)], 5e-5)):
        c = P.Circuit()
        c.Clock('ck', SL.T, duty=0.5)
        for k, (scale, level, load, delay) in enumerate(parts):
            c.V('Vin%d' % k, 'in%d' % k, '0', SL.VIN)
            c.SW('S%d' % k, 'in%d' % k, 'sw%d' % k, 0.0, INF, 'q%d' % k)
            c.D('D%d' % k, '0', 'sw%d' % k, 0.0, 0.0, INF)
            c.L('L%d' % k, 'sw%d' % k, 'o%d' % k, scale * SL.L)
            c.C('C%d' % k, 'o%d' % k, '0', SL.C)
            c.R('R%d' % k, 'o%d' % k, '0', load)
            c.Comparator('pk%d' % k, 'L%d.i' % k, level, delay=delay)
            c.Latch('q%d' % k, 'ck', 'pk%d' % k, dominant='reset')
        P.Simulator(c, SL.T, {}).transient(t_end, nsamp=2)

@case('sliding/narrow_band')
def narrow_band(P):
    """a hysteresis below the resolution of the event times (slides), a comparator delay (a relay cycle, no segment)
    and a band whose cycle exceeds the event budget (refused)"""
    from tests.core.test_sliding import C, I, L, R, T, VIN
    for hysteresis, delay in ((1e-9 * I, 0.0), (0.0, 5e-8), (1e-6 * I, 0.0)):
        c = P.Circuit()
        c.V('Vin', 'in', '0', VIN)
        c.SW('S1', 'in', 'sw', 0.0, INF, 'q')
        c.D('D1', '0', 'sw', 0.0, 0.0, INF)
        c.L('L1', 'sw', 'o', L)
        c.C('C1', 'o', '0', C)
        c.R('R1', 'o', '0', R)
        c.Clock('ck', T, duty=0.5)
        c.Comparator('pk', 'L1.i', I, hysteresis=hysteresis, delay=delay)
        c.Latch('q', 'ck', 'pk', dominant='reset')
        sim = P.Simulator(c, T, {})
        sim.max_events_period = 200
        refused(P, sim.transient, 3e-5, nsamp=4)


# ------------------------------------------------------------------------------------------- charge and near-ideal parts
def pwl_charge(c0, v0, n, vmax):
    v = np.concatenate([[0.0], np.geomspace(0.06, vmax, n)])
    return [(float(a), float(2 * c0 * v0 * (math.sqrt(1 + a / v0) - 1))) for a in v]


@case('charge/recovery_cell')
def recovery_cell(P):
    """hard turn-on into a body diode with stored charge: its snap-off, a linear and a PWL output charge"""
    from tests.regression import test_recovery as RV
    T = 4e-7
    for coss in (1e-9, pwl_charge(10e-9, 2.0, 25, 60.0)):
        c, gates = RV.build(48.0, 20.0, 2e-3, 2e-3, 5e-3, 0.8, 50e-9, coss, 20e-9, 80e-9, T)
        P.Simulator(c, T, gates).transient(200e-9, nsamp=8)


@case('charge/on_breakpoint')
def on_breakpoint(P):
    """a PWL capacitor that starts exactly on a breakpoint of its charge, charged up and down from it"""
    for current in (1e-3, -1e-3):
        c = P.Circuit()
        c.I('I', '0', 'a', current)
        c.CQ('Cn', 'a', '0', [(-10.0, -10e-9), (0.0, 0.0), (5.0, 10e-9), (20.0, 100e-9)])
        P.Simulator(c, 1e-5, {}).transient(4e-6, x0={'Cn.q': 10e-9}, nsamp=4)
        c.R('R', 'a', 'b', 1e3)
        c.SW('S', 'b', '0', 1.0, 1e9, 'g')
        P.Simulator(c, 1e-5, {'g': [(1e-6, 2e-6)]}).transient(4e-6, x0={'Cn.q': 10e-9}, nsamp=4)


@case('charge/sync_buck')
def sync_buck(P):
    """steady states of a synchronous buck with PWL output charges, without and with stored charge in the body diodes"""
    T, qv = 1e-5, pwl_charge(9.9e-9, 6.0, 20, 60.0)
    for tau in (None, 68.6e-9):
        c = P.Circuit()
        c.V('Vin', 'p', '0', 48.0)
        body = dict(vf=0.8, ron=1e-3, roff=1e9, tau=tau)
        c.mosfet('Q1', 'p', 'x', 'g1', 1e-3, qv, body, roff=1e9)
        c.mosfet('Q2', 'x', '0', 'g2', 1e-3, qv, body, roff=1e9)
        c.L('L1', 'x', 'o', 10e-6)
        c.R('Ro', 'o', 'o1', 0.1)
        c.V('Vo', 'o1', '0', 22.0)
        P.Simulator(c, T, P.halfbridge(T, duty=0.5, dead=60e-9)).steady_state(nsamp=16)


@case('charge/coupled_rectifier')
def coupled_rectifier(P):
    """coupled inductors, an ideal transformer, a charge-controlled diode and a PWL capacitor in one steady state"""
    c = P.Circuit()
    c.V('Vin', 'in', '0', 12.0)
    c.R('Rin', 'in', 'p', 0.5)
    c.SW('S1', 'p', 'sw', gate='g1', ron=0.05, roff=1e6)
    c.L('L1', 'sw', '0', 100e-6)
    c.L('L2', 's', '0', 400e-6)
    c.K('K12', ['L1', 'L2'], np.array([[100e-6, 150e-6], [150e-6, 400e-6]]))
    c.XF('X1', [('sw', '0', 1.0), ('x2', '0', 2.0)])
    c.D('D1', 's', 'out', vf=0.7, ron=0.05, roff=1e7, tau=1e-7)
    c.CQ('Cnl', 'out', '0', np.array([[-10.0, -5e-9], [0.0, 0.0], [5.0, 5e-9], [20.0, 10e-9]]))
    c.R('Rload', 'out', 'x2', 10.0)
    sim = P.Simulator(c, 20e-6, {'g1': [(0.0, 8e-6)]}, steps=64)
    sim.transient(6e-5, nsamp=8)
    sim.steady_state(nsamp=16)


@case('stiff/precision_full')
def precision_full(P):
    """near-ideal parts with every configuration in the precise arithmetic: a transient and a steady state"""
    T = 2e-5
    c = P.Circuit()
    c.V('Vg', 'p', '0', 100.0)
    for q, a, b, g in (('Q1', 'p', 'a', 'g1'), ('Q2', 'a', '0', 'g2')):
        c.SW(q, a, b, ron=1e-3, roff=1e9, gate=g)
    c.C('Cq', 'a', '0', 1e-12)
    c.L('L', 'a', 'x', 1e-4)
    c.C('C', 'x', 'm', 1e-6)
    c.D('D1', 'm', 'o', 1e-3, 1e-4, 1e9)
    c.D('D2', '0', 'm', 1e-3, 1e-4, 1e9)
    c.C('Cj', 'm', 'o', 1e-12)
    c.V('Vo', 'o', '0', 40.0)
    for precision in ('required', 'fast', 'full'):
        sim = P.Simulator(c, T, P.halfbridge(T, dead=1e-7), steps=40, precision=precision)
        sim.transient(1.5 * T, nsamp=8)
        sim.steady_state(nsamp=8)


@case('stiff/no_guards')
def no_guards(P):
    """a near-ideal network without diodes or triggers in the precise arithmetic: intervals without an event search"""
    c = P.Circuit()
    c.V('V', 'a', '0', 10.0)
    c.SW('S1', 'a', 'b', 1e-3, 1e9, 'g')
    c.SW('S2', 'b', '0', 1e-3, 1e9, 'n')
    c.C('Cb', 'b', '0', 1e-12)
    c.L('L', 'b', 'o', 1e-4)
    c.C('C', 'o', '0', 1e-5)
    c.R('R', 'o', '0', 10.0)
    T = 1e-5
    for precision in ('full', 'fast'):
        sim = P.Simulator(c, T, P.pwm(T, 0.4, hi='g', lo='n'), steps=50, precision=precision)
        r = sim.transient(3 * T, nsamp=8)
        sim.transient(3 * T, record=False)
        sim.period_map(r.x1)
        sim.steady_state(nsamp=8)


@case('stiff/ringing')
def ringing(P):
    """a fast ringing that decays inside each interval, alone, twice with close and with equal eigenvalues (a Jordan
    block): the step grows once the ringing is below every guard's tolerance"""
    from tests.core import test_coarse_grid_clusters as CG
    for name in ('single', 'mirrored 1e-4 off', 'cascade', 'peak current mirrored'):
        sim = CG.CIRCUITS[name](None)
        r = sim.steady_state(nsamp=16)
        sim.period_map(r.x0)
        sim.transient(2 * sim.T, x0=r.x0, record=False)


@case('stiff/shared_cut_set')
def shared_cut_set(P):
    """an inductor cut-set that every configuration of a stiff rectifier holds, its rows known to 1e-5 of the scale: from
    rest, and with the precision changed on one simulator"""
    from tests.core import test_constraint_rounding as CR
    for roff in (1e10, 1e7):
        CR.simulator(roff, None).transient(CR.T, nsamp=4)
    sim = CR.simulator(1e10, None)
    for precision, end in (('fast', 0.05), ('required', 1.0)):
        sim.precision = precision
        sim.transient(end * CR.T, nsamp=4)


@case('stiff/setting_change')
def setting_change(P):
    """one simulator whose precision, step and reduction change between its runs"""
    ckt, T = _light_multiplier(P)
    sim = P.Simulator(ckt, T, P.halfbridge(T, dead=0.2e-6), steps=100)
    sim.steady_state(nsamp=8)
    for name, value in (('precision', 'fast'), ('precision', 'full'), ('precision', 'required'), ('h_base', T / 37),
                        ('reduce', False), ('bisect_rtol', 1e-12)):
        setattr(sim, name, value)
        sim.transient(1.3 * T, nsamp=8)


# ------------------------------------------------------------------------------------------------------ engine options
def _light_multiplier(P):
    c = P.Circuit()
    c.V('Vin', 'p', '0', 100.0)
    c.SW('S1', 'p', 'a', ron=0.01, roff=1e9, gate='g1')
    c.SW('S2', 'a', '0', ron=0.01, roff=1e9, gate='g2')
    c.L('L', 'a', 'b', 20e-6)
    c.C('C1', 'b', 'm', 100e-9)
    c.D('D1', '0', 'm', vf=0.7, ron=0.05, roff=1e9)
    c.D('D2', 'm', 'o', vf=0.7, ron=0.05, roff=1e9)
    c.C('Co', 'o', '0', 1e-6)
    c.R('RL', 'o', '0', 1e4)
    return c, 2e-5


@case('options/no_reduction')
def no_reduction(P):
    """reduce=False, hump=False and scan=False on a doubler; inductors in series, refused until reduce is switched on"""
    ckt, T = _light_multiplier(P)
    for kw in (dict(reduce=False), dict(hump=False), dict(scan=False)):
        sim = P.Simulator(ckt, T, P.halfbridge(T, dead=0.2e-6), steps=100, **kw)
        sim.transient(3 * T, nsamp=8)
        sim.steady_state(nsamp=8)
    c = P.Circuit()
    c.V('V', 'a', '0', 5.0)
    c.L('L1', 'a', 'b', 1e-3)
    c.L('L2', 'b', 'c', 2e-3)
    c.R('R', 'c', '0', 10.0)
    sim = P.Simulator(c, 1e-3, {})
    for value in (False, True):
        sim.reduce = value
        refused(P, sim.transient, 1e-3, nsamp=4)


@case('options/recorded_steps')
def recorded_steps(P):
    """recorded intervals split after a few steps, pieces that keep step sums, a lazy record and a raw run"""
    ckt, T = _light_multiplier(P)
    sim = P.Simulator(ckt, T, P.halfbridge(T, dead=0.2e-6), steps=100)
    for name, value in (('rec_steps_max', 5), ('piece_steps_full', 4)):
        setattr(sim, name, value)
        sim.transient(2 * T, nsamp=32)
    sim.transient(2 * T, nsamp=8, record='lazy')
    sim.transient(2 * T, record=False)
    sim.steady_state(nsamp=8, record=False)


@case('options/coarse_grid')
def coarse_grid(P):
    """long quiet intervals between events of a DCM buck, where the event search takes coarser steps"""
    from tools import bench as B
    T = 1e-3
    sim = P.Simulator(B._buck(P, 600.0, L=2e-6), T, {'g': [(0.0, 0.005 * T)]}, steps=2000)
    sim.transient(3 * T, nsamp=8)


# --------------------------------------------------------------------------------------------------------- symmetry
@case('symmetry/half_bridge')
def symmetry_half_bridge(P):
    """symmetry=True on a split-bus half bridge, then with one rail changed: refused, and solved with 'fallback'"""
    from tests.regression import test_continuation_triggers as CT
    ckt, T, gates, sym = CT.hb_llc()
    sim = P.Simulator(ckt, T, gates, steps=200)
    sim.set_symmetry(**sym)
    r = sim.steady_state(symmetry=True, nsamp=16)
    ckt.set('Vp', 190.0)
    start = dict(x0=r.x0, key0=r.key_start, nsamp=16)
    refused(P, sim.steady_state, symmetry=True, **start)
    sim.steady_state(symmetry='fallback', **start)


@case('symmetry/full_bridge')
def symmetry_full_bridge(P):
    """symmetry=True on the full-bridge LCC, recorded and not"""
    from tests.support.circuits import lcc_fb
    ckt, gates, T, _ = lcc_fb()
    sim = P.Simulator(ckt, T, gates, steps=80)
    sim.set_symmetry(pairs=[('Q1', 'Q3'), ('Q2', 'Q4'), ('D5', 'D6'), ('D7', 'D8'), ('Cj5', 'Cj6'), ('Cj7', 'Cj8')],
                     nodes=[('a', 'b'), ('r1', 's0'), ('j5', 'j6'), ('j7', 'j8')],
                     negate=['Lr', 'Cs', 'Lk1', 'Lm', 'Lk2', 'Cpar'])
    sim.steady_state(symmetry=True, nsamp=16)
    sim.steady_state(symmetry=True, record=False)


@case('symmetry/pending_gates')
def symmetry_pending(P):
    """a clocked half bridge with delayed gates whose turn-off is pending at the half period"""
    T = 1e-5
    c = P.Circuit()
    c.V('Vp', 'p', '0', 10.0)
    c.V('Vn', '0', 'n', 10.0)
    for k, (a, b) in enumerate((('p', 'x'), ('x', 'n'))):
        c.Clock('ck%d' % k, T, offset=0.5 * k * T, duty=0.45)
        c.Logic('g%d' % k, 'buf', ['ck%d' % k], delay=0.1 * T)
        c.SW('S%d' % k, a, b, 0.1, 1e6, 'g%d' % k)
    c.SW('T0', 'p', 'u', 1.0, 1e6, 'ck0')
    c.SW('T1', 'w', 'n', 1.0, 1e6, 'ck1')
    c.R('Ru', 'u', '0', 100.0)
    c.R('Rw', '0', 'w', 100.0)
    c.L('L', 'x', 'o', 1e-5)
    c.R('R', 'o', '0', 3.0)
    sim = P.Simulator(c, T, {})
    sim.set_symmetry(pairs=[('S0', 'S1'), ('T0', 'T1'), ('Ru', 'Rw'), ('Vp', 'Vn')], nodes=[('p', 'n'), ('u', 'w')],
                     negate=['L', 'R'])
    sim.steady_state(symmetry=True, nsamp=8)


# ---------------------------------------------------------------------------------------------------- periodic solves
@case('orbit/origin_shift')
def origin_shift(P):
    """a delayed turn-off pending at t = 0: the shooting origin moves; the same orbit from a fixed origin and from the
    state at the moved one"""
    from tests.regression import test_continuation_triggers as CT
    sim = CT.pcm(0.05 * CT.T, 0.5 * CT.T, 5.0)
    r = sim.steady_state(orbit='any', nsamp=16)
    s, st = r.info['origin'], r.info['origin_state']
    sim.steady_state(orbit='any', origin=('auto', s), x0=st['x0'], key0=st['key0'], gv0=st['gv0'],
                     pending0=st['pending0'] or None, suppress0=st['suppress0'] or None, nsamp=16)
    sim.steady_state(orbit='any', origin=s, nsamp=16)


@case('orbit/zvs_triggers')
def zvs_triggers(P):
    """a half bridge turned on by its falling drain voltage: actions pending at T, and a trigger just before T"""
    from tests.regression import test_triggers as TR
    for phi in (0.0, 1e-5 - 40e-9, 1e-5 - 60e-9):
        TR.hb_zvs(phi).steady_state(nsamp=16)


@case('orbit/long_delays')
def long_delays(P):
    """comparator delays of 0.6 T and 1.3 T without slope compensation: the period-2 and period-3 attractors, a drift
    and a structure that cycles (both refused), and the unstable orbit reached by continuation in the delay"""
    from tests.regression import test_continuation_triggers as CT
    for delay, phase in ((0.6, 0.0), (0.6, 0.5), (1.3, 0.0)):
        refused(P, CT.pcm(delay * CT.T, phase * CT.T, 5.0).steady_state, nsamp=16, max_transient=600)
    refused(P, CT.pcm(0.6 * CT.T, 0.0, 5.0).steady_state, orbit='any')
    refused(P, CT.pcm(0.6 * CT.T, 0.5 * CT.T, 5.0).steady_state, orbit='any', route='newton', jacobian='fd',
            nsamp=8)
    sim = CT.pcm(0.05 * CT.T, 0.5 * CT.T, 5.0)
    r = sim.steady_state(orbit='any', nsamp=16)

    def delay(value):
        sim.triggers[0].delay = value
    P.continuation(sim, delay, 0.6 * CT.T, start=0.05 * CT.T, x0=r.x0, key0=r.key_start, orbit='any')


@case('orbit/several_periods')
def several_periods(P):
    """nper = 3 on a period-1 orbit; a peak-current converter at duty 0.6: the unstable period-1 orbit refused with
    nper = 1 and returned with orbit='any', the period-4 orbit by nper = 4 and as the attractor"""
    from tests.core import test_orbit_border as OB
    ckt, T = _light_multiplier(P)
    P.Simulator(ckt, T, P.halfbridge(T, dead=0.2e-6), steps=100).steady_state(nper=3, nsamp=8)
    for kw in (dict(nper=1), dict(nper=1, orbit='any'), dict(nper=4), {}):
        refused(P, OB.pcm(None, 0.6).steady_state, nsamp=16, **kw)

@case('orbit/coexisting')
def coexisting(P):
    """a hardening resonance with two stable orbits: the one each start leads to, by either route"""
    from tests.adversarial.test_steady import _hardening_tank
    sim = _hardening_tank(P.get_backend(), R=0.02)
    for x0 in ({'L1.i': 0.0, 'Cq.q': 0.0}, {'L1.i': 0.0, 'Cq.q': 1.8}):
        for kw in (dict(n_init=0), dict(n_init=3), dict(n_init=0, orbit='any')):
            sim.steady_state(x0=x0, nsamp=16, **kw)


@case('orbit/boundary_routes')
def boundary_routes(P):
    """a buck next to the DCM boundary by Newton from a settled pattern, by finite differences, in the pseudo-transient
    mode, and with too few iterations and periods (refused)"""
    from tools import bench as B
    T = 1e-5

    def simulator():
        return P.Simulator(B._buck(P, 5.72), T, {'g': [(0.0, 0.3 * T)]})
    sim = simulator()
    sim.steady_start = 'settled'
    sim.steady_state(route='newton', nsamp=8)
    simulator().steady_state(route='newton', jacobian='fd', nsamp=8)
    ckt, T1 = _light_multiplier(P)
    for mode in ('ptc', 'picard', 'transient'):
        sim = P.Simulator(ckt, T1, P.halfbridge(T1, dead=0.2e-6), steps=100)
        sim._ss_mode0 = mode
        refused(P, sim.steady_state, route='newton', nsamp=8, max_transient=200, n_init=0)
    refused(P, simulator().steady_state, route='newton', max_iter=2, max_transient=0, n_init=0)


@case('orbit/conserved')
def conserved(P):
    """states the period map keeps: the charge of a floating node, the flux of an inductor loop, the charge kept only
    along the orbit (the switch at the node stays open)"""
    from tests.core import test_conserved_quantity as CQ
    T, on = CQ.T, [(0.0, 0.5 * CQ.T)]
    start = {'C1.v': 1000.0, 'C2.v': 2000.0}
    for ckt, gates, x0 in ((CQ.floating(), {'clk': on}, start), (CQ.parallel_inductors(), {'clk': on},
                                                                {'L1.i': 0.3, 'L2.i': -0.1}),
                           (CQ.floating(True), {'clk': on, 'g2': []}, start)):
        for kw in ({}, dict(route='newton')):
            sim = P.Simulator(ckt, T, gates)
            sim.steady_start = 'settled' if kw else 'direct'
            sim.steady_state(x0=x0, nsamp=8, **kw)


@case('orbit/held_leak')
def held_leak(P):
    """a held charge the circuit does not conserve (a leak hidden from the conservation graph): refused"""
    from tests.core import test_held_residual as HR
    c = HR.floating_secondary(ron=1.0)
    c.V('Vb', 'vb', '0', 100.0)
    c.R('RLEAK', 's2', 'vb', HR.RLEAK)
    restore = HR._hide_leak()
    try:
        refused(P, P.Simulator(c, HR.T, {'g1': [(0.0, 0.5 * HR.T)], 'g2': [(0.5 * HR.T, HR.T)]}).steady_state, nsamp=8)
    finally:
        restore()


@case('orbit/screened')
def screened(P):
    """an LLC converter at two loads: borders near the orbit, most of them screened out before a probe run"""
    from tests.core import test_border_screen as BS
    BS.solves(None)


@case('orbit/drift')
def drift(P):
    """a capacitor charged by a constant current: the drift ends on a clamp, and without the clamp no orbit exists"""
    for clamp in (True, False):
        c = P.Circuit()
        c.I('I', '0', 'a', 1e-5)
        c.C('C', 'a', '0', 1e-8)
        c.V('Vs', 's', '0', P.Square(0.0, 1.0, 1e-3))
        c.R('Rs', 's', 'm', 1e3)
        c.C('Cm', 'm', '0', 1e-7)
        if clamp:
            c.V('Vc', 'c', '0', 40.0)
            c.D('D', 'a', 'c', 0.5, 1.0, INF)
        for route in ('evolve', 'newton'):
            refused(P, P.Simulator(c, 1e-3, {}).steady_state, route=route, nsamp=8, max_transient=300)


@case('orbit/left')
def left(P):
    """Newton on an unstable orbit, which is then left along its unstable direction: to a stable orbit of a hardening
    resonance on either side, and to the period-6 attractor of a peak-current converter"""
    from tests.adversarial.test_steady import _hardening_tank
    from tests.core import test_orbit_border as OB
    sim = _hardening_tank(P.get_backend(), R=0.02)
    unstable = sim.steady_state(x0={'L1.i': 0.0, 'Cq.q': 1.2}, orbit='any', route='newton', n_init=0, nsamp=16)
    for step in (-0.02, 0.02):
        sim.steady_state(x0=np.asarray(unstable.x0) * (1.0 + step), route='newton', n_init=0, nsamp=16)
    sim = OB.pcm(None, 0.7)
    refused(P, sim.steady_state, route='newton', nper=1, x0={'L1.i': 2.85}, nsamp=8)
    sim.steady_state(route='newton', x0={'L1.i': 2.85}, nsamp=8)


@case('orbit/borders')
def borders(P):
    """orbits within the probe reach of a border of the period map: a comparator whose immediate or delayed firing sits
    next to a gate edge (accepted with orbit='any', refused otherwise), farther from it, and rate limiters that track at
    the shooting origin"""
    from tests.core import test_orbit_border as OB
    for d, delay in ((1e-9, 0.0), (1e-9, 1e-6), (1e-6, 0.0)):
        sim = OB.jump_circuit(d, None, delay)
        sim.steady_state(orbit='any', route='newton', tol=1e-10, nsamp=8)
        refused(P, sim.steady_state, tol=1e-10, nsamp=8, max_transient=200)
    OB.rate_circuit(None).steady_state(orbit='any', route='newton', tol=1e-10, nsamp=8)


@case('orbit/border_kinds')
def border_kinds(P):
    """an orbit next to each kind of border: a peak just below and just above a limit, a guard largest at a gate edge just
    below and just above zero, an event just before and just after a clock edge, two events that follow each other, a peak
    that touches an ideal clamp (dyadic numbers: exact)"""
    from tests.core import test_orbit_border as OB
    kw = dict(orbit='any', route='newton', nsamp=8)
    for d in (1e-10, -1e-10):
        for kind in ('limiter', 'clamp'):
            OB.touch_circuit(kind, d, None).steady_state(**kw)
        OB.edge_circuit(0.1 * d, None).steady_state(tol=1e-10, **kw)
    T = 1e-5

    def buck(longest):
        c = P.Circuit()
        c.V('Vin', 'in', '0', 10.0)
        c.SW('S1', 'in', 'sw', 0.0, INF, 'g')
        c.D('D1', '0', 'sw', 0.0, 0.0, INF)
        c.L('L1', 'sw', 'm', 10e-6, i0=1.0)
        c.R('RL', 'm', 'o', 0.3)
        c.V('Vo', 'o', '0', 3.0)
        c.Clock('ck', T, duty=0.01)
        c.Clock('win', T, duty=longest / T)
        c.Comparator('pk', 'L1.i', 5.0)
        c.Latch('q', 'ck', 'pk')
        c.Logic('g', 'and', ['q', 'win'])
        return P.Simulator(c, T, {})
    t = next(e['t'] for e in buck(0.9 * T).steady_state(nsamp=8, tol=1e-11).events if e['kind'] == 'state')
    for ahead in (5e-9, -5e-9):
        buck(t + ahead * T).steady_state(**kw)
    T = 1e-3
    c = P.Circuit()
    c.V('V', 's', '0', P.Square(0.0, 1.0, T))
    for k, d in enumerate((0.0, 2e-8)):
        c.R('R%d' % k, 's', 'a%d' % k, 1e3)
        c.C('C%d' % k, 'a%d' % k, '0', 3e-7)
        c.Comparator('q%d' % k, 'v(a%d)' % k, 0.5 + d)
        c.SW('S%d' % k, 'a%d' % k, 'b%d' % k, 1.0, 1e9, 'q%d' % k)
        c.R('Rb%d' % k, 'b%d' % k, '0', 5e3)
    P.Simulator(c, T, {}).steady_state(**kw)
    c = P.Circuit()
    c.I('I', '0', 'a', P.PWL([0, 2, 2, 4], [1.0, -1.0, 0.0, 0.0], period=4.0))
    c.C('C', 'a', '0', 1.0)
    c.V('Vh', 'h', '0', 0.5)
    c.D('D', 'a', 'h', 0.0, 0.0, INF)
    c.SW('S', 'a', 'e', 0.0, INF, 'g')
    c.R('R', 'e', '0', 2.0 ** -9)
    P.Simulator(c, 4.0, {'g': [(2.0, 4.0)]}, steps=256).steady_state(**kw)


@case('orbit/section_place')
def section_place(P):
    """autonomous orbits whose section lies between the crossing of a delayed comparator and its action, and a fraction of
    the event-time tolerance before and after a diode's threshold"""
    sim = delayed_relay(P)
    r = sim.transient(2e-4, nsamp=4)
    sim.steady_state_autonomous('aux.on', x0=r.x1, gv0=r.final_gv, pending0=r.final_pending,
                                suppress0=r.final_suppress, t_max=1e-4, nsamp=8)
    for ahead in (0.3, -0.3):
        c = P.Circuit()
        c.I('I', '0', 'a', 1e-3)
        c.C('C', 'a', '0', 1e-6)
        c.SW('S', 'a', 'b', 1.0, INF, 'g')
        c.R('R', 'b', '0', 100.0)
        c.V('Vh', 'h', '0', 0.5)
        c.D('D', 'a', 'h', 0.5 + ahead * 1e-9, 100.0, INF)
        sim = P.Simulator(c, 1e-3, {'g': 0})
        sim.add_trigger('up', 'v(a)', 'g', 1, direction=1, const=-1.0, delay=1e-4)
        sim.add_trigger('dn', 'v(a)', 'g', 0, direction=-1, const=-0.4)
        sim.steady_state_autonomous('up', x0={'C.v': 1.0}, gv0={'g': 0}, pending0=[(1e-4, 'g', 1)], suppress0=['up'],
                                    t_max=5e-3, nsamp=8)

@case('orbit/autonomous')
def autonomous(P):
    """autonomous orbits by triggers: a hysteretic buck with delays longer than the trigger spacing from a transient,
    the orbit again from its own section data, a self-oscillating push-pull with an action pending at the section, a
    section that never fires and a period limit"""
    from tests.regression import test_continuation_triggers as CT, test_triggers as TR
    sim = CT.hyst_buck(100e-6)
    tr = sim.transient(3e-5, x0={'L.i': 2.0, 'Co.v': 20.0}, gv0={'g': 1}, nsamp=8)
    start = dict(gv0=tr.final_gv, pending0=tr.final_pending, suppress0=tr.final_suppress, t_max=1e-4)
    r = sim.steady_state_autonomous('lo', x0=tr.x1, nsamp=16, **start)
    sim.steady_state_autonomous('lo', x0=r.x0, gv0=r.info['gv0'], pending0=r.info['pending'],
                                suppress0=r.info['suppress'], key0=r.info['key'], t_max=1e-4, record=False)
    refused(P, sim.steady_state_autonomous, 'lo', x0=tr.x1, n_init=0, **dict(start, t_max=1e-6))
    refused(P, sim.steady_state_autonomous, 'lo', x0=tr.x1, n_init=0, max_iter=1, **start)
    T = 1 / 24e3
    sim = TR.cfpp()
    tr = sim.transient(3 * T, x0={'Cr.v': 60.0, 'Lin.i': 1.5, 'Lk2.i': 1.5}, gv0={'g2': 1}, nsamp=8)
    sim.steady_state_autonomous('zc_f', x0=tr.x1, gv0=tr.final_gv, pending0=tr.final_pending, t_max=5 * T, n_init=0,
                                nsamp=16)


@case('orbit/relay_oscillator')
def relay_oscillator(P):
    """an undamped tank driven against its voltage by a relay with hysteresis, clamped by a diode: a small stable
    orbit, an unstable one (refused, returned with orbit='any') and a clamped stable one, by starts between them; with a
    low clamp Newton fails and plain section periods lead on, also without any left (refused)"""
    def simulator(clamp):
        c = P.Circuit()
        c.L('L', 'a', '0', 1e-3)
        c.C('C', 'a', '0', 1e-6)
        c.G('G', 'a', '0', '-6e-4*v(a)')
        c.I('Ib', '0', 'a', 0.01)
        c.V('Vn', 'n', '0', -200.0)
        c.R('Rn', 'n', 'x', 1e4)
        c.SW('S', 'x', 'a', 1.0, 1e9, 'g')
        c.V('Vc', 'c', '0', clamp)
        c.D('D', 'a', 'c', 0.5, 5.0, INF)
        sim = P.Simulator(c, 2e-4, {})
        sim.add_trigger('up', 'v(a)', 'g', 1, direction=1, const=-3.0)
        sim.add_trigger('dn', 'v(a)', 'g', 0, direction=-1, const=3.0)
        return sim
    for clamp, i0, kw in ((40.0, -0.016, {}), (40.0, -0.5, {}), (40.0, -0.5, dict(orbit='any')), (40.0, -1.9, {}),
                          (15.0, -0.5, {}), (15.0, -0.5, dict(max_transient=0)),
                          (15.0, -0.5, dict(n_init=2, t_max=1e-6))):
        kw = dict(dict(n_init=0, max_transient=400), **kw)
        refused(P, simulator(clamp).steady_state_autonomous, 'up', x0={'C.v': 3.0, 'L.i': i0}, gv0={'g': 1}, nsamp=8,
                **kw)


@case('orbit/homotopy')
def homotopy(P):
    """a light load reached by continuation: by steady_state(homotopy=) after a failed direct solve, by a path with
    given steps, and a target no solve reaches (refused)"""
    from tests.regression import test_continuation_triggers as CT
    ckt, T = _light_multiplier(P)
    ckt.set('RL', 1e6)
    sim = P.Simulator(ckt, T, P.halfbridge(T, dead=0.2e-6), steps=100)
    sim.steady_state(homotopy=dict(param='RL', start=1e3), max_iter=8, max_transient=0, n_init=2, route='newton')
    sim = CT.build_pool()
    P.continuation(sim, 'RL', 100.0, start=2.5, steps=3)
    refused(P, P.continuation, sim, 'RL', 1e5, start=2.5, steps=1, max_halvings=0, max_iter=1, max_transient=0,
            route='newton')


# --------------------------------------------------------------------------------------------------------- refusals
@case('refusal/singular')
def singular(P):
    """ideal switches that close a loop of voltages, at the start and at a later edge, and a node left floating"""
    for gates in ({'g1': 1, 'g2': 1}, {'g1': 1, 'g2': [(0.4e-3, 0.8e-3)]}):
        c = P.Circuit()
        c.V('V1', 'a', '0', 5.0)
        c.V('V2', 'b', '0', 3.0)
        c.SW('S1', 'a', 'x', 0.0, INF, 'g1')
        c.SW('S2', 'b', 'x', 0.0, INF, 'g2')
        c.R('R', 'x', 'y', 10.0)
        c.C('C', 'y', '0', 1e-5)
        refused(P, P.Simulator(c, 1e-3, gates).transient, 1e-3, nsamp=4)
    c = P.Circuit()
    c.I('I', '0', 'a', 1.0)
    c.SW('S', 'a', '0', 0.0, INF, 'g')
    refused(P, P.Simulator(c, 1e-3, {'g': [(0.0, 0.5e-3)]}).transient, 1e-3, nsamp=4)


@case('refusal/event_density')
def event_density(P):
    """more events per period, more events per run and faster clock edges than allowed"""
    c = P.Circuit()
    c.V('V', 'a', '0', 1.0)
    c.R('R', 'a', '0', 1.0)
    c.Clock('ck', 1e-9)
    refused(P, P.Simulator(c, 1e-3, {}).transient, 1e-3, nsamp=4)
    for name in ('max_events_period', 'max_events'):
        c = P.Circuit()
        c.V('V', 'a', '0', P.Sine(1.0, 1e5))
        c.D('D', 'a', 'o', 0.1, 1.0, 1e6)
        c.R('R', 'o', '0', 100.0)
        sim = P.Simulator(c, 1e-3, {})
        setattr(sim, name, 50)
        refused(P, sim.transient, 1e-3, nsamp=4)
        if name == 'max_events_period':
            refused(P, sim.steady_state)


@case('refusal/arguments')
def arguments(P):
    """arguments that name nothing, contradict each other or lie outside their range"""
    ckt, T = _light_multiplier(P)
    sim = P.Simulator(ckt, T, P.halfbridge(T, dead=0.2e-6), steps=100)
    for kw in (dict(x0=[1.0]), dict(x0={'nothing': 1.0}), dict(suppress0=['nothing']), dict(gv0={'nothing': 1}),
               dict(pending0=[(1e-6, 'nothing', 1)])):
        refused(P, sim.transient, T, nsamp=4, **kw)
    for kw in (dict(nper=0), dict(nper=2, symmetry=True), dict(orbit='best'), dict(route='shortest'),
               dict(symmetry=True)):
        refused(P, sim.steady_state, **kw)
    refused(P, sim.steady_state_autonomous, 'nothing')
