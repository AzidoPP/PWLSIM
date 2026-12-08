import math

import pwlx.netlist as N


def test_import_writer_transient_round_trip():
    source = "V1 in 0 PWL(0 0 1m 5)\nR1 in out 1k\nC1 out 0 1u\n.tran 2m\n"
    original = N.elaborate(N.parse(source))
    imported = N.read_simplis(N.write_simplis(original))
    assert imported.analysis.kind == "tran"
    assert imported.analysis.values == (2e-3,)
    assert [(d.kind, d.nodes) for d in imported.elements] == [
        ("r", ("in", "out")), ("c", ("out", "0")), ("v", ("in", "0"))
    ]
    assert imported.elements[-1].form == "pwl"


def test_import_pop_and_voltage_switch():
    source = (
        "Vg g 0 PULSE(0 1 0 0 0 .0005 .001)\n"
        "S1 in out g 0 sw\nV1 in 0 5\nR1 out 0 10\n"
        ".model sw SW(RON=1 ROFF=1meg VT=0.5 VH=0.1)\n"
        ".period .001\n.steady\n"
    )
    imported = N.read_simplis(N.write_simplis(N.elaborate(N.parse(source))))
    assert imported.analysis.kind == "steady"
    assert imported.period == 1e-3
    switch = next(d for d in imported.elements if d.name == "s1")
    assert switch.form == "voltage"
    assert dict(switch.params)["ron"] == 1


def test_import_sim_number_suffixes():
    imported = N.read_simplis("V1 n 0 DC 1k\nR1 n 0 2meg\n.TRAN 10u 1u\n.END\n")
    assert abs(imported.analysis.values[0] - 10e-6) < 1e-18
    resistor = next(d for d in imported.elements if d.kind == "r")
    assert resistor.values == (2000000.0,)


def test_import_ac_source_and_sweep():
    imported = N.read_simplis("V1 n 0 AC 1 0\nR1 n 0 1k\n.AC LIN 2 1 100\n.END\n")
    source = next(d for d in imported.elements if d.kind == "v")
    assert source.ac == (1.0, 0.0)
    assert imported.analysis.mode == "lin"
    assert imported.analysis.values[0] == 3.0


def test_import_rectifying_vpwlr_keeps_both_affine_branches():
    # i = 1 + v below 1 V, i = 2 + 4 (v - 1) above it.
    deck = """V1 1 0 PWL NSEG=1 X0=0 Y0=0 X1=2 Y1=2
!R$D 1 2 law IC=1
.MODEL law VPWLR NSEG=2 X0=0 Y0=1 X1=1 Y1=2 X2=2 Y2=6
Rload 2 0 .1
.TRAN 2 0
.END
"""
    result = N.simulate(N.read_simplis(deck, strict=True), nsamp=25)
    assert math.isclose(result.value("v(2)", "start"), 1.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(result.value("v(2)", "end"), 6.0 / 14.0, abs_tol=1e-12)


def test_import_cos_phase_delay_sets_initial_phase():
    deck = ("V1 out 0 COS VOFFSET=1 APEAK=2 FREQ=1k PDELAY=120 "
            "OFF_UNTIL_DELAY=NO DAMP_COEF=0\nR1 out 0 100\n.TRAN 1m 0\n.END\n")
    result = N.simulate(N.read_simplis(deck, strict=True), nsamp=21)
    assert abs(result.value("v(out)", "start")) < 2e-14
    assert math.isclose(result.rms("v(out)"), math.sqrt(3.0), rel_tol=1e-12)


TESTS = [test_import_writer_transient_round_trip,
         test_import_pop_and_voltage_switch,
         test_import_sim_number_suffixes,
         test_import_ac_source_and_sweep,
         test_import_rectifying_vpwlr_keeps_both_affine_branches,
         test_import_cos_phase_delay_sets_initial_phase]
