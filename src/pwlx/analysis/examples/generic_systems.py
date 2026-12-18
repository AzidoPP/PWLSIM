"""Non-converter PWL systems through the netlist front end."""

from pwlx.netlist import elaborate, parse, simulate


def active_filter():
    deck = """V1 in 0 DC 1
Eamp amp 0 in 0 10
R1 amp out 1k
C1 out 0 1u
.tran 5m
"""
    return simulate(elaborate(parse(deck)), precision="required")


def diode_clipper():
    deck = """V1 in 0 DC 3
R1 in out 2
.model clamp d(vf=.5 ron=.5 roff=1k)
D1 out 0 clamp
.tran 1m
"""
    return simulate(elaborate(parse(deck)), precision="required")


def class_d_filter():
    deck = """V1 in 0 8
S1 in out g m
R1 out 0 3
.model m sw ron=1 roff=9
.period 1m
.pwl_gates g (.75m 1.25m)
.tran 2m
"""
    return simulate(elaborate(parse(deck)), precision="required")


def main():
    active = active_filter()
    clip = diode_clipper()
    class_d = class_d_filter()
    print("active filter", active.value("v(out)", "end"))
    print("diode clipper", clip.value("v(out)", "end"))
    print("class-D output", class_d.value("v(out)", "end"))


if __name__ == "__main__":
    main()
