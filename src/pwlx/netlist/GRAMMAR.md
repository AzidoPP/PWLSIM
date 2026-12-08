# Netlist language

Files use UTF-8, optionally with a BOM. Each logical line contains one card. Blank lines and lines whose first nonblank character is `*` are comments. Outside double quotes, `;` and `$` start a comment. A leading `+` continues the preceding card. Columns count characters from one on the physical line, including on continuations.

Unquoted names use ASCII letters, digits, underscores, dots and colons and fold to lowercase. Double-quoted names preserve case and accept JSON string escapes. Use quotes for paths containing spaces or punctuation. Node `0` or `gnd` in any case denotes the common reference. The first card is meaningful. Use `.title "text"` for a title. `.end` is optional and terminates the file.

## Values

A numeric field is a signed decimal number, a parameter name, or an expression enclosed in braces. Numbers accept a decimal point, a signed base-ten exponent and one optional engineering suffix. There is no implicit unit conversion.

| Suffix, case insensitive | f | p | n | u | m | k | meg | g | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Multiplier | 1e-15 | 1e-12 | 1e-9 | 1e-6 | 1e-3 | 1e3 | 1e6 | 1e9 | 1e12 |

`1M` means 0.001. Write `1meg` for one million. Unit tails such as `10kOhm` are errors. Physical units are V, A, Ω, F, H, s, Hz and C. The constant `pi` is available. `inf` is also available where a resistance may be infinite.

Expressions have parentheses, unary signs, addition, subtraction, multiplication, division and right-associative powers (`^` or `**`). Powers bind tighter than unary signs. Functions are `abs`, `sqrt`, `exp`, `ln`, `log` (natural log), `log10`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `floor`, `ceil`, `min`, `max` and `pow`. Arguments use commas. Trigonometric arguments are radians. Function, arithmetic and parameter errors carry the position of the offending token.

## Circuit cards

Expression nesting, parameter-dependency chains, subcircuit nesting and file/section include nesting each have a depth limit of 64. A file may include a different section of itself. Selecting the same file and section again on the active include chain is a cycle.

The first character of an element name selects its kind. `p n` are the positive and negative terminals. Positive current flows through the element from p to n. Optional fields appear in square brackets below.

```text
Rname p n resistance
Lname p n inductance [IC=current]
Cname p n capacitance [IC=voltage]
Kname Lfirst Lsecond coefficient
Vname p n [DC] value [AC magnitude [phase]]
Iname p n [DC] value [AC magnitude [phase]]
Vname p n PULSE(low high delay rise fall width period) [AC magnitude [phase]]
Vname p n PWL(time value time value ...) [AC magnitude [phase]]
Vname p n SIN(offset amplitude frequency [delay [damping [phase]]]) [AC magnitude [phase]]
Vname p n PWL(time value time value ...) [R=repeatTime] [TD=delay] [AC magnitude [phase]]
Vname p n EXP(v1 v2 riseDelay riseTau fallDelay fallTau) [AC magnitude [phase]]
Vname p n SFFM(offset amplitude carrierFrequency modulationIndex signalFrequency [delay [signalPhase [carrierPhase]]])
Vname p n AM(offset carrierAmplitude modulationAmplitude modulationFrequency carrierFrequency [delay [modulationPhase [carrierPhase]]])
Sname p n gate switchModel
Sname p n controlPlus controlMinus switchModel
Wname p n senseVoltageSource currentSwitchModel
Dname anode cathode diodeModel [IC=charge]
Ename p n controlPlus controlMinus voltageGain
Gname p n controlPlus controlMinus transconductance
Fname p n senseVoltageSource currentGain
Hname p n senseVoltageSource transresistance
Ename p n POLY(k) c1Plus c1Minus ... ckPlus ckMinus p0 p1 ... pk
Fname p n POLY(k) sense1 ... sensek p0 p1 ... pk
Ename p n VALUE={linear expression of V(node[,node]), I(senseVoltageSource) and parameters}
Ename p n LAPLACE controlPlus controlMinus (numerator) (denominator)
Fname p n LAPLACE senseVoltageSource (numerator) (denominator)
Ename p n INTEG controlPlus controlMinus gain [IC=output] [LO=lower] [HI=upper]
Fname p n INTEG senseVoltageSource gain [IC=output] [LO=lower] [HI=upper]
Ename p n SLEW controlPlus controlMinus rise fall [IC=output]
Fname p n SLEW senseVoltageSource rise fall [IC=output]
Xname actualPins... subcktName [PARAMS:] [key=value ...]
```

A cards are the core discrete layer: clocks, comparators, the logic network, logic sources and sampled blocks. The
card writes the bit named by the card (a COUNTER writes `name.b0` (LSB) ..); bits read by a card are gates of the
schedule, of sensed switches or bits of other cards. Fields come in the order nodes, bits, element, values, groups,
then `KEY=value` parameters.

```text
Aname CLOCK period [offset [duty]]
Aname COMP inp inn [VT=v] [VH=v] [INIT=0|1] [DELAY=s]
Aname ICOMP element [IT=i] [IH=i] [INIT=0|1] [DELAY=s]
Aname AND|OR|NAND|NOR|XOR|XNOR bit bit ... [DELAY=s] [INERTIAL=0|1]
Aname NOT|BUF bit [DELAY=s] [INERTIAL=0|1]
Aname MUX select in0 in1 [DELAY=s] [INERTIAL=0|1]
Aname LATCH set reset [DOMINANT=0|1] [INIT=0|1] [DELAY=s]
Aname DFF clk d [set reset]            JKFF clk j k [set reset]
Aname TFF clk t [set reset]            SRFF clk s r [set reset]       [EDGE=1|2|3] [INIT=0|1] [DELAY=s]
Aname COUNTER clk nbits [MODULUS=m] [DOWN=0|1] [EDGE=1|2|3] [INIT=k]
Aname ONESHOT trigger width [EDGE=1|2|3] [RETRIGGER=0|1]
Aname LSRC p n bit vol voh [ROUT=r]
Aname ZOH inp inn out clk [EDGE=] [DELAY=s] [Y0=v]
Aname DTF inp inn out clk (numerator) (denominator) [EDGE=] [DELAY=s] [Y0=v]
Aname QUANT inp inn out clk step [LO=v] [HI=v] [OFFSET=v] [FLOOR=0|1] [EDGE=] [DELAY=s] [Y0=v]
Aname ADC inp inn out clk nbits lo hi [CODE=0|1] [EDGE=] [DELAY=s]
Aname PID inp inn out clk ts kp ki kd [LO=v] [HI=v] [AW=0|1|2] [KT=k] [FORM=0|1|2] [EDGE=] [DELAY=s] [Y0=v] [I0=v]
Aname RESET clk element [VALUE=v] [STATE=k] [EDGE=1|2|3]
```

COMP is 1 after v(inp, inn) rises through VT + VH and 0 after it falls through VT − VH; ICOMP compares the current
of any element. Gates with DELAY reproduce every change after the delay (transport), with INERTIAL=1 a change that
reverts before it is due is absorbed. LATCH levels: set, reset, both → the DOMINANT input (1 = set, default reset),
neither → hold. Flip-flops read their data at the left limit of the clock edge (EDGE 1 rise, 2 fall, 3 both); set and
reset are asynchronous levels, reset first. LSRC is v(p, n) = voh or vol behind ROUT. A sampled block samples
v(inp, inn) at the active edges of clk and drives out (against ground) with its output register; DTF coefficients are
in descending powers of z; ADC codes floor((v − lo) / q) with q = (hi − lo) / 2^nbits (CODE=0: the value lo + q k);
PID: AW 0 none / 1 clamp / 2 track, FORM 0 backward / 1 forward / 2 Tustin integrator. RESET sets state STATE (default 0) of the LAPLACE / INTEG / SLEW block of an E / F / G / H card to VALUE (default 0) at each active edge of clk; the states of a LAPLACE block are those of its frequency-scaled controllable canonical form (`pwlsim.netlist.tf_realisation`), an edge at t = 0 sets the state at the start. DELAY of a sampled block
writes its output that long after the sampling edge. A zero-delay loop through gates, latches or clock / set / reset
inputs is refused. The tool writers give every A card its ngspice, SIMPLIS and PLECS form or refuse it with the reason; the forms per card are in the module docstrings of `ngspice_discrete.py`, `simplis_discrete.py` and `xval/plecs_discrete.py`.

G and H accept every E and F form: the four letters select a voltage output (E, H) or a current output (F, G, flowing from p through the element to n), the forms select the control. POLY takes a constant and the first-order coefficients; higher-order coefficients must be zero (a product of signals is not piecewise linear). VALUE accepts sums, differences, products with a constant factor, divisions by a constant and functions of constants. LAPLACE gives a proper rational transfer function, coefficients in descending powers of s (the PLECS and ngspice s_xfer order), starting from rest. INTEG is gain times the integral of the control, starting at IC; with LO and / or HI it is the clamped integrator (`Circuit.Integrator(lower, upper)`): held at a limit while the control pushes into it, released when the control reverses (no windup). SLEW is the rate limiter (`Circuit.RateLimiter`): the output follows the control with −fall ≤ slope ≤ rise, starting at IC. Both are core mode blocks (`pwlsim.segments`): PLECS writes them as its Integrator with limits and Rate Limiter, ngspice and SIMPLIS as a relaxed state (forms in `ngspice.py` / `simplis.py`); `.ac` has no small-signal law for them and the writers refuse an AC deck with one and a RESET of one. A sensed current of F, H, POLY or I() must belong to a voltage source, E or H.

Current sources accept the same waveforms as voltage sources. Waveform arguments may be separated by spaces or commas. PULSE width excludes rise and fall times. PWL times increase strictly, interpolation is linear and endpoint values are held outside the table. SIN uses degrees for phase, inverse seconds for damping and Hz for frequency. Before delay it holds the initial phase value. AC magnitude and phase specify a peak phasor in degrees. A source with just `AC magnitude` has zero DC bias.

PWL `R=` is one of the time points before the last: the table from there to its end repeats forever, jumping back to the value at R; `TD=` moves the whole table, which holds its first value before. EXP is the SPICE law: V1 until the rise delay, an exponential approach to V2 with the rise time constant, from the fall delay the term (V1 − V2)(1 − e^(−(t − fallDelay)/fallTau)) is added while the rise keeps running (ngspice 46 manual 4.1.3). SFFM is offset + amplitude sin(2π carrierFrequency t' + modulationIndex sin(2π signalFrequency t' + signalPhase) + carrierPhase) and AM is offset + (carrierAmplitude + modulationAmplitude sin(2π modulationFrequency t' + modulationPhase)) sin(2π carrierFrequency t' + carrierPhase), t' = t − delay, phases in degrees; both hold their offset before the delay. SFFM uses the classic SPICE argument order that ngspice 46 runs (carrier frequency third). It is not an exponential polynomial: the engine tabulates it with cubic Hermite pieces at a stated relative error of 1e-10 and reports the achieved sampled error in the result's `info["tabulation"]`. All other laws are exact.

In a periodic steady state a periodic source (PULSE, undamped SIN, PWL with R=, AM, SFFM with a rational frequency ratio) is its established repeating waveform: the delay only fixes its phase. The orbit spans the common period of `.period` and every source period (ratios p/q with q ≤ 10⁴ to 1e-12); incommensurate periods are refused. An aperiodic source (PWL without R=, EXP, damped SIN) is refused unless the analysis is `.steady HOLD`, which holds it at its value at t = 0 for the whole orbit, as SIMPLIS POP does.

K uses the first terminal of each inductor as its dot. Mutual inductance is `k sqrt(L1 L2)`. Pair cards sharing a winding form one group with a positive-definite inductance matrix. Unspecified mutual entries are zero.

```text
.model m SW (ron=value roff=value [vt=value vh=value init=value])
.model m CSW (ron=value roff=value [it=value ih=value init=value])
.model m D (vf=value ron=value roff=value [tau=value])
.subckt name formalPins... [PARAMS:] [param=default ...]
  cards...
.ends [name]
.param key=expression [other=expression ...]
.include "relative/path.cir"
.lib "relative/path.lib" section
.lib section
  cards...
.endl [section]
.ic V(node)=value [I(inductor)=value ...]
```

Model parentheses are optional. SW and CSW compare the signed sensed voltage or current with the centre threshold (default zero) plus or minus the hysteresis half-width (default zero). `init` is a binary initial gate value. The gate form of S takes its state from a schedule. D is a two-line resistive diode with optional charge recovery. Unlisted model parameters are errors.

Subcircuit definitions are file-level and may precede or follow instances. An X card naming a registered device (`pwlx.devices.library`, e.g. `Xq c b e npn bf=50 vbe=.7 vbc=.5`) that the deck does not define as a subcircuit expands to the device's network; its parameters are `key=value` fields. Instance overrides are evaluated in the caller. Defaults and local parameters may refer to one another and to enclosing parameters. A model captures the scope of its declaration. Instance names prefix internal nodes, branch names and local gates, separated by `:`. Formal pins and ground retain their connections. Recursion, duplicate definitions and ambiguous flat names are errors. Includes resolve against the file containing the directive. Named library sections are selected explicitly.

An initial node voltage contributes the difference of terminal potentials to each incident capacitor. An unspecified terminal starts at zero for this calculation. `I(inductor)` sets its initial branch current. `VC(capacitor)` and `Q(diode)` address a capacitor voltage or recovery charge directly. An element IC and a directive setting the same state conflict.

## Engine analyses

```text
.period seconds
.pwl_gates gate 0|1
.pwl_gates gate (on off) [(on off) ...]
.tran stop
.steady [HOLD]
.ac LIST frequency...
.ac LIN count start stop
.ac DEC pointsPerDecade start stop
.step PARAM name LIST value...
.step PARAM name LIN count first last
.step PARAM name LOG count first last
.measure name AVG|RMS|PEAK V(node)
.measure name CROSS|PERIOD V(node) level RISE|FALL [occurrence]
.measure name EFFICIENCY outputElement supplyingElement
```

Use one analysis per deck. A period is in seconds. Gate intervals are high at their start and low at their end, repeat modulo the period, and may wrap by extending past its end. A constant gate needs no intervals. A transient with no clock uses its stop time as the reference period. Steady state requires a period. AC computes the linear, fixed-configuration phasor response. Numeric step grids include both endpoints. LOG steps are geometrically spaced. The first step is the outermost loop. Each operating point re-evaluates the circuit, schedule and analysis with its own parameters.

Signals may also be `V(p,n)`, `I(element)` and `VC(element)` (branch voltage). PEAK is the largest signed value. CROSS returns the time in seconds of the selected directed crossing. PERIOD is the time between successive crossings of that direction. EFFICIENCY is absorbed output power divided by delivered source power, as a fraction. Measures use the entire recorded time span.

## Canonical representation

`.element kind "exact name" ...` explicitly separates the engine name from its type. It accepts the two-terminal forms above and three native forms. `CQ p n (v q ...) [IC=voltage]` gives a piecewise-linear charge curve. `XF (p n turns) (p n turns) ...` gives oriented ideal windings. `K (Lname ...) (matrixEntries...)` gives the full row-major inductance matrix in H. These forms preserve the names, ordering, mutual values and initial conditions of Python-built circuits.

## Diagnostics

Syntax, elaboration, topology and export failures derive from `NetlistError`. Source diagnostics contain file, line and column. Unrecognised devices, model families, dot cards, arbitrary behavioral expressions, simulator control scripts and encrypted libraries are outside the language. A structural circuit error names the branches or nodes involved. The preflight checks ideal contacts in each reachable scheduled configuration. It groups simultaneous edges using the engine's tolerance of 1e-12 periods. A transient only checks configurations reached before its stop time. State-dependent device changes and transformer-mediated rank conditions are resolved by the numerical engine. Capacitor loops and inductor cut-sets can carry valid state constraints and are left to the engine's index reduction.
