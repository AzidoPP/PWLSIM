# Interchange with a device library

A library producer can deliver UTF-8 text containing named `.model` and `.subckt` definitions. A consumer selects a section with `.lib "relative/path.lib" section`, or reads an unsectioned file with `.include "relative/path.inc"`. The filename belongs to the caller.

An X card whose subcircuit name is not defined in the deck but is a registered device of `pwlx.devices.library` (`diode`, `zener`, `igbt`, `npn`, `opamp`, `tl431`, ...) expands to that device's canonical network for the instance's parameter values, e.g. `Xq1 c b e npn bf=50 vbe=.7 vbc=.5`. Instance parameters are evaluated in the caller's scope; unknown and missing parameters are elaboration errors. The device list, pins and parameters are in [the device library](../devices/README.md#registered-devices).

A library section owns its explicit model parameters. Declare every required `ron`, `roff` and diode `vf` in SI units. Optional `tau` models recovery charge. A junction capacitance uses a parallel C or oriented CQ. Expose instance-specific parameters as subcircuit defaults to keep unrelated user parameters out of the model law. Pin order defines voltage and current orientation. Corner names such as `typ` and `hot` are application-chosen section names.

```spice
.lib typ
.model contact SW(ron=.25 roff=1meg)
.subckt junction a k params: area=1
.model forward D(vf=.6 ron={.2/area} roff={1meg/area})
Ddie a k forward
Cj a k {2n*area}
.ends junction
.endl typ
```

```spice
.lib "parts/device.lib" typ
V1 bus 0 3
S1 bus a enable contact
Xj a 0 junction area=2
.pwl_gates enable 1
.tran 1u
```

For area 2 the flattened diode on resistance is 0.1 Ω and its shunt capacitance is 4 nF. `xj:ddie.i` is the current into the positive junction pin through the diode alone. `xj:cj.i` is its displacement current. Duplicate global names, missing sections and recursive includes carry source diagnostics. A file can hold several alternative sections with the same model names. Include one corner per deck or give the models distinct public names.

The checked-in library fixture and consumer exercise this contract. [Model library](../../../tests/netlist/libraries/device.lib) · [Consumer test](../../../tests/netlist/test_device_library.py)
