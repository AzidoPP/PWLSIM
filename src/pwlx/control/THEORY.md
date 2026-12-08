# Control transfer functions

## Voltages, input loading and frequency units

A signal is a native linear combination of node voltages and branch voltages or currents.
It can feed a trigger, a result measurement or a phasor measurement. A coefficient on
`"1"` is a DC offset and has zero phasor. A voltage difference is positive at the first node.
A port current is positive entering the first node. Frequencies in the API are Hz,
$s=j2\pi f$, and time is in seconds.

The algebraic error-amplifier and feed-forward readouts draw zero input current. The
single-pole amplifier has $H=A_0/(1+sRC)$ with $R C=|A_0|/(2\pi\,\mathrm{GBW})$.
Its measuring branch draws $Y=sC/(1+sRC)$. A divider has open-circuit gain
$R_b/(R_t+R_b)$ and Thevenin resistance $R_t\parallel R_b$.
For a shunt $R_s$ in parallel with a series $R_f,C$ branch, KCL gives
$V_C/I=R_s/[1+s(R_s+R_f)C]$. The shunt filter pole therefore includes $R_s$.

## Compensator synthesis

Give the error polarity at the input terminals. The transfer magnitude convention for an
inverting error amplifier with passive input and feedback networks is $Z_f/Z_{in}$.
The feedback network is a series $R_2,C_1$ branch in parallel with $C_2$.
The input network is $R_1$ in parallel with series $R_3,C_3$. With just $R_1,C_1$
this gives type I. The feedback lead and high-frequency capacitor give type II.
Both lead networks give type III. Break frequencies below are angular frequencies.

$$
K_i=\frac{1}{R_1(C_1+C_2)},\quad
\omega_{z1}=\frac{1}{R_2 C_1},\quad
\omega_{p1}=\frac{C_1+C_2}{R_2 C_1 C_2},\quad
\omega_{z2}=\frac{1}{(R_1+R_3)C_3},\quad
\omega_{p2}=\frac{1}{R_3 C_3}.
$$

For arbitrary real poles and zeros, set $P_z=\prod(1+s/\omega_z)$ and
$P_p=\prod(1+s/\omega_p)$. Write $P_z-P_p=b s+c s^2$.
The exact response is

$$
H(s)=K_i\frac{P_z}{s P_p}=\frac{K_i}{s}+K_i\frac{b+c s}{P_p}.
$$

An inductor across the error port supplies $L i=\int e\,dt$ with a selectable integration
constant. It also draws $i$ from that port and can conduct DC. An independent integral
readout in volt-seconds can be supplied instead. In particular, a periodic shunt inductor
across the reference and converter output itself enforces zero mean error. Using it there
would invalidate a claim that PWM feedback regulates the output.

One finite pole needs an RC branch. With two pole time constants $t_1,t_2$, choose a
series RLC branch with $R C=t_1+t_2$ and $L C=t_1t_2$. Capacitor voltage divided by
input voltage is $1/P_p$, resistor voltage divided by input voltage is
$sRC/P_p$. Their weighted sum realizes the finite-pole term, including repeated
poles. The branch is open at DC. The step checks invert $H(s)/s$ by residues; the
repeated-pole case uses the coefficient of $t\exp(-t/t_1)$.

## Carriers

A charging bank rises at $I/C$ over half a clock. For the next quarter clock its
return source sinks three times the charging current, giving a net slope $-2I/C$.
An ideal diode holds the storage voltage at zero for the last quarter. The second
bank is displaced by half a clock. Selecting the two active strokes with appropriately
oriented bias sources gives a linear sawtooth or triangle. The output is intended
for a high-impedance comparator. Both banks have a fixed zero interval in every cycle,
so the driven periodic problem has a defined carrier offset.

For a unit rising sawtooth with zero phase the nonzero complex coefficients are
$j/(2\pi k)$. For the unit triangle that peaks at half a period they are
$[(-1)^k-1]/(\pi k)^2$. A phase delay multiplies either by
$\exp(-j2\pi k\,t_\mathrm{phase}/T)$. The tests compare six complex harmonics in
addition to the sampled voltages, mean and frozen-bank AC transimpedance.

## Clocked current control

Let $m_1$ be the rising current slope and $m_2$ the magnitude of the falling
slope in A/s. During the on interval a peak controller trips on $i+m_a t=I_c$.
Starting from valley $i_0$ gives $d=(I_c-i_0)/[(m_1+m_a)T]$. The next valley is
$i_0-m_2T+(m_1+m_2)dT$, so its small-signal multiplier is
$(m_a-m_2)/(m_1+m_a)$. Volt-seconds give $D=m_2/(m_1+m_2)$. With no artificial
ramp the multiplier reaches −1 at half duty. Stability at higher duty requires
$m_a>(m_2-m_1)/2$. A valley controller clocks the off interval and trips on
$i-m_a t=I_c$. Its peak-map multiplier is $(m_a-m_1)/(m_2+m_a)$.

At $D=2/3$ the test selects $I_c=0.7 m_1 T$. One long pulse starting near zero
current leaves a positive next valley. The following pulse is shorter and reaches
discontinuous conduction. Both leakage resistors enter the all-off equilibrium,
with settling time $L(1/R_\mathrm{sw,off}+1/R_\mathrm{d,off})$. The measured
two-clock orbit and the slope-stabilized single-clock orbit are distinct solves.

## Voltage-mode buck and perturbations

The synchronous leg holds its switching node at either zero or the line voltage.
The flux of the power inductor and a separate winding connected between the reference
and this stiff switching node give

$$
\eta=L i_L+L_a i_a,\qquad
\dot\eta=(v_\mathrm{sw}-v_o)+(v_\mathrm{ref}-v_\mathrm{sw})
         =v_\mathrm{ref}-v_o .
$$

The auxiliary winding has no terminal at the load. The type-III sensing branch is
the physical series RLC across the error port, with current $i_f$ entering the output.
For the reference calculation the coordinates are
$(i_L,v_o,R_f i_f,v_{Cf},K_i\eta)$. During each switch interval the equations are

$$
L\dot i_L=uV_\mathrm{in}-v_o,\quad
C_o\dot v_o=i_L-v_o/R+i_f-I_\mathrm{step},\quad
L_f\dot i_f=v_\mathrm{ref}-v_o-R_f i_f-v_{Cf},\quad
C_f\dot v_{Cf}=i_f .
$$

At a periodic orbit, integral balance fixes the mean voltage and winding volt-seconds
fix $D=v_\mathrm{ref}/V_\mathrm{in}$. The first four states close under the two affine
matrix exponentials. The ramp intersection fixes the integration constant. This gives
the reference orbit without iterating duty or simulating startup.

For the guard $h=c^Tx+b-t/T$, its pre-edge derivative is $c^T f_\mathrm{on}-1/T$.
The transition matrix of the clocked map is

$$
J=e^{A(T-t_s)}
\left[I-\frac{(f_\mathrm{on}-f_\mathrm{off})c^T}{c^T f_\mathrm{on}-1/T}\right]
e^{A t_s}.
$$

The input derivative propagates a source or load perturbation up to $t_s$, through
the same middle factor, and through the rest of the clock. The step tests use
$\delta x_{n+1}=J\delta x_n+B\delta p$. Output samples are taken at the clock origin.
Settling is the first cycle after the last departure from a band of 2% of peak
deviation around the final sampled voltage. The exact nonlinear reference locates
each actual crossing by scalar root finding and advances with two matrix exponentials.
