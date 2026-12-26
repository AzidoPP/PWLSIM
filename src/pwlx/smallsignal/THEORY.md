# Periodic small-signal equations

## Return maps

For a driven periodic orbit \(x_\star\), let \(F(x,p)\) advance the system one clock
period with input \(p\) held. The first variation is
\(\delta x_{k+1}=A\delta x_k+B\delta p_k\), where \(A=F_x(x_\star,p)\) and
\(B=F_p(x_\star,p)\). Initial electrical coordinates and outstanding gate-action times
are held fixed when differentiating with respect to \(p\). A sample at the next clock
moves when the perturbed period changes. An output evaluated at the initial right limit
has transfer \(D+C(zI-A)^{-1}B\).

The moduli of the eigenvalues of \(A\) govern perturbations from cycle to cycle. For
an autonomous orbit a Poincaré section removes motion along the orbit. If \(Q\) spans
the tangent to the section and \(J\) is the projected return derivative, the transverse
matrix is \(Q^\mathsf{T}JQ\). Time translation adds one neutral multiplier to the full
spectrum. Pending gate actions contribute their relative firing times as coordinates.

For a fold, continuing the periodic solution as a function of a scalar parameter can
fail on the side without an orbit. The local corrector solves \(F(x,p)-x=0\),
\((F_x-I)v=0\), and \(v_\mathrm{seed}^\mathsf{T}v=1\) in scaled coordinates.
For unit left null vector \(l\), a simple fold has nonzero \(l^\mathsf{T}F_p\) and
\(l^\mathsf{T}F_{xx}[v,v]\). The latter uses a two-sided directional derivative of
the exact map Jacobian. An isolated +1 crossing alone does not certify these conditions.

## Sinusoidal inputs and sidebands

Use peak phasors with time dependence \(e^{st}\), \(s=j2\pi f\). For each constant
configuration, let \(\dot\xi=A_i\xi+B_i u\) and \(\delta y=C_i\xi+D_i u\).
The nominal vector fields just before and after an event are \(f^-,f^+\).
An isolated crossing \(g(x,u,t)=0\) moves by

\[
  \delta\tau=-\frac{g_x\xi^-+g_u u}{g_x f^-+g_t},\qquad
  \xi^+=\xi^-+(f^- - f^+)\delta\tau .
\]

A prescribed timing input supplies \(\delta\tau\) directly. A moving boundary contributes
an output impulse of area \((y^- - y^+)\delta\tau\). This term is needed even for a
stateless switch-node voltage. A new ideal constraint projects the state derivative onto
its tangent space. A grazing event has no finite first-order event-time formula.

For an ideal loop or cut-set \(C_x x+C_u u=0\), a varying source also drives the
free algebraic currents or voltages. If \(V_n\) spans the MNA null space and \(D_x\)
maps algebraic variables to state velocities, solve
\(C_xD_xV_n a=-C_u\) column by column. The storage lift is \(L=D_x V_n a\), and
the algebraic readout contributes \(E\dot u\). For a common lift across the orbit,
\(q=\delta x-Lu\) obeys \(\dot q=Aq+(B+AL)u\), with regular output
\(Cq+(D+CL)u+E\dot u\). Guard rows can also sense \(E\dot u\). A smooth tone
multiplies those rate terms by \(s\). A clock-held source contributes
\(E(1-z^{-1})/T\) to each image when updated immediately after the clock.
Projection at the strobe removes the redundant storage coordinate from the return.

In the periodic envelope \(q=e^{-st}\xi\) the interval equation becomes
\(\dot q=(A_i-sI)q+B_i\) for a unit input. Composing the affine propagators and jumps
gives \(q(T)=Mq(0)+b\). A bounded periodic solution satisfies \((I-M)q(0)=b\).
For \(\Omega=2\pi/T\), \(H_k(f)\) is the Fourier coefficient at \(k\Omega\) of
\(C_iq+D_i\), including the event impulses. The physical output frequency is
\(f+k/T\). Block matrix exponentials integrate each weighted output, including zero
frequency and singular state matrices. A real cosine also has the conjugate input
at \(-f\). When both produce the same output frequency their complex amplitudes add.

Slow modes require the small increment \(\Delta=\Phi-I\). The upper-right block of
\(\exp\bigl(\begin{smallmatrix}At&At\\0&0\end{smallmatrix}\bigr)\) gives
\(e^{At}-I\) directly. Products accumulate \(\Delta_2+\Phi_2\Delta_1\) as well as
\(\Phi_2\Phi_1\). Near the unit multiplier the resolvent is formed as
\((z-1)I-\Delta\). This retains a mode with \(T/RC=10^{-16}\) even when its diagonal
multiplier alone carries insufficient significant digits.

When \(z\) equals a semisimple Floquet multiplier, a pole of the clocked state
resolvent can be removable in the continuous forcing. Let \(U\) span the left null
space of \(zI-\Phi\). First require \(U^H b(z)=0\). Differentiating the closure
then requires \(U^H x=U^H\,db/dz\), fixing the resonant component. A Fréchet
derivative of each interval exponential evaluates \(db/dz\). A capacitor integrator
driven at the switching frequency has finite impedance \(1/(sC)\). At DC the same
current produces secular charging. The model diagnoses actual driven
poles and defective resonances.

For weak terms in the output spectrum, the optional state-balance reconstruction
uses reference matrices \(A_*,C_*\) of the first interval. At output angular
frequency \(s_k\), integrate the state equation to obtain
\((s_kI-A_*)X_k=[(A_i-A_*)q+B_i]_k+\sum_i[\delta q_i]_k/T\).
The same residual includes the nominal-flow forcing for frequency modulation.
The output is \(C_*X_k+[(C_i-C_*)q+D_i]_k\) plus output impulses and the
physical-clock correction. Brackets denote the appropriately weighted integral
or boundary phasor. This avoids subtracting a strong state waveform when the
desired component is already small in the forcing. The direct integral remains
available at a singular reference operator.

A frequency input \(u=\delta f_s\) changes the clock phase continuously. In seconds,
the clock displacement satisfies \(\dot w=u/f_s\). Write the physical state as
\(x_0(t+w)+\xi\). The clock-aligned variation has interval forcing
\(-\dot x_0(t)u/f_s\), with \(\dot x_0(t_a+t)=e^{A_i t}\dot x_0(t_a)\).
In physical time the output also contains \(\dot y_0 w\), including its boundary
impulses. Its mean over a carrier cycle is zero. Nonzero carrier harmonics have a
phase term proportional to \(1/s\). A DC frequency change produces stationary
baseband gain and a drifting carrier phase.

A held tone has sequence \(u_k=z^k\), \(z=e^{sT}\). Solve the held map for its
clock sample, propagate **constant** input within the interval, and integrate the
output against \(e^{-(s+jk\Omega)t}\). For a fractional held clock-rate change
\(\alpha\), clock displacement within the cycle is
\(\alpha[T/(z-1)+t]\). Integration by parts transfers the nominal waveform derivative,
including its jumps, onto that known displacement times the analyser exponential.
The resulting weighting is
\([s_kT/(z-1)-1+s_kt]e^{-s_kt}\), \(s_k=s+jk\Omega\).

For real peak input \(U\) the output at \(f+k/T\) has peak phasor \(H_k(f)U\).
If \(m=2fT\) is an integer, the conjugate input also lands there and adds
\(\overline{H_{-m-k}(f)U}\). At zero output frequency divide the combined peak
expression by two to obtain the physical DC mean. At \(f_s/2\) this image can
double or cancel the measured current response depending on injection phase.

A delayed comparator samples the crossing derivative at its firing time and applies
it after a fixed physical delay. Per recurring firing, \(\lfloor d/T\rfloor+1\) time
displacements suffice. The stages advance at each firing and hold their physical
displacements between events. In clock-aligned coordinates each stored displacement
also integrates \(\dot w\). At a sampling clock only actions still pending appear in
the reported held-input model. A pure delay transports a continuous tone by \(e^{-sd}\).

At coincident independent crossings a single combined flow change can give a false
coupling between independent circuits. Compose individual saltations in each admissible
ordering, including the output impulse area accumulated before and after each action.
The derivative is unique if the paths reach the same mode with the same combined
state and readout derivatives. The implementation compares paths at each subset of
applied actions within an electrically coupled group. Eliminating nodes fixed by
ideal sources separates independent circuit islands. Guard readouts, shared gate
targets, mutual windings, transformers and timer memory connect the corresponding
domains. A predicate on ideal supply current conservatively includes the full network.
Coincident complementary gates driven by a common guard and delay
have one event displacement and one pending coordinate.

## Sampled-data loops

A held register \(r\) of a sampled block (state kind 'H') has zero derivative and changes only at the
active edges of its clock bit, where the block computes \(r^+=f(r^-,u)\) from the left limit, with
\(u=cYz^-+c_0\) its sampled inputs, read in the network that stands before the change that clocks it is
answered. Blocks clocked by clock, schedule or delayed bits, themselves or through combinational nodes
without delay, write first; blocks clocked by bits that a comparator or a node with a state changes at the
same instant write after them and read those writes. The first variation of an instant with writes is the reset map \(R\): identity rows
except for the written registers, \(\delta r^+=F_r\delta r^-+F_u c\,\delta z^-\). \(F_r,F_u\) are those of
the block law at the nominal sample: the matrices of a linear block, the rows of the active saturation and
anti-windup branch of a PID, zero for a quantizer. At an instant whose time varies,
\(\delta\tau=g_x\delta z+g_u u\) (a write clocked by a comparator or a delayed bit),

\[
 \delta z^+=R\,\delta z^-+Wu+(Rf^- - f^+)\,\delta\tau ,
\]

with \(f^-\) the flow before the instant and \(f^+\) after the writes, the saltation of a reset map.
\(W\) holds the source columns of \(F_u c\) and a digital injection. Rounds of writes at a fixed instant
compose as \(R_k P\cdots P R_1\), \(P\) the constraint projection of the configuration after the instant.
Generator states are laws of time and carry no variation. Logic bits are integers; what moves is the time
of a comparator crossing, \(\delta\tau=-(g_x\xi+g_u u)/(g_xf^-+g_t)\) with the registers it reads inside
\(g_x\): a digital PWM edge where the carrier meets a held command. A computation delay is a write later in
the orbit (one sample: a register that reads the controller output before the controller writes it; a
fraction of a sample: the write on the delayed clock), so the transport \(e^{-s\Delta}\) is exact.
Clocks whose periods differ from the switching period make the orbit span the common period; its map
composes every write inside it.

Inside one quantization step the derivative of a quantizer is zero. The model keeps that zero gain, which
is exact for input variations smaller than the distance to the nearest decision level; the model reports
the smallest such distance over the writes of the period. An input within rounding of a decision level,
like a PID output on its limit, has a one-sided derivative and is refused. A quantizer inside a loop opens
it: the loop gain through it is zero and the multipliers are those of the open loop (an integrator behind
the ADC gives 1, a family of equilibria inside one step). A quantization limit cycle is an orbit like any
other with the same reading. The describing function of the quantizer, the fundamental gain for a finite
sinusoid that crosses decision levels, belongs to finite amplitudes and is not the small signal.

For an input \(e^{st}\) the register just after its write at \(t_m\) is \(e^{st_m}q(t_m^+)\), \(q\) the
periodic envelope. The component at \(f\) of the register's sample sequence is the mean of \(q(t_m^+)\) over
the writes of one period. With one write per period \(T_s\) it is the z-domain transfer at
\(z=e^{sT_s}\). With \(M\) writes per period the sequence also carries images at \(f+k/T\); the mean is
the component a sequence analyser reads at \(f\).

A digital injection adds \(e[k]\) to each value its register receives, \(x[k]=r[k]+e[k]\) with \(r\) the
value the controller computed. The loop gain at that summing point is \(T(z)=-r/x=e/x-1\), periodic in
\(f\). An analog injection in front of the sampler measures the ratio of continuous phasors at
\(f\) with every other harmonic channel closed. For a sampler at \(t_k\), controller \(C(z)\), hold
\(H_0(s)=(1-e^{-sT})/s\) and plant \(G(s)\), let \(P_k=C(z)G(s_k)H_0(s_k)/T\), \(s_k=s+jk\Omega\).
The z-domain loop gain is \(L(z)=\sum_kP_k\) and the analog probe measures

\[
 T_\mathrm{meas}=\frac{P_0}{1+L-P_0}=\frac{P_0}{1+\sum_{k\ne0}P_k}.
\]

\(L\) contains every image; the analog probe moves the terms \(k\ne0\) to the denominator, so the two agree
where the plant suppresses the images and differ towards and above half the sample rate, where \(L\)
repeats with period \(1/T\) and \(T_\mathrm{meas}\) does not. For a trailing-edge digital PWM at \(DT\), \(P_k=C(z)V_gH(s_k)e^{-s_kDT}\) with \(H\) the filter
from the switch node. Its z-domain plant is the exact sampled model of D. Maksimović and R. Zane,
*Small-Signal Discrete-Time Modeling of Digitally Controlled PWM Converters*, IEEE Transactions on Power
Electronics (2007): \(x_{k+1}=\Phi x_k+\Gamma d_k\), \(\Phi=e^{AT}\), \(\Gamma=e^{A(1-D)T}BV_gT\).
The sums over \(k\) are the frequency response of the lifted sampled-data system (B. Bamieh and
J. B. Pearson, *A General Framework for Linear Periodic Systems with Applications to H∞ Sampled-Data
Control*, IEEE Transactions on Automatic Control, 1992).

## Mode blocks

A clamped integrator (free / held at a limit) and a rate limiter (tracking / slewing up / slewing down) carry a
state \(x_b\) and a mode in the configuration key. Within a mode the variation is linear: a free integrator obeys
\(\dot\xi_b=g\,\delta u\); a held integrator and a slewing rate limiter have a derivative that no perturbation
changes, \(\dot\xi_b=0\) (input gain 0); a tracking rate limiter satisfies the algebraic relation \(x_b=u\)
(input gain 1, one order less). With the blocks' input rows \(u=Rx+Sp\) over states and sources, the deviations
of the tracking set \(T\) solve \((I-R_{TT})\xi_T=R_{T,o}\xi_o+S_T\,\delta p\), and held deviations are 0.

At a mode change the saltation of the guard reduces to the block's own row, because the block's output is
continuous and no other state sees a flow jump. Entering a hold at \(x_b=\ell\):
\(\xi_b^+=\xi_b^--g u\,\delta\tau\) with \(\delta\tau=-\xi_b^-/(g u)\), so \(\xi_b^+=0\). Catching the input
while slewing at rate \(r\): \(\delta\tau=-(\xi_b^--\delta u)/(r-\dot u)\) and
\(\xi_b^+=\xi_b^-+(r-\dot u)\delta\tau=\delta u\). Leaving a hold (\(g u\) crosses 0) or starting to slew
(\(\dot u\) crosses \(r\)) at a state-dependent surface keeps \(\xi_b\): the block row's flow is continuous there.
A change at a scheduled instant (an edge that steps \(u\) or \(\dot u\)) has \(\delta\tau=0\). A change coinciding
with another event takes that event's displacement, the flow jump of the block row included. Every case is the
projection of the configuration entered, applied to each boundary variation; it equals the engine's anchoring of
the nominal state and of its Jacobian rows. Simultaneous actions are composed in each order as above, each step
projected onto the configuration it enters; an action whose block the resolved instant has already moved (a second
integrator reaching its limit at the same instant) has no displacement of its own.

A tracking block that reads a source directly follows its rate, \(\dot\xi_T\ni(I-R_{TT})^{-1}S_T\,\delta\dot p\),
which the configuration rows do not contain. Each interval therefore uses \(q=\xi-L_i\,\delta p\) with the lift
\(L_i\) of its tracking rows, \(L_{i,T}=(I-R_{TT})^{-1}S_T\). Then \(\dot q=Aq+(B+AL_i)\delta p\) holds without a
rate term, the readout becomes \(Cq+(D+CL_i)\delta p\), and a boundary from \(i\) to \(i+1\) maps
\(q^+=\Pi_{i+1}(Jq^-+(K+JL_i)\delta p)\) with \(\Pi\) the projection above. The sampled model reports the
physical deviation \(q+L_0\delta p\).

The monodromy includes one zero multiplier per block reset by a hold or by tracking within the period. A rate
limiter tracking with \(\dot u\) equal to its rate, a slewing one with \(x_b=u\), or an integrator at its limit
with exactly zero input rests on its mode border over a piece; a perturbation selects either mode, so the
derivative is one-sided and `ModeBlockError` names the block. A border that no state or driven source moves, or
whose two modes give the same rows and readouts, is not refused.

The describing function \(N(A)\) of a rate limiter is the fundamental gain for one large sinusoid of amplitude
\(A\), with the slewing share set by \(A\). The small signal is the derivative of the orbit's response to an added
infinitesimal input: while slewing the deviation is held at its value from the slew start, while tracking it follows
the input, the shares fixed by the orbit. For a sinusoidal orbit a perturbation in phase with the drive gives the
incremental describing function \(d(N(A)A)/dA\), not \(N(A)\); at other frequencies and phases only the small
signal applies.

At an instant with register writes and mode actions the order is the engine's: the writes of all rounds (each
reading the left limit or the previous round), the constraint projection, then the mode relation of the
configuration entered. A held integrator's deviation is 0 whatever a write did; a tracking block, or a free one
whose input reads a register, sees the written value.

## Free-running phase and frequency

For an autonomous orbit let \(v(t)\) denote its phase tangent. Its electrical entries
are the nominal flow, and entries for pending times are −1. A shift of origin by one second
advances the physical state and shortens each relative timer by one second. This vector
propagates through every saltation, so the fixed-time monodromy maps \(v(0)\) to itself.
Write the physical variation as a transverse envelope plus \(v(t)\alpha/s\). The
unknown \(\alpha\) is a fractional frequency change per input unit. During a period
the forcing \(-v(t)\alpha\) contributes \(-b(s)v(0)\alpha\) to the envelope map, where
\(b(s)=(1-e^{-sT})/s\), \(b(0)=T\). A phase condition \(\gamma^Tq=0\) gives

\[
 \begin{bmatrix} I-M_s&b(s)v(0)\\ \gamma^T&0\end{bmatrix}
 \begin{bmatrix}q(0)\\\alpha\end{bmatrix}=
 \begin{bmatrix}B_s\\0\end{bmatrix}.
\]

At DC, \(\alpha/T\) is the derivative of the free-running frequency. The mean output is
independent of the chosen phase condition because the nominal waveform derivative
integrates to zero. At a nonzero carrier harmonic project the forcing onto the
adjoint phase mode. A nonzero projection produces secular motion. A compatible input
uses analytic continuation in the neutral direction. A section sample uses the arrival-time
correction \(v(0)\,\delta T\) at the closing crossing.

## Current-mode boundary and half-clock response

For the CCM stiff-output buck, \(m_1=(V_g-V_o)/L\), \(m_2=V_o/L\) denote positive
rise and fall slopes. A linear compensation ramp contributes \(m_a\) at the trip.
Current perturbations change trip time by \(-\delta i/(m_1+m_a)\), giving
\(\lambda=(m_a-m_2)/(m_1+m_a)\). With \(V_o=D V_g\), the period-doubling boundary
is \(D_c=1/2+m_a L/V_g\) for fixed \(m_a\). For fixed \(m_a/m_2=r<1/2\) the
same relation is \(D_c=1/[2(1-r)]\).

For direct threshold modulation let \(\beta=1-\lambda\). The current perturbation
is constant on each side of a trip within a period. Integrating both levels gives

\[
 H_k(f)=\frac{\beta (e^{sT}-1)e^{-j2\pi kD}}
 {(e^{sT}-\lambda)(s+jk\Omega)T}.
\]

For \(\lambda<0\) the closest continuous poles are
\((\log|\lambda|\pm j\pi)/T\). At \(f_s/2\) the baseband magnitude equals
\(1/[\pi(m_c(1-D)-1/2)]\) on the stable branch with \(m_c=1+m_a/m_1\).

## Averaging limits

The ideal CCM buck feeds an LTI output network. Supply modulation multiplies a
rectangular gate waveform. Natural trailing-edge duty modulation generates an impulse
at \(DT\). Their \(k=0\) gains equal those of the averaged LC filter at every frequency,
including the capacitor ESR zero. Sideband gains use the same filter at \(f+k/T\).

For CCM boost and inverting buck-boost cells, average both state equations at fixed
duty. Differentiating their weights adds \((f_\mathrm{on}-f_\mathrm{off})\delta D\).
The resulting duty transfer has a right-half-plane zero at
\(R(1-D)^2/L\) and \(R(1-D)^2/(LD)\) rad/s respectively. The independent benchmark
holds \(L,C,R,f\) fixed and halves \(T\). The measured baseband error decreases
quadratically for both duty and supply excitation.

In DCM, integrate the triangular current up to its zero crossing, then discharge the
output capacitor through the load. The quasi-static current delivered to a positive
output magnitude \(v\) is \(K V_g(V_g-v)/v\) for buck, \(K V_g^2/(v-V_g)\) for boost,
and \(K V_g^2/v\) for inverting buck-boost, where \(K=TD^2/(2L)\). The averaged
denominator is \(sC+1/R-\partial I/\partial v\). Holding \(T/L\) constant preserves
DCM under clock refinement. Within-cycle output and input variations cause first-order
error in these pulse areas. Simply taking \(f\) towards zero at fixed hardware also
retains the difference between the exact DC orbit and the frozen-voltage approximation.

## Closed-loop injection and port loading

At a series voltage probe define \(T_v=-v_r/v_d\), with returned and driven node
voltages measured against the same reference. At a shunt current probe define
\(T_i=i_r/i_d\), with both arm currents directed away from the injection junction.
All quantities are phasors at the measurement frequency. Other frequency channels
retain their closed-loop terminations. At an unloaded additive summing point
\(x=e+r\), the single-injection return ratio is \(T=-r/x=e/x-1\).

For a Thevenin return \(-Gv_d\) with output impedance \(Z_o\) and input admittance
\(Y_i\), write \(\rho=Z_oY_i\). KVL and KCL give \(T_v=G+\rho\) and
\(T_i=(1+G)/\rho\). Eliminating \(\rho\) gives the Middlebrook double-injection result

\[
 T=\frac{T_v T_i-1}{T_v+T_i+2}=\frac{G}{1+\rho}.
\]

A measured single-probe ratio refers to its actual loaded interface. The example
contains a zero-DC series voltage source and a zero-DC shunt current source at the
same terminal. Current branches and controller loading stay in circuit.

For the single-injection general feedback theorem, eliminate other terminated
harmonic channels and write \(r=a u+b x,\ y=c u+d x\), with \(x=e+g r\).
Here \(u\) is the normal drive, \(e\) the auxiliary injection and \(g=1\) the
intact link. Current probes use \(r=-i_r\) and \(x=i_d\). Nulling \(x\) by the
test source gives \(H_0=H_{yu}-H_{ye}H_{xu}/H_{xe}\). With \(T=-b\),
\(H(g)=[H_0+gN]/[1+gT]\), \(N=(1+T)H(1)-H_0\). Nulling \(r\) gives
\(H_\infty=N/T\) when \(T\ne0\). These are channel quantities with loading
retained. Multiplying a physical broadband controller can also alter the other
harmonic-channel terminations.

At a marginal closed-loop pole the two probe voltages can both diverge while their
ratio has a finite limit. The solver projects the forcing onto the resonant modes
and integrates both the pole residue and finite output term. The finite term
includes the frequency derivative of the homogeneous readout. For dual injection
the coefficients of orders −2 and −1 in the products determine the return ratio at
a simple observable pole.

In the voltage-mode buck check, \(P(s)\) is the plant from switch node to output
including the controller input admittance, and \(C(s)\) is the type-II or type-III
compensator. Its integral is an inductor driven by the error voltage. Each remaining
real pole uses a series RC branch across that error. Their weighted current and
capacitor voltages enter the ramp comparator. Let \(G(s)=V_gP(s)C(s)\),
\(s_k=s+jk\Omega\) and \(\tau=DT\). The duty derivative at the crossing is
\(1/[T(\dot r-\dot v_c)]\). The periodic ripple contributes
\(T\dot v_c(\tau)=-\sum_{k\ne0}G(jk\Omega)(e^{j2\pi kD}-1)\).
Every generated sideband feeds back to the comparator. Sampling at the crossing
cancels the \(e^{-j2\pi kD}\) factor from the moving trailing edge. For ramp span
\(V_\mathrm{ramp}=T\dot r\), the independently derived baseband return ratio is

\[
 T_\mathrm{loop}(s)=
 \frac{G(s)}{V_\mathrm{ramp}+\sum_{k\ne0}
 [G(jk\Omega)(e^{j2\pi kD}-1)+G(s_k)]}.
\]

The averaged product \(G(s)/V_\mathrm{ramp}\) follows when the ripple derivative
and sideband returns are negligible. The frequency-domain reference sums rational
network functions. The implementation solves the closed-loop event equations.

Port impedance is \(Z=v/i\) with \(i\) entering the tested port. A positive
load-sink perturbation measures \(-v_o/i_\mathrm{sink}\). For a regulated input
drawing constant power \(P\), \(i=P/V_g\) gives \(Z_\mathrm{in}=-V_g^2/P\).
Finite bandwidth and ripple loss make this a low-frequency, small-ripple limit.
The buck input current jumps at a moved switching edge, adding
\(i_L(DT)\delta D\) to its fundamental variation.

## Resonant tank and rectified output

For the centre-tapped example an ideal conducting diode selects the larger of the
opposite secondary voltages, so \(y=|v_t|\). The blocked secondary has \(2v_t\)
across its reverse resistance. Its reflected conductance is \(4/R_\mathrm{off}\).
With \(R=(1/R_\mathrm{load}+4/R_\mathrm{off})^{-1}\), the exact tank transfer is

\[
 G(s)=\frac{R L_m C_r s^2}
 {L_rL_m C_r s^3+RC_r(L_r+L_m)s^2+L_m s+R}.
\]

A bipolar square drive of height \(V\) has Fourier coefficients \(a_n=2V/(j\pi n)\)
for odd \(n\). Let \(b_m\) denote the coefficients of \(\operatorname{sgn}(v_t)\).
For one rising zero at phase \(d_z\) and its half-wave image,
\(b_m=2e^{-j2\pi m d_z}/(j\pi m)\) for odd \(m\), and zero for even \(m\).
The passive three-state tank equations and half-wave symmetry determine this phase
independently of the engine. A clock-frequency perturbation produces the tank-voltage
component \(j2\pi n\,a_nG(s+jn\Omega)/s\). Rectification convolves it with \(b_m\).
The DC limit of the baseband gain is
\(\sum_n b_{-n}a_n j2\pi n\,G'(jn\Omega)\).

Retaining \(n=\pm1\) gives the two-sideband first-harmonic envelope, using the zero
phase of the retained carrier. This is the Fourier-state approximation of S. R.
Sanders et al., *Generalized Averaging Method for Power Conversion Circuits*, IEEE
Transactions on Power Electronics (1991), applied here to the tank and full-wave
detector. The nominal mean becomes \(8V|G(j\Omega)|/\pi^2\). Retaining both sidebands
preserves dynamic amplitude and phase. Raising loaded \(Q=\sqrt{L_r/C_r}/R\) at
fixed detuning and modulation frequency in linewidth units attenuates the neglected
higher carrier harmonics. The test measures the error versus \(Q\).

With an output capacitor the rectifier changes the tank waveform. For the first-harmonic
envelope let \(I=I_r-I_m\) be the complex peak rectifier current. Its carrier voltage is
\(V_t=(4/\pi)v_o I/|I|\) and its mean output current is \(2|I|/\pi\). The three complex
tank states obey KVL/KCL with \(d/dt\) replaced by \(d/dt+j\omega_s\). The real output
state obeys \(C_o\dot v_o=2|I|/\pi-v_o/R\). The reflected resistance at equilibrium is
\(8R/\pi^2\). Linearizing the current direction gives
\((I_2-dd^\mathsf{T})/|I|\) for its unit direction \(d\) in the two quadratures.
Frequency modulation adds \(-j2\pi X\,\delta f\) to each complex storage equation.
The seven real linear equations give the capacitor-filtered EDF comparison.
The equilibrium impedance and gain use the FHA convention of S. De Simone,
C. Adragna, C. Spini and G. Gattavari, *Design-oriented steady-state analysis
of LLC resonant converters based on FHA* (SPEEDAM, 2006). The quadrature
equations above specify the dynamic approximation used in the comparison.

A separate time-domain reference retains both blocking resistances. With \(q=i_r-i_m\)
the instantaneous tank voltage is \(\operatorname{clip}(R_\mathrm{off}q/2,-v_o,v_o)\)
and the rectifier current is \(\max(|q|-2v_o/R_\mathrm{off},0)-2v_o/R_\mathrm{off}\).
These expressions close four ordinary differential equations. A stiff Radau integrator
and half-wave shooting determine the independent periodic reference.

The closed-loop and current-mode comparisons use the conventions of R. D. Middlebrook,
*Measurement of Loop Gain in Feedback Systems* (1975), and R. B. Ridley,
*A New, Continuous-Time Model for Current-Mode Control* (1991). The exact reference
equations and all numerical fixtures used here are given above and in the tests.
