### Cases (verdict of a case = its worst quantity)

| group | cases | with ngspice | with SIMPLIS | with PLECS | IN | NEAR | OUT | ROUTE-OUT | ENGINE-ERROR | UNRESOLVED | NO-ROUTE | SINGLE | NOREF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| corpus | 51 | 51 | 51 | 50 | 51 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| analytic | 15 | 15 | 15 | 14 | 14 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| periodic | 7 | 7 | 7 | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| device | 3 | 3 | 3 | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| writer | 2 | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| smallsignal | 2 | 0 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| general | 14 | 14 | 13 | 13 | 13 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| total | 94 | 92 | 93 | 90 | 90 | 1 | 1 | 0 | 0 | 0 | 2 | 0 | 0 |

### Quantities (one row per case, signal and quantity; plus one event row per case)

| group | rows | IN | NEAR | OUT | ROUTE-OUT | ENGINE-ERROR | UNRESOLVED | NO-ROUTE | SINGLE | NOREF |
|---|---|---|---|---|---|---|---|---|---|---|
| corpus | 579 | 579 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| analytic | 436 | 435 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| periodic | 351 | 351 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| device | 59 | 59 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| writer | 17 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| smallsignal | 78 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 60 | 0 |
| general | 296 | 294 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| total | 1816 | 1735 | 2 | 1 | 0 | 0 | 0 | 18 | 60 | 0 |

acceptance rule (metrics.three_way_verdict, design 5.2): centre = closed form, else median of the tools; d_ref = max_i(|r_i - centre| + e_i); IN |E - centre| <= d_ref, NEAR <= 10 d_ref, OUT otherwise; 2 tools need the second engine route within 10 d_ref; 1 tool = SINGLE (not passed); deviations below are relative to the largest |trace| of the signal (complex: dB / degrees)

### Failed quantities (OUT, ROUTE-OUT, ENGINE-ERROR, UNRESOLVED)

- general/g2-pfc-boost events: OUT; engine sequence differs from ngspice,simplis,plecs; equal to none; dE - dref -

### Cases with SINGLE / NOREF / NO-ROUTE quantities (not passed, not failed)

- smallsignal/closed-type-III: SINGLE 30, NO-ROUTE 9 (case verdict NO-ROUTE)
- smallsignal/open-PWM: SINGLE 30, NO-ROUTE 9 (case verdict NO-ROUTE)

### Tools that did not return a value

- corpus/charge_diode plecs: UnsupportedModel
- analytic/diode-rectangular-recovery plecs: UnsupportedModel
- device/diode-rectangular-recovery plecs: UnsupportedModel
- smallsignal/closed-type-III ngspice: N/A requested SIMPLIS-FX
- smallsignal/open-PWM ngspice: N/A requested SIMPLIS-FX
- general/g2-cap-across-sine plecs: ValueError
- general/g6a-sffm-rc simplis: ExportError: <string>:1:1: v1: not representable in SIMPLIS: no frequency-modulated source (Reference Manual 3.2 lists DC, SAW, TRI, SQU, PUL, SIN, COS, EXP, PW
