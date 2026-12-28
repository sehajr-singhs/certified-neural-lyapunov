# Email draft to Prof. Wenqi Cui

To: wenqicui@nyu.edu
Subject: Full 19-state NE39 interval stability proof and wide-area synthesis (draft), plus next steps on 10-D neural control

Hi Prof. Cui,

Following up on our discussion about scaling neural Lyapunov verification past the 6-D bottleneck: I have completed a draft that proves transient stability of the full 19-state, 10-machine lossy NE39 system with every saturating droop inside the proof. The proof is a sector (Lur'e) certificate checked in 30-digit interval arithmetic, so the floating-point LMI solver is not trusted. It is attached, in IEEE Transactions on Power Systems format.

What is in the draft:
- A monolithic sector certificate for all 19 states (all machines free, all line losses kept) that proves all 39 bus faults cleared within 93 ms, the 10 most severe line trips, a +/-30% inertia range and a 300 MW data-center-scale load step at all 16 tested buses.
- Validated integration that proves each bus fault's critical clearing time within 0.06% of simulation.
- Certificate-in-the-loop wide-area synthesis (Y = KQ): the gain and its interval-proved certificate come from one convex program. The wide-area controller is longer than droop on all 39 buses in simulation and in a full-order ANDES model with exciters and stabilizers, and its proved CCT is larger than droop's on 39 of 39 buses.
- A full Section 5 that reports what failed and what was wrong in our earlier code, including two bugs we found in our own port and fault model.

What the draft does not claim:
- The proofs use the classical second-order model with constant EMFs and constant-impedance loads. Full order is simulated, not proved.
- Communication latency is outside the certificate. A scaled gain still beats droop at 150 ms, but the full gain loses small-signal stability at 48 ms.
- The full-order safety of droop's proved CCT depends on the machine data: at bus 38 the proved CCT is 1.5 ms above the true full-order limit at the lowest subtransient reactance tested.
- Not finished yet: a delay-dependent certificate (Lyapunov-Krasovskii) for 50 to 150 ms, a software PMU test, scaling past NE39, and the continuum version of the validated-integration method for the last 11 buses.

Because this builds directly on the model and setting of your 2022 L-CSS paper, I would like to invite you to co-author this paper, and I would value your advice on the target venue (IEEE Transactions on Power Systems or Nature Computational Science).

For the next paper I plan to use the certified Lipschitz cone from Section 3.3 (||phi(e)|| <= gamma ||e||, proved up to gamma = 0.805 on the 19-state system) to train a topology-conditioned neural residual. On single bus faults the residual only adds 1 to 4 ms because the linear gain already pushes the droops into saturation; the open question is whether it helps under N-2 line trips and low inertia (kappa = 0.5), where a fixed gain K is mismatched to the post-fault network. After that I want to write a third, domain-agnostic methods paper on the sector-cone plus interval-certification recipe for 19-D+ nonlinear systems, without a grid-specific framing.

I can share the full reproducible repository whenever you would like to look.

Best,
Sehaj Randhir Singh
