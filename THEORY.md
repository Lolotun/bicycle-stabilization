# Bicycle Stabilization — Theory

## Animations

Two initial conditions highlight the core challenge of the forward-only constraint:

- **Easy** `(0, 3, −π/2)` — vehicle at (0, 3) pointing straight down, $|\alpha_0| \approx 0$, already aligned with the goal.
- **Hard** `(3, 3, 0)` — vehicle at (3, 3) pointing right, $|\alpha_0| \approx \pi$, pointing directly away from the goal.

| Controller | Easy IC — $\|\alpha_0\| \approx 0$ | Hard IC — $\|\alpha_0\| \approx \pi$ |
|:---:|:---:|:---:|
| **Lyapunov** | ![](figures/animations/lyapunov_easy.gif) | ![](figures/animations/lyapunov_hard.gif) |
| **PD** | ![](figures/animations/pd_easy.gif) | ![](figures/animations/pd_hard.gif) |
| **MPC** | ![](figures/animations/mpc_easy.gif) | ![](figures/animations/mpc_hard.gif) |

> Generate: `python3 -m src.animate --record`

---

## 1. System Model

The *kinematic bicycle model* approximates a wheeled vehicle by two axles, rear and front, separated by wheelbase $L$. The configuration is $q = (x, y, \theta) \in \mathbb{R}^2 \times S^1$, where $(x, y)$ is the rear axle position and $\theta$ is the heading angle. The control inputs are longitudinal speed $v$ and front-wheel steering angle $\delta$.

The equations of motion are:

$$\dot{x} = v \cos\theta, \quad \dot{y} = v \sin\theta, \quad \dot{\theta} = \frac{v}{L} \tan\delta$$

**Parameters:** $L = 0.5\,\text{m}$, $0 \le v \le v_{\max} = 2.0\,\text{m/s}$, $|\delta| \le \delta_{\max} = 0.5\,\text{rad}$, integration timestep $\Delta t = 0.05\,\text{s}$, minimum forward speed $v_{\min} = 0.15\,\text{m/s}$ (used by the Lyapunov controller only, see §2).

**Assumptions:** pure rolling contact (no slip), negligible vehicle dynamics (no inertia), instantaneous steering response.

**Nonholonomic constraint:** The vehicle cannot move sideways. The constraint $\dot{x}\sin\theta - \dot{y}\cos\theta = 0$ is non-integrable and cannot be expressed as $\nabla f(q) = 0$ for any smooth $f$.

**Forward-only constraint.** In this implementation all controllers are restricted to $v \ge 0$, prohibiting backward motion. This is physically natural but imposes an additional difficulty: the vehicle can no longer trivially back up to escape an unfavourable heading. The only way to change heading is to drive in a forward arc, which requires non-zero $v$.

**Brockett's necessary condition** (1983) states that a smooth static feedback $u = k(q)$ can asymptotically stabilize a nonlinear system $\dot{q} = f(q, u)$ to the origin only if the map $(q, u) \mapsto f(q, u)$ is surjective onto a neighbourhood of the origin. For the bicycle model the drift-free system fails this condition: the image of $f(0, u)$ does not span $\mathbb{R}^3$ for any finite control. Consequently no smooth time-invariant state-feedback law can stabilize the bicycle to a fixed point. This motivates discontinuous (Lyapunov with saturation) or optimization-based (MPC) strategies.

---

## 2. Lyapunov Polar Controller

### Polar coordinate transformation

Define polar coordinates centred at the goal:

$$\rho = \sqrt{x^2 + y^2}, \qquad \alpha = \operatorname{atan2}(-y, -x) - \theta \pmod{[-\pi,\pi]}$$

$\rho$ is the Euclidean distance to the goal; $\alpha$ is the signed angular error between the direction toward the goal and the current heading. $\alpha = 0$ means the vehicle is pointing directly at the origin.

### Lyapunov candidate

$$V(\rho, \alpha) = \tfrac{1}{2}\rho^2 + \tfrac{1}{2}\alpha^2 \ge 0, \qquad V = 0 \iff \rho = 0,\;\alpha = 0.$$

### Time derivative

Along trajectories: $\dot{V} = \rho\dot{\rho} + \alpha\dot{\alpha}$, where $\dot{\rho} = -v\cos\alpha$ and $\dot{\alpha} = -\omega + \tfrac{v}{\rho}\sin\alpha\cos\alpha$ with $\omega = \dot\theta$.

### Unconstrained control law

Choosing $v = k_\rho \rho \cos\alpha$ and $\omega = k_\alpha \alpha + k_\rho \sin\alpha\cos\alpha$ gives:

$$\dot{V} = -k_\rho \rho^2 \cos^2\!\alpha - k_\alpha \alpha^2 \le 0$$

for $k_\rho, k_\alpha > 0$. By LaSalle's invariance principle, all trajectories converge to $\{\dot{V}=0\} = \{(0,0)\}$, proving global asymptotic stability on $\{\rho > 0\}$.

### Modification for forward-only motion

The unconstrained law produces $v < 0$ when $|\alpha| > \pi/2$ (vehicle pointing away from the goal, so $\cos\alpha < 0$). Under the forward-only constraint we replace the velocity command by:

$$v^* = \max\!\bigl(k_\rho \rho \cos\alpha,\; v_{\min}\bigr)$$

**Effect on stability.** Saturating $v$ to $v_{\min} > 0$ breaks the direct $\dot{V} \le 0$ proof because for $|\alpha| > \pi/2$:

$$\dot\rho = -v^*\cos\alpha = -v_{\min}\cos\alpha > 0 \quad \Rightarrow \quad \rho \text{ temporarily increases.}$$

However, the heading error $\alpha$ now decreases at rate:

$$\dot\alpha = -\frac{v^*}{L}\tan\delta + \frac{v^*}{\rho}\sin\alpha\cos\alpha$$

With $|\delta|$ saturated to $\delta_{\max}$, $\alpha$ rotates at $|\dot\alpha| \approx v_{\min}/L \cdot \tan\delta_{\max} > 0$ toward the half-plane $|\alpha| < \pi/2$. Once $|\alpha| \le \pi/2$, we re-enter the regime where $v^* = k_\rho\rho\cos\alpha > 0$ and the original $\dot{V} \le 0$ proof applies. In other words, the system has two phases:

1. **Alignment phase** ($|\alpha| > \pi/2$): vehicle drives slowly in a tight arc at $v_{\min}$, reducing $|\alpha|$ at the cost of a small $\rho$ increase.
2. **Approach phase** ($|\alpha| \le \pi/2$): original Lyapunov law recovers, $\dot V \le 0$, and the system converges.

The transition from phase 1 to phase 2 is guaranteed in finite time (bounded rotation rate). Phase 2 convergence is guaranteed by LaSalle. Therefore the modified controller retains global asymptotic convergence, though the formal $\dot V \le 0$ bound does not hold uniformly.

The steering angle satisfies $\delta = \arctan(L\omega / (v^* + \varepsilon))$, clipped to $\pm\delta_{\max}$.

---

## 3. PD Controller

The PD controller is a heuristic design with no formal stability guarantee.

**Error signals:**

$$\rho = \sqrt{x^2+y^2}, \qquad e_\theta = \operatorname{atan2}(-y,-x) - \theta \pmod{[-\pi,\pi]}$$

**Control law** ($v \ge 0$, $k_{p,v}=1.2$, $k_{p,\omega}=2.5$, $k_{d,\omega}=0.4$):

$$v = \min(k_{p,v}\,\rho,\; v_{\max}), \qquad \omega = k_{p,\omega}\,e_\theta - k_{d,\omega}\,\dot\theta$$

Since $v = k_{p,v}\rho \ge 0$ the forward-only constraint is satisfied automatically.

**Proportional speed** $k_{p,v}\rho$: drives the vehicle faster when far from the goal, slows as it approaches.

**Heading proportional** $k_{p,\omega}e_\theta$: steers toward the goal direction. $k_{p,\omega} \gg k_{p,v}$ ensures heading error is corrected faster than position advances.

**Heading derivative** $-k_{d,\omega}\dot\theta$: damps oscillations caused by the proportional term overshooting. $\dot\theta$ is estimated by finite difference: $\dot\theta \approx (\theta_t - \theta_{t-1})/\Delta t$.

For large $|e_\theta|$ (vehicle pointing away from goal) the PD controller naturally produces a large forward arc: it continues to drive forward while applying maximum steering. This results in longer paths than the Lyapunov controller for adverse initial headings, but the behaviour is physically smooth.

---

## 4. MPC Controller

### Receding horizon principle

At each timestep $t_k$, solve a finite-horizon optimal control problem over $N$ future steps (horizon $T_h = N\Delta t$). Apply only the first control $u_0^*$, then re-solve at $t_{k+1}$ with the updated state. This *receding horizon* strategy gives implicit closed-loop feedback.

### Polar cost formulation

The key design decision is the **choice of cost function**. A naive Cartesian cost $Q_{pos}(x^2 + y^2)$ fails for the forward-only bicycle because when $|\alpha| > \pi/2$ any forward motion increases $x^2+y^2$ within the horizon. The optimizer then correctly concludes that $v = 0$ minimises cost — the vehicle stands still. This is not a solver failure; it is an honest local optimum of the wrong objective.

The remedy is to replace the Cartesian cost with the **polar (Lyapunov-based) cost**:

$$J = \sum_{k=0}^{N-1}\!\Bigl[Q_\rho\,\rho_k^2 + Q_\alpha\,\alpha_k^2 + R_v v_k^2 + R_\delta\delta_k^2\Bigr] + Q_{\rho,f}\,\rho_N^2 + Q_{\alpha,f}\,\alpha_N^2$$

where $\rho_k = \sqrt{x_k^2+y_k^2}$ and $\alpha_k = \operatorname{atan2}(-y_k,-x_k) - \theta_k$ are evaluated at each predicted state.

**Why this works.** The $Q_\alpha\alpha_k^2$ terms provide a direct gradient signal toward reducing heading error, even within a short horizon. When $|\alpha_0| > \pi/2$, the optimizer sees that applying maximum steering immediately reduces $\alpha_1^2 < \alpha_0^2$, giving a cost decrease even if $\rho$ increases slightly. The vehicle is thus driven to align its heading first, then approach the goal — exactly the two-phase behaviour derived analytically for the Lyapunov controller.

**Cost weights** (tuned empirically): $Q_\rho = 2.0$, $Q_\alpha = 5.0$, $R_v = 0.01$, $R_\delta = 0.1$, $Q_{\rho,f} = 15.0$, $Q_{\alpha,f} = 8.0$. The large $Q_\alpha$ relative to $Q_\rho$ reflects the priority of heading alignment; the large terminal weights compensate for the finite horizon.

### The horizon length problem

The horizon length $N$ is the most critical MPC design parameter for this system.

**Short horizon ($N \lesssim 10$, $T_h \lesssim 0.5\,\text{s}$).** For an initial heading $|\alpha_0| \approx \pi$ (vehicle pointing directly away from goal), aligning the heading to $|\alpha| < \pi/2$ requires rotating by $\approx \pi/2\,\text{rad}$ at rate $v_{\min}/L\cdot\tan\delta_{\max} \approx 0.16\,\text{rad/s}$, which takes $\approx 10\,\text{s}$. A horizon of 0.5s covers only $\sim$5 of this arc. Within the horizon, $\rho$ increases while $\alpha$ decreases slightly — the net cost change is ambiguous, and the optimizer may choose $v = 0$ or an arbitrary small $v$. Even with polar cost, gradient information through $\alpha_k^2$ is numerically too small over a short horizon to produce a decisive steering command.

**Moderate horizon ($N \approx 20\text{–}25$, $T_h \approx 1.0\text{–}1.25\,\text{s}$).** The heading error reduces by $\approx 0.16\,\text{rad} \times 1.25 = 0.2\,\text{rad}$ within the horizon — enough to produce a clear cost gradient toward steering. The optimizer reliably finds forward + steer commands.

**Long horizon ($N \ge 40$, $T_h \ge 2\,\text{s}$).** Substantially improves handling of adverse ICs. However, each optimize call has $2N$ decision variables and $\mathcal{O}(N^{1.5})$ SLSQP complexity. For $N = 40$ vs. $N = 20$, this is roughly a $4\times$ slowdown per step — prohibitive for batch experiments.

The current implementation uses $N = 25$ as a compromise. The warm start is initialized with moderate forward speed and steering proportional to $\alpha_0$, ensuring the optimizer always starts from a non-trivial feasible point and avoids the $v = 0$ local minimum at the first step.

### Implementation details

Solved via `scipy.optimize.minimize` (SLSQP), `maxiter=20`, `ftol=1e-4`. Decision vector: $u_{\text{flat}} = [v_0,\delta_0,\ldots,v_{N-1},\delta_{N-1}] \in \mathbb{R}^{2N}$. Bounds: $v_k \in [0, v_{\max}]$, $\delta_k \in [-\delta_{\max}, \delta_{\max}]$.

**Warm start:** on the first call, $u_0$ is seeded with $v = 0.5\,v_{\max}$ and $\delta = \text{clip}(\alpha_0, \pm\delta_{\max})$. On subsequent calls the previous solution is shifted by one step (standard receding-horizon warm start), which typically reduces the number of SLSQP iterations to single digits.

---

## 5. Comparison

### 5.1 Different trajectories

![alt text](figures/ic_grid/ic_03.png)
 
![alt text](image.png)

![alt text](figures/ic_grid/ic_07.png)

![alt text](figures/multi_trajectories.png)


### Observed trajectory behaviour

From simulation we can see that:

- **MPC** consistently produces the shortest paths. The receding-horizon optimizer trades off distance and heading error jointly, so it finds more direct routes especially when the initial heading is nearly aligned with the goal.
- **PD** produces the longest paths. The proportional speed term $v = k_{p,v}\rho$ keeps the vehicle moving fast even when the heading is wrong, resulting in wide overshooting arcs before the vehicle settles on the goal direction. For certain initial conditions the derivative gain is insufficient to damp the heading oscillation, and the vehicle enters a sustained circular orbit — it keeps driving forward in a large circle without converging. 
- **Lyapunov** is intermediate: smoother and shorter than PD because the $v_{\min}$ saturation during alignment keeps the alignment arc tight, but slightly longer than MPC because the control law is not globally optimising path length.

Representative trajectory comparisons for 10 different initial conditions (varying distance, heading, and quadrant) are available in `figures/ic_grid/`. Each figure shows all three controllers from the same starting point, making it easy to compare arc shapes and success rates side by side.

![alt text](figures/boxplot_comparison.png)

**Qualitative properties**

| Property | Lyapunov | PD | MPC |
|---|---|---|---|
| Stability guarantee | Yes (two-phase, §2) | No formal proof | Empirical, horizon-dependent |
| Forward-only | Yes ($v_{\min}$ saturation) | Yes (naturally $v \ge 0$) | Yes (bounds $v \ge 0$) |
| Handles $\|\alpha\| > \pi/2$ | Yes — alignment phase | Yes — large forward arc | Yes — polar cost gradient |
| Path smoothness | Smooth | Large arcs; may orbit | Smooth (regularised) |
| Computation per step | $O(1)$ | $O(1)$ | $O(N \cdot \text{iter})$ |
| Sensitivity to tuning | Low (gain conditions) | High | Moderate ($N$, weights) |

**Empirical metrics** (batch over 200 random ICs, see `figures/boxplot_comparison.png`)

| Metric | Lyapunov | PD | MPC |
|---|---|---|---|
| Path length | Moderate — tight alignment arc | **Longest** — wide overshoot arcs | **Shortest** — trajectory directly optimised |
| Mean speed (m/s) | Lower — $v_{\min}$ phase reduces average | Highest — speed ∝ $\rho$ regardless of heading | Moderate — speed traded off against alignment |
| Mean angular rate (rad/s) | Low — smooth heading change | **Highest** — oscillations, possible circular orbits | **Lowest** — $R_\delta$ in cost penalises steering |
| Time to goal (s) | Moderate | **Longest** — wide arcs + orbit failures | **Shortest** — receding horizon finds efficient route |
| Success rate | ≈ 100 % (convergence proven) | < 100 % — can enter sustained circular orbit | ≈ 95 % — rare failures for $\|\alpha_0\| \approx \pi$ with short $N$ |

**Key insight:** all three controllers face the same fundamental difficulty imposed by the forward-only constraint and nonholonomy — when $|\alpha| > \pi/2$, the vehicle cannot proceed directly toward the goal and must first perform a heading correction manoeuvre. The Lyapunov controller handles this via explicit $v_{\min}$ saturation with a proven two-phase argument; the PD controller handles it implicitly via a large arc; the MPC handles it via the polar cost gradient once $N$ is large enough for the optimizer to see the benefit of steering.
