# Orthogonal EnvPG

EnvPG differentiates a learned value function with respect to the current design. A good value fit need not give a good derivative. Instead, we learn a slope prediction and correct it with randomized observations. The correction is exact in expectation for a **locally smoothed** direct derivative, even if the learned slope is wrong.

## Direct derivative

Fix the actor and nominal design $x$. At a nominal state $s$, first sample $a\sim\pi_\theta(\cdot\mid s,x)$, then independently draw $U\sim\mathrm{Unif}(\mathbb S^{d-1})$ and execute $a$ at design $m+hU$. Here $h$ is the radius and $m=x$ when the ball fits inside the design bounds. Near a bound, shift $m$ into the feasible interior rather than clipping the sampled direction.

For the two-copy EnvPG value, let $f(z)=\mathcal Q_{\pi,x}(s,a,z)$, with the future copy fixed at $x$. On a fresh episode, pick one intervention time $K$ with probability $q_k>0$, use $x$ before and after that time, and let $Y$ be the observed cost-to-go from $K$. Then $\mathbb E[Y\mid K,s,a,U]=f(m+hU)$ even if the transition depends on the design. Weight the estimate at $K$ by $\gamma^K/(Wq_K)$, with $W=\sum_t\gamma^t$, to recover the discounted sum in expectation. An intervention scheduled after early termination contributes zero. [`orthogonal_envpg.py`](orthogonal_envpg.py) implements this protocol for arbitrary finite design dimension via reset, policy and step callbacks.

In our building simulator, at positive capacities the fractional-SOC transition is design-independent at fixed normalized action. Exogenous inputs are unchanged as well. The continuation term is therefore constant in $z$, so we can use the observed immediate cost $Y=C_t$. Because we sample actions at $x$, the encoded state-action distribution stays nominal even when we intervene every hour. This is a sampling shortcut for this class of environments, not an assumption of the single-intervention estimator.

Let $f_h(m)=\mathbb E_{V\sim\mathrm{Unif}(\mathbb B^d)}f(m+hV)$. The divergence theorem converts the average derivative over the ball into a surface integral; the surface-to-volume ratio is $d/h$. Thus

$$
g_h=\nabla_m f_h(m)=\frac d h\mathbb E[UY\mid s,a].
$$

Given a scalar baseline $B$ and slope prediction $G$, both fixed before observing this batch and independent of $U$ conditional on $s,a$, use

$$
D=G+\frac d h U(Y-B-hU^\top G).
$$

**Proof.** Since $\mathbb E[U]=0$ and $\mathbb E[UU^\top]=I/d$, the baseline term averages to zero and the last term cancels $G$. Hence $\mathbb E[D\mid s,a]=g_h$ regardless of the predictions. In training, we compute $D$ before fitting the heads on that batch.

## Learning the slope

Fit $B,G$ by minimizing $\mathbb E\|D\|^2$. Since the mean of $D$ is fixed, this minimizes its variance. With $A=I-dUU^\top$, we have $D=AG+(d/h)U(Y-B)$, $AU=(1-d)U$, and $\mathbb E[A^\top A]=(d-1)I$. Expanding and completing squares, with expectations conditional on $s,a$, gives

$$
\mathbb E\|D\|^2-\min_{B,G}\mathbb E\|D\|^2
=(d-1)\|G-g_h\|^2+\frac{d^2}{h^2}(B-\mathbb E Y)^2.
$$

For $d>1$, the unrestricted population optimum is $G=g_h$ and $B=\mathbb E Y$. In the noiseless affine case these predictions give $D=g_h$ on every draw. This is why we train the slope directly rather than differentiate a value fit.

## Full design update

On separate nominal weeks, let $R_t=\sum_{j=t}^{T-1}\gamma^{j-t}C_j$ and $L_t=\nabla_x\log\pi_\theta(a_t\mid s_t,x)$. We use the score of the Gaussian draw before clipping. The policy contribution is $P_t=L_t(R_t-b_t)$, with $b_t$ the pre-update PPO cost-value baseline. Its expectation is the policy term in EnvPG because $R_t$ has the nominal action-value as its conditional mean and $\mathbb E[L_t\mid s_t]=0$.

For $M$ intervention weeks, $N$ nominal weeks, and $W=\sum_t\gamma^t$, the raw update is

$$
\hat g=\frac1{MW}\sum_{i,t}\gamma^tD_{it}
+\frac1{NW}\sum_{i,t}\gamma^tP_{it}.
$$

Only the direct term is smoothed. If the current-copy slope is $L$-Lipschitz, averaging it over the ball bounds the bias by $L(h+\|m-x\|)$. At a kink the nominal derivative may not exist. The general method requires a feasible perturbation ball (possibly shifted), a design-independent initial law, a common action representation, and an environment that can change the current design without resetting its state. For independent weeks and bounded second moments, the variance scales as $O(1/(Mh^2)+1/N)$ without assuming that hours within a week are independent.
