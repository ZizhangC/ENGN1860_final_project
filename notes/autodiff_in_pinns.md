# How a PINN computes the derivatives in its residual

A PINN's loss contains the PDE residual, for example the $x$-momentum equation of
the cylinder case,

$$
R_x = u\,u_x + v\,u_y + p_x - \nu\,(u_{xx} + u_{yy}),
$$

so we need $u_x$, $u_{xx}$, $p_x$, … at every collocation point. This note explains how
those derivatives are obtained in [`scripts/train_pinn.py`](../scripts/train_pinn.py).

## 1. Automatic differentiation, not finite differences

The network is an explicit formula $u(x;\theta)$: inputs go through a fixed sequence of
multiplications, additions and $\tanh$ functions. Automatic differentiation (PyTorch
`autograd`) applies the **chain rule** to that sequence, giving the **exact** derivative
of the network's own function, up to floating-point rounding.

### A one-neuron example

Take the smallest possible network, with weights $a$, $w$, $b$:

$$
u(x) = a\tanh(wx+b).
$$

Its derivative follows from the chain rule in three steps:

1. The derivative of $\tanh(s)$ is $1-\tanh^2(s)$.
2. The inner function is $s = wx + b$, so $\dfrac{ds}{dx} = w$.
3. Multiplying them, with $a$ as a constant factor:

$$
u_x(x_0) = a\,w\,\bigl(1-\tanh^2(wx_0+b)\bigr).
$$

The right-hand side needs **only the point $x_0$ and the weights** $a$, $w$, $b$.
No neighbouring points are used. A deep network is the same thing repeated layer by
layer.

### Compared with finite differences

| | Automatic differentiation (PINN) | Finite differences (classical solvers) |
|---|---|---|
| Points used | only $x_0$ | $x_0$ and its neighbours, e.g. $\dfrac{u(x_0+h)-u(x_0-h)}{2h}$ |
| Error | rounding only: the exact derivative of the network | discretisation error that depends on the spacing $h$ |
| Grid needed | no; collocation points can be anywhere | yes |

## 2. Two passes: first space, then weights

### Pass 1 — derivatives with respect to the coordinates

The collocation coordinates are marked as variables to track, the network is evaluated,
and the outputs are differentiated with respect to those coordinates:

```python
x = x.detach().requires_grad_(True)
y = y.detach().requires_grad_(True)
u, v, p = self.predict(x, y)

def grad(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]

u_x, u_y = grad(u, x), grad(u, y)          # first derivatives
u_xx, u_yy = grad(u_x, x), grad(u_y, y)    # second derivatives
```

- **`create_graph=True`** records the derivative computation itself. So $u_x$ stays a
  function of the weights $\theta$: it can be differentiated again (to get $u_{xx}$) and
  trained through (pass 2).
- **`torch.ones_like(y)`** gets every point's derivative in one call. Autograd actually
  computes the derivative of the sum $\sum_i u_i$. Each point passes through the network
  independently (no batch normalisation, no attention), so $u_i$ depends only on $x_i$
  and all cross terms are zero:

$$
\frac{\partial}{\partial x_j}\sum_i u(x_i) = u_x(x_j).
$$

### Pass 2 — derivatives with respect to the weights

The residuals are squared and averaged into the loss, and ordinary backpropagation
follows:

$$
\mathcal{L}(\theta) = \overline{R_x^2} + \overline{R_y^2} + \overline{R_c^2}
+ \lambda_\text{BC}\,\mathcal{L}_\text{BC},
\qquad \text{then } \nabla_\theta \mathcal{L} \text{ via } \texttt{loss.backward()}.
$$

`backward()` goes back through everything that was recorded: the network, the pass-1
derivative computations, and the residual formula. This produces mixed derivatives such
as $\partial u_{xx}/\partial\theta$.

### Is the order of differentiation swapped?

No. For a smooth network ($\tanh$), the order does not matter mathematically:
$\partial_\theta\partial_x u = \partial_x\partial_\theta u$ (Schwarz's theorem). But
autograd never uses this. It treats "compute $u_{xx}$" as more operations in the graph
and differentiates the whole chain with respect to $\theta$: **space first, then
weights**.

## 3. Where information from neighbouring points comes in

The derivative at $x_0$ is purely local. Points influence each other **only through
the shared weights**:

- The network is one smooth function over the whole domain.
- Training adjusts the weights to make the residual small at all collocation points
  at once.
- Changing a weight changes $u$ everywhere.

**Consequence:** the PDE is enforced only where there are collocation points. Between
them it holds only as far as the network's smoothness carries it. That is why this
project packs extra points in the hard regions:

- a ring around the cylinder;
- near the pipe inlet;
- near the pipe wall.

## 4. Cost: each derivative order adds a layer

Every derivative order stacks another recorded computation on top of the network:

| Case | Network output | Highest spatial derivative needed | Training time (1 L40S) |
|---|---|---|---|
| cylinder | $u, v, p$ | 2nd ($u_{xx}$ in the viscous term) | ~9 min |
| pipe, primitive variables | $u/r,\ w,\ p$ | 2nd | ~7 min |
| pipe, streamfunction | $\psi$-based, $p$ | **3rd** (velocities are already first derivatives of $\psi$) | ~20 min |
