# Neural Operators

`NonlinearROMs.jl` builds non-intrusive surrogates of parametric FE problems as
*neural operators*: networks mapping input functions (coordinates and PDE
coefficients) to output functions (FE solutions), trained with
[Lux.jl](https://github.com/LuxDL/Lux.jl) on an XLA device via
[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), with gradients computed
by [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl).

## Data

Every per-point quantity is stored as a dense `(D,N,K)` array (`D` channels,
`N` points, `K` samples).

- [`EvaluationPoints`](@ref) are the points where every quantity is sampled:
  the nodes of a conforming Lagrangian space ([`NodalPoints`](@ref)), or points
  grouped by cell ([`CellPoints`](@ref)): the nodes of a DG space, the moment
  nodes of a Raviart-Thomas or Nédélec space, or quadrature points.
- [`discretise`](@ref) samples the coordinates, a [`FeatureBundle`](@ref) of
  `ParamFunction`s, or an FE solution at the points.
- A [`Projection`](@ref) maps point values to the DoFs of an FE space (nodal
  interpolation, or moments), and [`interpolate`](@ref) turns a prediction back
  into an `FEFunction`. A [`RieszProjection`](@ref) also carries the Gram matrix
  of the space in the ``L^2`` or ``H^1`` norm. Projections compose with `∘`.

Multi-field problems are sampled on points that carry the DoFs of every field
(see the [Stokes](stokes.md) tutorial).

## Models

A [`KernelNeuralModel`](@ref) is the iterative kernel-integral architecture of
Kovachki et al.:

```math
v_{t+1}(x) = \sigma\big(W v_t(x) + b + (K_t v_t)(x)\big).
```

It consists of a pointwise lift, one [`KernelNeuralLayer`](@ref) per interior
hidden width, and a pointwise projection. Its `style` decides how the
non-local operator ``K_t`` is discretised:

- an `IntegralStyle`, built from a discrete space, computes
  ``\int \kappa_\theta(x,y,\ldots)\,v(y)\,\mathrm dy`` against an
  [`InducedMeasure`](@ref):
  - the measure induced by a radius graph ([`build_graph`](@ref)) uses
    message passing on the graph, with mean aggregation (GNO);
  - the measure induced by a [`Projection`](@ref) onto a scalar FE space
    integrates on the DoFs of that space, with the row-normalised mass matrix
    (see [`ProjectionMeasure`](@ref)).
- [`FourierStyle`](@ref) uses a spectral convolution with a truncated number of
  Fourier modes (FNO, see [`FourierKernel`](@ref)).

A [`DataFormatter`](@ref) selects which of the coordinates, the features and the
running hidden state are fed to the kernel network ``\kappa_\theta``.

## Normalisation

Inputs and outputs are normalised before training, and predictions are
denormalised after evaluation. The recipe is a `NormalisationStyle`, passed to the
[`DataFormatter`](@ref) as `norm_style`, which picks one score style for each of
the coordinates, the features and the outputs:

- [`MScoreStyle`](@ref): division by the maximum absolute value;
- [`RScoreStyle`](@ref): an affine map to ``[0,1]``;
- [`ZScoreStyle`](@ref): zero mean and unit variance per channel.

The resulting statistics are stored in the trained [`NeuralOperator`](@ref).

## Training

[`NeuralSolver`](@ref) bundles the model with the loss, the optimiser, the
learning-rate schedule and the number of epochs. The default loss is the MSE.
[`ProjectionLoss`](@ref) instead projects the prediction and the reference onto an
FE space, and measures their difference in the ``L^2`` or ``H^1`` norm of that
space (single-field spaces only). For linear steady problems,
[`PhysicsInformedLoss`](@ref) adds the Riesz-preconditioned FE residual of the
prediction to a data loss.

- [`neural_operator`](@ref) runs the offline phase: it fetches and normalises
  the data, then trains the network. It returns a [`NeuralOperator`](@ref).
- `solve(solver,op,input,points)` runs the online phase.
- [`replace_measure`](@ref) evaluates a trained kernel operator on a new point
  set or mesh.

## Transient problems: rollout

Transient problems are learned autoregressively, with the temporal bundling
and pushforward trick of Brandstetter et al.

- [`RolloutData`](@ref) cuts the time steps into clusters, each split into two
  stages.
- Discretising it on [`EvaluationPoints`](@ref) gives
  [`TwoStageBuckets`](@ref).
- A [`RolloutNeuralSolver`](@ref) trains the network to advance the state from
  one stage to the next, with a stop-gradient pushforward term that makes it
  robust to its own errors.
- `solve(solver,op,input,initial_output,points)` rolls the network out
  from the initial condition (see [`rollout`](@ref)).

The [heat equation tutorial](heat_equation.md) works through an example.
