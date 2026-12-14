# # Tutorial: a Neural Operator surrogate for a parametric Poisson problem
#
# This tutorial walks through [`test/poisson.jl`](https://github.com/nichomueller/NonlinearROMs.jl/blob/main/test/poisson.jl)
# line by line. It is meant for researchers who already know finite elements
# and basic deep learning, but have not yet seen how `NonlinearROMs.jl` wires
# the two together. By the end you should understand:
#
# - how a *parametric* FE problem is expressed in `GridapROMs.jl` (parameter
#   spaces, parameterised coefficients, parametric operators/solvers),
# - the vocabulary `NonlinearROMs.jl` uses to turn FE snapshots into training
#   data for a neural network (`EvaluationPoints`, `FeatureBundle`,
#   `discretise`, projections onto FE spaces),
# - what a *Kernel Neural Operator* (Kovachki et al.) is, the two
#   different ways this package discretises its non-local integral kernel
#   (a radius graph vs. an FE space), and its spectral
#   (Fourier Neural Operator) alternative, and
# - the offline/online split (`NeuralSolver` / `neural_operator` / `solve`)
#   that mirrors the rest of `GridapROMs.jl`'s reduced-order-modelling API.
#
# The running example is a steady, linear diffusion-reaction-like problem on
# the unit square, parameterised by a 3-component parameter ``\mu``:
# ```math
# -\nabla\cdot(a(\mu)\nabla u) = f(\mu) \ \text{in } \Omega, \qquad
# u = g(\mu) \ \text{on } \Gamma_D, \qquad
# a(\mu)\nabla u\cdot n = h(\mu) \ \text{on } \Gamma_N.
# ```
# We train a network to map ``\mu \mapsto u_h(\mu)`` directly -- a
# *non-intrusive* surrogate for the FE solver, as opposed to a classical
# (POD/RB-based) reduced-order model.

using DrWatson
using Gridap
using GridapROMs
using GridapROMs.RBSteady
using NonlinearROMs

# ## 1. The parameter space
#
# Every parametric quantity is indexed by a [`ParamSpace`](@ref): a box
# sampled by a Halton quasi-random strategy by default. Here ``\mu\in\mathbb
# R^3`` ranges over ``[1,10]\times[1,10]\times[1,10]``.

pdomain = (1,10,1,10,1,10)
pspace = ParamSpace(pdomain)

# ## 2. The (parameter-independent) mesh and triangulations
#
# The mesh itself does not depend on ``\mu``, so it is built exactly as in
# plain Gridap: a ``50\times 50`` Cartesian grid on ``\Omega=(0,1)^2``,
# together with a `Measure` for the volume integrals and a dedicated
# `BoundaryTriangulation`/`Measure` pair for the Neumann boundary (tag `8`,
# one side of the square).

L,H = 1,1
N = 50
domain = (0,L,0,H)
partition = (N,N)
model = CartesianDiscreteModel(domain,partition)

order = 1
degree = 2*order

Ω = Triangulation(model)
dΩ = Measure(Ω,degree)
Γn = BoundaryTriangulation(model,tags=[8])
dΓn = Measure(Γn,degree)

# ## 3. Parameterised coefficients: `ParamFunction`/`parameterise`
#
# Every coefficient is a closure of the parameter, `μ -> (x -> value)`,
# lifted to a batched [`ParamFunction`](@ref) via [`parameterise`](@ref) so
# Gridap can assemble the weak form once for an entire batch of parameters
# instead of one at a time.

a(μ) = x -> exp(-x[1]/sum(μ))
aμ(μ) = parameterise(a,μ)

f(μ) = x -> 1.
fμ(μ) = parameterise(f,μ)

g(μ) = x -> μ[1]*exp(-x[1]/μ[2])
gμ(μ) = parameterise(g,μ)

h(μ) = x -> abs(cos(μ[3]*x[2]))
hμ(μ) = parameterise(h,μ)

# ## 4. The parametric weak form and FE operator
#
# `stiffness`/`rhs` are the usual Gridap weak forms with every coefficient
# now parameterised. [`FEDomains`](@ref) just records which triangulation
# each residual/Jacobian integral lives on -- bookkeeping `GridapROMs.jl`
# uses for hyper-reduction elsewhere, not needed in this tutorial itself.
# [`LinearParamFEOperator`](@ref) takes a right-hand side `rhs(μ,v)` instead
# of a residual, since a genuinely linear problem has no state `u` to
# evaluate one at.

stiffness(μ,u,v) = ∫(aμ(μ)*∇(v)⋅∇(u))dΩ
rhs(μ,v) = ∫(fμ(μ)*v)dΩ + ∫(hμ(μ)*v)dΓn

reffe = ReferenceFE(lagrangian,Float64,order)
test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
trial = ParamTrialFESpace(test,gμ)

feop = LinearParamFEOperator(rhs,stiffness,pspace,trial,test)
fesolver = LinearFESolver(LUSolver())

# ## 5. Generating FE snapshots
#
# [`realisation`](@ref) draws `nparams` samples as one `Realisation`, and
# `solve(fesolver,feop,μ)` returns a single batched `ParamFEFunction`
# bundling every sample's solution (not a `Vector` of ordinary
# `FEFunction`s). Two disjoint sets are drawn: `μ_train`/`uhμ_train` (50
# samples) become the network's training data in §7-11; `μ`/`uhμ` (one
# held-out sample) checks the trained surrogates in §9-11 against a solution they
# never saw.

μ_train = realisation(pspace;nparams=50)
uhμ_train = solve(fesolver,feop,μ_train)

μ = realisation(pspace;nparams=1)
uhμ = solve(fesolver,feop,μ)

# ## 6. Neural operators
#
# `NonlinearROMs.jl` learns ``\mu\mapsto u_h(\mu)`` as a *neural operator*: a
# network trained directly between function spaces rather than between the
# coordinates of one fixed grid. Concretely, it maps the coordinates and the PDE
# coefficients ``(x,a(\mu),f(\mu),g(\mu),h(\mu))`` to the FE solution
# ``u_h(\mu)``. Both are only ever *sampled* at a set of evaluation points: the
# network works on point values, and FE spaces only come back into play when the
# predictions are projected onto them (for the loss, §8, and to recover an
# `FEFunction`, §9).

# ## 7. From FE snapshots to training tensors
#
# `NonlinearROMs.jl` represents every per-point quantity -- spatial
# coordinates, PDE coefficients, solution fields -- as a dense
# `(D,N,K)` array (`D` channels/components, `N` evaluation points, `K`
# samples/parameters), aliased `AbstractData`. This is the common tensor
# layout every neural layer in the package consumes and produces.
#
# - [`EvaluationPoints`](@ref) chooses the points from an FE space: for a
#   conforming Lagrangian space such as `test`, its nodes (free and Dirichlet),
#   as [`NodalPoints`](@ref). Other spaces (DG, Raviart-Thomas, Nédélec) give
#   per-cell [`CellPoints`](@ref), and a `Measure` gives its quadrature points.
# - A [`FeatureBundle`](@ref) bundles several `ParamFunction`s (here, all
#   four PDE coefficients) that will be concatenated channel-wise, after the
#   coordinates, into the network's per-point input.
# - [`discretise`](@ref) samples a bundle, or the solution `uhμ_train`, at the
#   points. `neural_operator` and `solve` call it for you: they take the bundle,
#   the snapshots and the points directly.
#
# `features` is defined as a *function of* `μ` precisely so the exact same
# recipe can build the training tensors (from `μ_train`) and, later, the
# held-out test tensors (from `μ`).

dir = datadir("poisson")

features(μ) = FeatureBundle((aμ(μ),fμ(μ),gμ(μ),hμ(μ)))
points = EvaluationPoints(test)

# ## 8. The training loss: an energy norm
#
# A [`ProjectionLoss`](@ref) projects the prediction ``\hat y`` and the
# reference ``y`` onto an FE space, and measures their difference
# ``e = P(\hat y - y)`` (``P``: point values → DoFs) in the norm of that space,
# ``e^T X e``, rather than with a plain pointwise MSE. Here the loss space is
# `test` itself, `loss_projection` is the projection onto it (for nodal points
# of a Lagrangian space, nodal interpolation), and `style=H1()` (the default)
# makes ``X`` the ``H^1`` (mass + stiffness) Gram matrix. The Dirichlet DoFs do
# not contribute: the Dirichlet data is known, so the network is not penalised
# there (as in FEINNs, Badia et al.).

loss_projection = RieszProjection(test,points)
loss = ProjectionLoss(test;loss_projection,style=H1())

# ## 9. Test 1 -- a Kernel Neural Operator on a radius graph (GNO)
#
# A [`KernelNeuralModel`](@ref) implements the iterative kernel-integral
# architecture of Kovachki et al.,
# ```math
# v_{t+1}(x) = \sigma\big(W v_t(x) + b(x) + (K_t v_t)(x)\big), \qquad
# (K_t v)(x) = \int \kappa_\theta(x,y,\ldots)\,v(y)\,\mathrm dy,
# ```
# built as a `Lux.Chain` of
# 1. a pointwise **Lift** (`Dense`) from the input channels to the first
#    hidden width,
# 2. one [`KernelNeuralLayer`](@ref) *per interior transition* of
#    `hidden_layers` (here `hidden_layers=(64,64,64)` has two such
#    transitions, so there are exactly **two** non-local layers),
# 3. a pointwise **Project** (`Dense`) down to the output dimension.
#
# What makes a layer "non-local" is how the integral ``(K_t v)(x)`` is
# discretised, i.e. the [`InducedMeasure`](@ref) the model is built from.
# [`build_graph`](@ref) connects every pair of points within `radius` of each
# other (a `NearestNeighbors.BallTree` radius query), and the measure induced by
# that graph turns ``(K_t v)(x)`` into a message-passing step: gather each
# edge's source/destination features ([`gather_data`](@ref)), apply
# ``\kappa_\theta``, and average into each destination vertex
# ([`scatter_data`](@ref), normalised by the in-degree). This is the classic
# Graph Neural Operator (GNO) formulation: it needs no FE space at all, only a
# point cloud and a radius.
#
# [`NeuralSolver`](@ref) bundles the model with the loss, optimiser and training
# schedule. [`neural_operator`](@ref) runs the **offline phase**: it
# discretises and normalises the training tensors and trains the `Lux.Chain`
# (on a Reactant/XLA device, with Enzyme-computed gradients), returning a
# [`NeuralOperator`](@ref) that bundles the trained weights with the
# normalisation statistics needed to run it again later.
# `solve(solver,op,features(μ),points)` is the **online phase**: a single
# forward pass of the trained network on the held-out parameter `μ`, returning
# the `(D,N,K)` prediction in physical units. [`interpolate`](@ref) with a
# [`Projection`](@ref) onto `trial(μ)` turns it back into a Gridap
# `FEFunction` (with the Dirichlet data of `μ`), and [`visualise`](@ref) writes
# the true/predicted/error fields to a `.vtu` file for inspection in ParaView.

out_projection = Projection(trial(μ),points)

mesh_size = 1/N
graph = build_graph(points;radius=2*mesh_size)
gmodel = KernelNeuralModel(InducedMeasure(graph);hidden_layers=(64,64,64),activation=tanh)
solver = NeuralSolver(gmodel;epochs=1000,loss,print_every=50)
op = neural_operator(solver,features(μ_train),uhμ_train,points)
pred_uμ = solve(solver,op,features(μ),points)
pred_uhμ = interpolate(out_projection,pred_uμ)
visualise(dir,uhμ,pred_uhμ;variable_name="uh_gno")

# ## 10. Test 2 -- the same architecture, integrated on an FE space
#
# The same `KernelNeuralModel` recipe can discretise the integral differently:
# the measure induced by a [`Projection`](@ref) onto a scalar FE space ``V``
# (the *integration space*) projects the kernel inputs and the hidden state onto
# the DoFs of ``V``, integrates with the row-normalised mass matrix of ``V``
# (``M_{ij}=\int \phi_i\phi_j\,\mathrm d\Omega``), and evaluates the result back
# at the points (see [`ProjectionMeasure`](@ref)) -- a discretisation implied by
# the FE mesh, with no extra geometric data structure. Here ``V`` is a
# discontinuous P1 space on the same mesh.
#
# Since the network output now passes through ``V``, the loss compares the
# prediction projected onto ``V`` and then onto `test` (`neural_loss_projection`,
# a composition of projections with `∘`) with the reference projected onto
# `test`. Everything else -- the training loop, the online solve, the
# visualisation -- is identical to §9: the model and solver code are oblivious
# to *which* `InducedMeasure` backs the kernel.

integr_space = TestFESpace(Ω,reffe;conformity=:L2)
integr_projection = Projection(integr_space,points)
neural_loss_projection = loss_projection ∘ integr_projection
ploss = ProjectionLoss(test;loss_projection,neural_loss_projection)

pmodel = KernelNeuralModel(InducedMeasure(integr_projection);hidden_layers=(64,64,64),activation=tanh)
solver = NeuralSolver(pmodel;epochs=1000,loss=ploss,print_every=50)
op = neural_operator(solver,features(μ_train),uhμ_train,points)
pred_uμ = solve(solver,op,features(μ),points)
pred_uhμ = interpolate(out_projection,pred_uμ)
visualise(dir,uhμ,pred_uhμ;variable_name="uh_proj")

# ## 11. Test 3 -- a Fourier Neural Operator (FNO)
#
# The third [`KernelStyle`](@ref) replaces the integral against a measure with a
# spectral convolution (Li et al.): [`FourierStyle`](@ref) builds every hidden
# layer's kernel as a [`FourierKernel`](@ref), which Fourier-transforms the hidden
# state along the point axis, keeps only its first `truncation` modes, mixes
# the channels with one complex matrix per retained mode, and transforms back,
# ```math
# (K_t v)(x) = \mathcal F^{-1}\big(R_\theta\cdot(\mathcal F v)\big)(x),
# \qquad (R_\theta)_k = 0 \ \text{for } k > \texttt{truncation}.
# ```
# Here, `R_\theta\cdot` represents the action of the (truncated) kernel function.
# No `InducedMeasure` is involved, so the model is built from the style alone,
# and its kernel sees only the running hidden state `v` (the default
# [`DataFormatter`](@ref) of a `FourierStyle` passes neither `x` nor `a(x)`).
#
# !!! warning
#     The FFT treats the points as uniformly spaced samples *in the order they
#     are stored*. Only on points ordered along a uniform 1D grid is ``K_t`` a
#     genuine convolution; on the nodes of a 2D FE space, as here, it is a
#     trainable global operator whose meaning depends on the node ordering, so
#     the result should not be read as a faithful FNO.

kmodel = KernelNeuralModel(FourierStyle(truncation=12);hidden_layers=(64,64,64),activation=tanh)
solver = NeuralSolver(kmodel;epochs=1000,loss,print_every=50)
op = neural_operator(solver,features(μ_train),uhμ_train,points)
pred_uμ = solve(solver,op,features(μ),points)
pred_uhμ = interpolate(out_projection,pred_uμ)
visualise(dir,uhμ,pred_uhμ;variable_name="uh_fno")

# ## 12. Inspecting the result
#
# Opening `datadir("poisson")/plot/uh_gno.vtu` (or `uh_proj.vtu`,
# `uh_fno.vtu`) in ParaView shows three fields for the (first) test sample: the
# true FE solution (`uh_gno`), the network's prediction (`approx_uh_gno`),
# and their difference (`err_uh_gno`). Rendered directly from that
# `.vtu` file, on a shared colour scale:
#
# ![FE solution vs. Neural Operator prediction](assets/poisson/poisson_comparison.png)
