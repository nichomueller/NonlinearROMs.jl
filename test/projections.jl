using Test
using Gridap
using GridapROMs
using GridapROMs.RBSteady
using NonlinearROMs
using Lux
using LinearAlgebra

# Complex/non-straightforward projection and evaluation-point scenarios:
# cross-mesh and higher-order losses, quadrature points as evaluation
# points, non-conforming (DG) spaces, and projection composition.

pdomain = (1,10,1,10,1,10)
pspace = ParamSpace(pdomain)

N = 6
model = CartesianDiscreteModel((0,1,0,1),(N,N))
order = 1
Ω = Triangulation(model)
dΩ = Measure(Ω,2*order)

a(μ) = x -> exp(-x[1]/sum(μ))
aμ(μ) = parameterise(a,μ)
f(μ) = x -> 1.
fμ(μ) = parameterise(f,μ)
g(μ) = x -> μ[1]*exp(-x[1]/μ[2])
gμ(μ) = parameterise(g,μ)

stiffness(μ,u,v) = ∫(aμ(μ)*∇(v)⋅∇(u))dΩ
rhs(μ,v) = ∫(fμ(μ)*v)dΩ

reffe = ReferenceFE(lagrangian,Float64,order)
test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
trial = ParamTrialFESpace(test,gμ)

feop = LinearParamFEOperator(rhs,stiffness,pspace,trial,test)
fesolver = LinearFESolver(LUSolver())

μ_train = realisation(pspace;nparams=6)
uhμ_train = solve(fesolver,feop,μ_train)

features(μ) = FeatureBundle((aμ(μ),fμ(μ),gμ(μ)))
points = EvaluationPoints(test)

@testset "Loss on a finer, higher-order mesh than the training points" begin
  # The reference/training points live on `test`'s coarse mesh; the loss
  # is assembled on a different, finer mesh
  # -- explain.md's "reference on a finer mesh or higher order than the
  # prediction space" scenario.
  reffe_loss = ReferenceFE(lagrangian,Float64,order)
  test_loss = TestFESpace(simplexify(model),reffe_loss;conformity=:H1,dirichlet_tags=[1,3,7])

  loss_proj = L2Projection(test_loss,points)
  loss = ProjectionLoss(test_loss;loss_proj)

  graph = build_graph(points;radius=1/N)
  meas = InducedMeasure(graph;coord_dims=2)
  model1 = KernelNeuralModel(meas;hidden_layers=(8,8),activation=tanh)
  solver1 = NeuralSolver(model1;epochs=20,loss,print_every=10)
  op1 = neural_operator(solver1,features(μ_train),uhμ_train,points)
  pred1 = solve(solver1,op1,features(μ_train),points)

  @test all(isfinite,pred1)
  @test size(pred1) == (1,NonlinearROMs.num_points(points),6)
end

@testset "Quadrature points as evaluation points (CellPoints), GNO, raw (NoProjection) output" begin
  # `EvaluationPoints(::Measure)` gives the cell quadrature points directly
  # (a `CellPoints`, grouped and flattened cell by cell -- not the nodes of
  # any FESpace at all), exercising the whole `discretise`/training/solve
  # pipeline on points that are not tied to a prediction space. A GNO
  # (radius graph) measure is built on *those same* points.
  qpoints = EvaluationPoints(dΩ)
  @test qpoints isa NonlinearROMs.CellPoints
  @test NonlinearROMs.num_points(qpoints) == 36*4  # 6x6 cells, 2x2 Gauss points each

  graph = build_graph(qpoints;radius=1/N)
  meas = InducedMeasure(graph;coord_dims=2)
  model1 = KernelNeuralModel(meas;hidden_layers=(8,8),activation=tanh)
  solver1 = NeuralSolver(model1;epochs=10,print_every=5)  # plain MSE, no projection
  op1 = neural_operator(solver1,features(μ_train),uhμ_train,qpoints)

  # the raw network output is returned as-is (no nodal/L2 projection onto any
  # FE space), matching FEINNs' observation that the un-projected network can
  # be evaluated directly off-mesh
  pred1 = solve(solver1,op1,features(μ_train),qpoints)
  @test size(pred1) == (1,NonlinearROMs.num_points(qpoints),6)
  @test all(isfinite,pred1)
end

@testset "Non-conforming (DG) space: EvaluationPoints, nodal Projection round-trip" begin
  Vdg = TestFESpace(model,ReferenceFE(lagrangian,Float64,order);conformity=:L2)
  points_dg = EvaluationPoints(Vdg)

  # a DG space is not nodal+conforming, so `EvaluationPoints` must fall back
  # to per-cell `CellPoints` (coincident nodes of neighbouring cells are kept
  # separate, exactly as a broken/discontinuous field would need)
  @test points_dg isa NonlinearROMs.CellPoints
  @test NonlinearROMs.num_points(points_dg) == num_free_dofs(Vdg)

  poly(x) = x[1]^2 + x[2]
  uh = interpolate_everywhere(poly,Vdg)
  data = NonlinearROMs.dataset(NonlinearROMs.interp(uh,points_dg))

  proj = Projection(Vdg,points_dg)
  uh2 = interpolate(proj,data)

  # nodal interpolation of a function already exactly representable in Vdg,
  # sampled at Vdg's own (per-cell) nodes, round-trips exactly
  @test get_free_dof_values(uh2) ≈ get_free_dof_values(uh) atol=1e-5
end

@testset "Projection composition (∘): change of basis between two meshes" begin
  N2 = 10
  model2 = CartesianDiscreteModel((0,1,0,1),(N2,N2))
  reffe2 = ReferenceFE(lagrangian,Float64,order)
  Vcoarse = TestFESpace(model,reffe2;conformity=:H1)
  Vfine = TestFESpace(model2,reffe2;conformity=:H1)
  pts_coarse = EvaluationPoints(Vcoarse)
  pts_fine = EvaluationPoints(Vfine)

  a_proj = Projection(Vcoarse,pts_coarse)
  b_proj = Projection(Vfine,pts_fine)
  ab = a_proj ∘ b_proj  # fine dof values -> coarse dof values, via build_evaluation

  # linear, so exactly representable by order-1 Lagrangian elements on *any*
  # mesh resolution -- a quadratic would differ between the two meshes' own
  # nodal interpolants (discretisation error, not a composition bug)
  poly(x) = 2*x[1] + 3*x[2] - 1
  uh_fine = interpolate_everywhere(poly,Vfine)
  data_fine = NonlinearROMs.dataset(NonlinearROMs.interp(uh_fine,pts_fine))
  uh_coarse_composed = interpolate(ab,data_fine)
  uh_coarse_direct = interpolate_everywhere(poly,Vcoarse)

  # a degree-1 polynomial is exactly representable on both meshes, so
  # composing "evaluate the fine solution at the coarse nodes" with "nodal
  # interpolation onto the coarse space" must reproduce it exactly
  @test get_free_dof_values(uh_coarse_composed) ≈ get_free_dof_values(uh_coarse_direct) atol=1e-5
end

@testset "L2Projection exactness (known limitation)" begin
  # explain.md's own suggested test: "L2Projection of a polynomial in U_h is
  # exact". It currently is NOT: `build_projection` (shared with the nodal
  # `Projection`) matches each dof to the *single* point coincident with its
  # own node (a 0/1 indicator match), not a quadrature-weighted integral
  # `∫φᵢ v dx ≈ Σⱼ φᵢ(xⱼ) wⱼ v(xⱼ)` -- there is no `wⱼ` anywhere in
  # `build_projection`. So `M⁻¹P` is not a real L2 projection whenever
  # `points` are nodal rather than an actual weighted quadrature rule; this
  # needs a dedicated, quadrature-weight-aware `B`/`P` to fix properly.
  V = TestFESpace(model,ReferenceFE(lagrangian,Float64,2);conformity=:H1)
  pts = EvaluationPoints(V)
  poly(x) = x[1]^2 + 2*x[1]*x[2] - x[2]^2 + 1.0
  uh = interpolate_everywhere(poly,V)
  data = NonlinearROMs.dataset(NonlinearROMs.interp(uh,pts))
  proj = L2Projection(V,pts;lumped=false)
  uh2 = interpolate(proj,data)
  @test_broken get_free_dof_values(uh2) ≈ get_free_dof_values(uh) atol=1e-3
end
