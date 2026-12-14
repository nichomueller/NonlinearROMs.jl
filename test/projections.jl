using Test
using Gridap
using Gridap.FESpaces
using GridapROMs
using GridapROMs.RBSteady
using NonlinearROMs
using Lux
using LinearAlgebra

import NonlinearROMs: AbstractData, interp, dataset

function test_interpolate(a::LinearProjection,data::AbstractData)
  D,N,K = size(data)
  x = reshape(data,D*N,K)
  nf = num_free_dofs(a.space)
  Px = a.projection * x
  FEFunction(a.space,Px[1:nf,1])
end

function test_interpolate(a::RieszProjection,data::AbstractData)
  test_interpolate(a.projection,data)
end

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

  loss_projection = RieszProjection(test_loss,points)
  loss = ProjectionLoss(test_loss;loss_projection)

  graph = build_graph(points;radius=1/N)
  meas = InducedMeasure(graph)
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
  meas = InducedMeasure(graph)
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
  data = dataset(interp(uh,points_dg))

  proj = Projection(Vdg,points_dg)
  uh2 = test_interpolate(proj,data)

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
  data_fine = dataset(interp(uh_fine,pts_fine))
  uh_coarse_composed = test_interpolate(ab,data_fine)
  uh_coarse_direct = interpolate_everywhere(poly,Vcoarse)

  # a degree-1 polynomial is exactly representable on both meshes, so
  # composing "evaluate the fine solution at the coarse nodes" with "nodal
  # interpolation onto the coarse space" must reproduce it exactly
  @test get_free_dof_values(uh_coarse_composed) ≈ get_free_dof_values(uh_coarse_direct) atol=1e-5
end

@testset "RieszProjection exactness" begin
  # with one space, the L2 projection of the interpolant is the interpolant itself:
  # a polynomial in the space must be reproduced exactly
  V = TestFESpace(model,ReferenceFE(lagrangian,Float64,2);conformity=:H1)
  pts = EvaluationPoints(V)
  poly(x) = x[1]^2 + 2*x[1]*x[2] - x[2]^2 + 1.0
  uh = interpolate_everywhere(poly,V)
  data = dataset(interp(uh,pts))
  proj = RieszProjection(V,pts;lumped=false)
  uh2 = test_interpolate(proj,data)
  @test get_free_dof_values(uh2) ≈ get_free_dof_values(uh) atol=1e-3
end

# moment-based (Raviart-Thomas, Nédélec) spaces: the DoFs are moments on faces/edges and
# cells, the evaluation points are the moment quadrature nodes (CellPoints), and the
# projection is the moment evaluation itself. Since the moments of a function only depend
# on its values at those nodes, sampling a function and projecting must give exactly the
# DoFs Gridap computes when interpolating the same function
function moment_roundtrip(V,f)
  pts = EvaluationPoints(V)
  proj = Projection(V,pts)
  fh = interpolate(f,V)
  fh2 = test_interpolate(proj,dataset(interp(f,pts)))
  fh,fh2,pts
end

@testset "Moment-based spaces: $name, order $k, $(cells)" for (name,reffe_type,conformity) in (
    ("Raviart-Thomas",raviart_thomas,:HDiv),("Nédélec",nedelec,:HCurl)
  ),
  k in (0,1),
  cells in (:quads,:simplices)

  model_m = CartesianDiscreteModel((0,1,0,1),(4,4))
  cells == :simplices && (model_m = simplexify(model_m))
  V = TestFESpace(model_m,ReferenceFE(reffe_type,Float64,k);conformity)

  f(x) = VectorValue(sin(π*x[1])*x[2]^2 + 1,cos(x[1]*x[2]) - x[1])
  fh,fh2,pts = moment_roundtrip(V,f)

  @test pts isa NonlinearROMs.CellPoints
  @test get_free_dof_values(fh2) ≈ get_free_dof_values(fh) rtol=1e-5

  # an arbitrary FE function of V is reproduced as well: its normal (RT) or tangential
  # (Nédélec) traces are single-valued, so the two cells sharing a face/edge give the
  # same moment
  vh = FEFunction(V,rand(num_free_dofs(V)))
  vh2 = test_interpolate(Projection(V,pts),dataset(interp(vh,pts)))
  @test get_free_dof_values(vh2) ≈ get_free_dof_values(vh) rtol=1e-4
end

@testset "Raviart-Thomas with Dirichlet DoFs" begin
  # the free DoFs come first in the projection, the Dirichlet ones after them
  V = TestFESpace(model,ReferenceFE(raviart_thomas,Float64,1);conformity=:HDiv,dirichlet_tags=[5,6])
  f(x) = VectorValue(x[1]*x[2],1 - x[1]^2)
  fh,fh2,pts = moment_roundtrip(V,f)
  @test get_free_dof_values(fh2) ≈ get_free_dof_values(fh) rtol=1e-5

  P = NonlinearROMs.get_projection(Projection(V,pts))
  dv = interpolate_dirichlet(f,V) |> get_dirichlet_dof_values
  @test (P*vec(dataset(interp(f,pts))))[num_free_dofs(V)+1:end] ≈ dv rtol=1e-5
end

@testset "Darcy (RT0 × Q0): field-wise round trip of the solution" begin
  V = TestFESpace(model,ReferenceFE(raviart_thomas,Float64,0);conformity=:HDiv,dirichlet_tags=[5,6])
  Q = TestFESpace(model,ReferenceFE(lagrangian,Float64,0);conformity=:L2)
  U = TrialFESpace(V,VectorValue(0.0,0.0))
  P = TrialFESpace(Q)
  Y = MultiFieldFESpace([V,Q])
  X = MultiFieldFESpace([U,P])

  κinv(x) = 1/(1 + x[1]*x[2]) # inverse permeability
  fsrc(x) = sin(π*x[1])
  a((u,p),(v,q)) = ∫(κinv*(u⋅v) - (∇⋅v)*p + q*(∇⋅u))dΩ
  l((v,q)) = ∫(q*fsrc)dΩ
  uh,ph = solve(AffineFEOperator(a,l,X,Y))

  pts_u = EvaluationPoints(U)
  pts_p = EvaluationPoints(P)
  @test pts_u isa NonlinearROMs.CellPoints
  @test pts_p isa NonlinearROMs.CellPoints
  @test NonlinearROMs.num_points(pts_p) == num_cells(model)

  uh2 = test_interpolate(Projection(U,pts_u),discretise(uh,pts_u))
  ph2 = test_interpolate(Projection(P,pts_p),discretise(ph,pts_p))
  @test get_free_dof_values(uh2) ≈ get_free_dof_values(uh) rtol=1e-4
  @test get_free_dof_values(ph2) ≈ get_free_dof_values(ph) rtol=1e-4

  # the reconstructed flux is still (discretely) mass-conserving
  @test sqrt(sum(∫((∇⋅uh2 - fsrc)*(∇⋅uh2 - fsrc))dΩ)) ≈ sqrt(sum(∫((∇⋅uh - fsrc)*(∇⋅uh - fsrc))dΩ)) rtol=1e-3
end

@testset "RieszProjection ∘ Projection in the $(style) norm" for style in (L2(),H1())
  # Riesz projection onto Va (P1) of the interpolant in Vb (P2), on the same mesh, must
  # solve (uₐ,v)_X = (u_b,v)_X ∀v ∈ Va with X the norm of the projection
  # the coupling matrix needs both spaces on the same triangulation object
  Va = TestFESpace(Ω,ReferenceFE(lagrangian,Float64,1);conformity=:H1)
  Vb = TestFESpace(Ω,ReferenceFE(lagrangian,Float64,2);conformity=:H1)
  pts_b = EvaluationPoints(Vb)
  ab = RieszProjection(Va,EvaluationPoints(Va);style) ∘ Projection(Vb,pts_b)

  poly(x) = x[1]^2 - 2*x[1]*x[2] + 3*x[2]
  ub = interpolate_everywhere(poly,Vb)
  uh2 = test_interpolate(ab,dataset(interp(ub,pts_b)))

  dΩb = Measure(Ω,4)
  form = style isa H1 ? ((u,v) -> ∫(u*v + ∇(u)⋅∇(v))dΩb) : ((u,v) -> ∫(u*v)dΩb)
  ua = solve(AffineFEOperator(form,v -> form(ub,v),TrialFESpace(Va),Va))
  @test get_free_dof_values(uh2) ≈ get_free_dof_values(ua) rtol=1e-4

  # a function already in Va is left untouched
  lin(x) = 2*x[1] - x[2] + 1
  ulin = interpolate_everywhere(lin,Vb)
  ulin2 = test_interpolate(ab,dataset(interp(ulin,pts_b)))
  @test get_free_dof_values(ulin2) ≈ get_free_dof_values(interpolate_everywhere(lin,Va)) rtol=1e-4
end
