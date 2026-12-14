using Test
using LinearAlgebra
using Random
using SparseArrays
using Statistics
using Lux
using Gridap
using Gridap.FESpaces
using GridapROMs
using GridapROMs.ParamDataStructures
using GridapROMs.ParamFESpaces
using GridapROMs.ParamSteady
using GridapROMs.RBSteady
using NonlinearROMs

using NonlinearROMs: TData,NormalisationStyle,num_points,num_vertices,num_edges,get_weights,
  get_src_ids,get_edge_weights,get_message_rule,build_operator,build_evaluation,_kv,
  build_model,get_formatter,project

@testset "Kernel Neural Operators" begin

  @testset "InducedMeasures & integration" begin
    model = CartesianDiscreteModel((0,1,0,1),(6,6))
    reffe = ReferenceFE(lagrangian,Float64,1)
    V = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
    points = EvaluationPoints(V)
    N,K = num_points(points),3

    # graph measure: integrating a constant message c over the incoming edges of each node
    # gives c at every node (mean aggregation)
    gmeas = InducedMeasure(build_graph(points;radius=0.35))
    @test gmeas isa GraphMeasure
    @test num_vertices(gmeas) == N
    @test size(get_weights(gmeas)) == (1,N,1)

    D,E = 4,num_edges(gmeas)
    c = 2.75f0
    node_int = integration(fill(c,D,E,K),gmeas)
    @test size(node_int) == (D,N,K)
    @test all(x -> isapprox(x,c;atol=1e-5),node_int)

    # projection measure: with κ ≡ 1 the integral is E*D⁻¹M*v, with E the evaluation at
    # the points of the DoF values, M the mass matrix of the integration space and D its
    # row sums. Each edge j → i carries the DoF value at its source j
    Vint = TestFESpace(model,reffe;conformity=:L2)
    pmeas = InducedMeasure(Projection(Vint,points))
    @test num_vertices(pmeas) == NonlinearROMs.num_dofs(Vint)

    u = rand(TData,1,NonlinearROMs.num_dofs(Vint),K)
    edge_u = u[:,get_src_ids(pmeas),:]
    p_int = integration(edge_u,pmeas)
    @test size(p_int) == (1,N,K)

    M = Matrix(build_operator(Vint;style=L2()))
    Ev = Matrix(build_evaluation(Vint,points))
    DM = Diagonal(1 ./ vec(sum(M;dims=2)))*M
    expected = stack(k -> Ev*DM*u[1,:,k],1:K;dims=2)
    @test p_int ≈ reshape(expected,1,N,K) rtol=1e-4

    # D⁻¹M reproduces constants
    @test all(x -> isapprox(x,c;atol=1e-4),integration(fill(c,1,num_edges(pmeas),K),pmeas))
  end

  @testset "ProjectionLoss vs the FE norms" begin
    model = CartesianDiscreteModel((0,1,0,1),(6,6))
    reffe = ReferenceFE(lagrangian,Float64,1)
    V = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
    Ω = Triangulation(model)
    dΩ = Measure(Ω,2)
    points = EvaluationPoints(V)
    proj = Projection(V,points)
    N,K = num_points(points),3
    nf = num_free_dofs(V)

    # the nodal points list the free DoFs first, then the Dirichlet ones: the point values
    # of an FE function of V are its DoF values
    @test N == NonlinearROMs.num_dofs(V)

    y = rand(TData,1,N,K)
    ŷ = copy(y)
    ŷ[:,1:nf,:] .+= rand(TData,1,nf,K) # error on the free DoFs only
    e = ŷ .- y

    norms = (
      (L2(),eh -> ∫(eh*eh)dΩ),
      (H1(),eh -> ∫(eh*eh + ∇(eh)⋅∇(eh))dΩ)
    )
    for (style,norm2) in norms
      loss = ProjectionLoss(V;loss_projection=proj,style)
      yp = project(proj,y)
      @test size(yp) == (1,NonlinearROMs.num_dofs(V),K)
      @test loss(y,yp) ≈ 0 atol=1e-6

      # eᵀXe, averaged over the samples, is the squared norm of the FE error
      expected = mean(sum(norm2(FEFunction(V,Float64.(e[1,1:nf,k])))) for k in 1:K)
      @test loss(ŷ,yp) ≈ expected rtol=1e-4

      # the Dirichlet DoFs are not part of the norm: an error there is measured in ℓ²
      ŷd = copy(ŷ)
      ŷd[:,nf+1:end,:] .+= 1
      @test loss(ŷd,yp) ≈ expected + (N-nf) rtol=1e-4
    end

    # with no norm, the loss is the sample average of the squared ℓ² norm
    loss_ℓ2 = ProjectionLoss()
    @test loss_ℓ2(ŷ,y) ≈ sum(abs2,e)/K rtol=1e-5
  end

  @testset "Kernel networks, _kv modes & model construction" begin
    model = CartesianDiscreteModel((0,1,0,1),(5,5))
    reffe = ReferenceFE(lagrangian,Float64,1)
    V = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
    points = EvaluationPoints(V)
    gmeas = InducedMeasure(build_graph(points;radius=0.3))
    pmeas = InducedMeasure(Projection(TestFESpace(model,reffe;conformity=:L2),points))

    N = num_points(points)
    in_dims,out_dims,K = 6,1,4
    dummy_in = rand(TData,in_dims,N,K)
    dummy_out = rand(TData,out_dims,N,K)

    # channel-wise (diagonal) and full-matrix kernel products
    din,dout = 8,4
    v_test = rand(TData,din,20,3)
    @test _kv(fill(2.0f0,din,20,3),v_test) ≈ 2.0f0 .* v_test

    k_mat = rand(TData,dout*din,20,3)
    result = _kv(k_mat,v_test)
    @test size(result) == (dout,20,3)
    for e in 1:20, k in 1:3
      @test result[:,e,k] ≈ reshape(k_mat[:,e,k],dout,din) * v_test[:,e,k]
    end

    # every measure, kernel input and kernel product
    for meas in (gmeas,pmeas)
      for fmt in (SpatialKernelFormatter(),FeatureKernelFormatter(),StateKernelFormatter(),FullKernelFormatter())
        for cw in (true,false)
          kno = KernelNeuralModel(
            meas;
            hidden_layers=(8,8,8),
            kernel_layers=(12,),
            channel_wise=cw,
            activation=Lux.gelu,
            formatter=fmt
          )
          chain = build_model(kno,(dummy_in,dummy_out))

          # Lift + 2 KernelNeuralLayers + Project
          @test length(chain.layers) == 4
          @test chain.layers.layer_2.kernel.kernel isa Lux.Chain
          @test chain.layers.layer_4.layer isa Lux.Chain

          ps,st = Lux.setup(Random.default_rng(),chain)
          pred,_ = chain(dummy_in,ps,st)
          @test size(pred) == (out_dims,N,K)
          @test !any(isnan,pred)
        end
      end
    end

    # the solver takes norm_style from the model's formatter
    ns_custom = NormalisationStyle(;output_style=MScoreStyle())
    gno_ns = KernelNeuralModel(gmeas;formatter=FeatureKernelFormatter(;norm_style=ns_custom))
    slv_ns = NeuralSolver(gno_ns;epochs=1,verbose=false)
    @test get_formatter(slv_ns).norm_style.output_style isa MScoreStyle

    # the default kernel_layers scale with hidden_layers (floor 16); an explicit () is affine
    @test KernelNeuralModel(gmeas;hidden_layers=(32,32)).kernel_layers == (32,)
    @test KernelNeuralModel(gmeas;hidden_layers=(8,8)).kernel_layers == (16,)
    @test KernelNeuralModel(gmeas;hidden_layers=(32,32),kernel_layers=()).kernel_layers == ()

    # the samples are independent: a batch gives the same predictions as one sample at a
    # time, with shared or sample-dependent coordinates
    var_feats = rand(TData,in_dims-2,N,K)
    for coords in (repeat(rand(TData,2,N,1),1,1,K),rand(TData,2,N,K)), cw in (true,false)
      sp_in = vcat(coords,var_feats)
      kno_sp = KernelNeuralModel(
        gmeas;
        hidden_layers=(8,8,8),
        channel_wise=cw,
        activation=tanh,
        formatter=SpatialKernelFormatter()
      )
      ch_sp = build_model(kno_sp,(sp_in,dummy_out))
      ps_sp,st_sp = Lux.setup(Random.default_rng(),ch_sp)
      pred_batch,_ = ch_sp(sp_in,ps_sp,st_sp)
      for k in 1:K
        pred_k,_ = ch_sp(sp_in[:,:,k:k],ps_sp,st_sp)
        @test pred_batch[:,:,k:k] ≈ pred_k atol=1e-5
      end
    end

    # MultipleAttentionKernel concatenates the heads along the channels
    att_in_dim = 2*in_dims + 1
    scores_att = (Lux.Dense(att_in_dim => 1),Lux.Dense(att_in_dim => 1))
    values_att = (Lux.Dense(att_in_dim => 4),Lux.Dense(att_in_dim => 4))
    agg_att = Lux.Dense(8 => 6)
    mak = MultipleAttentionKernel(scores_att,values_att,agg_att,gmeas,FeatureKernelFormatter())
    ps_att,st_att = Lux.setup(Random.default_rng(),mak)
    att_in = dummy_in[:,:,1:1]
    att_v = rand(TData,8,N,1)
    (_,z_att),_ = mak((att_in,att_v),ps_att,st_att)
    @test size(z_att) == (6,N,1)
    @test all(isfinite,z_att)

    # layers built on different measures can be chained
    meas_a = InducedMeasure(build_graph(points;radius=0.3);message_rule=PlainMP())
    meas_b = InducedMeasure(build_graph(points;radius=0.3);message_rule=AnchoredMP())
    ch_a = build_model(KernelNeuralModel(meas_a;hidden_layers=(8,8,8),activation=tanh),(dummy_in,dummy_out))
    ch_b = build_model(KernelNeuralModel(meas_b;hidden_layers=(8,8,8),activation=tanh),(dummy_in,dummy_out))
    ch_mix = Lux.Chain(ch_a.layers.layer_1,ch_a.layers.layer_2,ch_b.layers.layer_3,ch_a.layers.layer_4)
    ps_m,st_m = Lux.setup(Random.default_rng(),ch_mix)
    pred_mix,_ = ch_mix(dummy_in,ps_m,st_m)
    (_,v1),_ = ch_mix.layers.layer_1(dummy_in,ps_m.layer_1,st_m.layer_1)
    (_,v2),_ = ch_mix.layers.layer_2((dummy_in,v1),ps_m.layer_2,st_m.layer_2)
    (_,v3),_ = ch_mix.layers.layer_3((dummy_in,v2),ps_m.layer_3,st_m.layer_3)
    pred_ref,_ = ch_mix.layers.layer_4((dummy_in,v3),ps_m.layer_4,st_m.layer_4)
    @test pred_mix ≈ pred_ref atol=1e-5
  end

  @testset "End-to-end training & inference" begin
    pdomain = (1.0,5.0,1.0,5.0)
    pspace = ParamSpace(pdomain)
    model = CartesianDiscreteModel((0,1,0,1),(6,6))
    Ω = Triangulation(model)
    dΩ = Measure(Ω,2)

    a(μ) = x -> μ[1]
    aμ(μ) = parameterise(a,μ)
    f(μ) = x -> μ[2] * sin(π * x[1]) * sin(π * x[2])
    fμ(μ) = parameterise(f,μ)
    g(μ) = x -> 0.0
    gμ(μ) = parameterise(g,μ)

    stiffness(μ,u,v) = ∫(aμ(μ) * ∇(v) ⋅ ∇(u))dΩ
    rhs(μ,v) = ∫(fμ(μ) * v)dΩ

    reffe = ReferenceFE(lagrangian,Float64,1)
    test_space = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags="boundary")
    trial_space = ParamTrialFESpace(test_space,gμ)
    feop = LinearParamFEOperator(rhs,stiffness,pspace,trial_space,test_space)
    fesolver = LinearFESolver(LUSolver())

    μ_train = realisation(pspace;nparams=8,sampling=:halton)
    uh_train = solve(fesolver,feop,μ_train)
    μ_test = realisation(pspace;nparams=3,sampling=:halton,start=9)
    uh_test = solve(fesolver,feop,μ_test)

    points = EvaluationPoints(test_space)
    N = num_points(points)
    features(μ) = FeatureBundle((aμ(μ),fμ(μ)))

    gmeas = InducedMeasure(build_graph(points;radius=0.35))
    gno = KernelNeuralModel(gmeas;hidden_layers=(8,8),activation=tanh)
    solver = NeuralSolver(gno;epochs=5,batch_size=4,verbose=false)
    op = neural_operator(solver,features(μ_train),uh_train,points)

    # the online phase is idempotent
    pred1 = solve(solver,op,features(μ_test),points)
    pred2 = solve(solver,op,features(μ_test),points)
    @test pred1 ≈ pred2

    # mini-batch sizes not dividing the number of samples compile and train, and the seed
    # makes training deterministic
    for bs in (3,5)
      slv_mb = NeuralSolver(gno;epochs=3,batch_size=bs,verbose=false)
      op_mb1 = neural_operator(slv_mb,features(μ_train),uh_train,points;seed=77)
      op_mb2 = neural_operator(slv_mb,features(μ_train),uh_train,points;seed=77)
      pred_mb1 = solve(slv_mb,op_mb1,features(μ_test),points)
      pred_mb2 = solve(slv_mb,op_mb2,features(μ_test),points)
      @test size(pred_mb1) == (1,N,3)
      @test all(isfinite,pred_mb1)
      @test pred_mb1 ≈ pred_mb2
    end

    # dropping the tail samples with partial=false and shuffle=false emits a warning
    slv_drop = NeuralSolver(gno;epochs=1,batch_size=3,verbose=false)
    dummy_dl_data = (rand(TData,2,4,8),rand(TData,1,4,8))
    @test_logs (:warn,r"Dropping") NonlinearROMs.get_data_loader(slv_drop,dummy_dl_data;shuffle=false)

    # kernel inputs, message rules and non-uniform widths
    for (fmt,hlayers) in (
      (SpatialKernelFormatter(),(8,8)),
      (SpatialKernelFormatter(),(8,8,8)),
      (StateKernelFormatter(),(8,8)),
      (FeatureKernelFormatter(),(8,12,8))
    )
      gno_var = KernelNeuralModel(
        InducedMeasure(build_graph(points;radius=0.35);message_rule=PlainMP());
        hidden_layers=hlayers,
        activation=tanh,
        formatter=fmt
      )
      slv_var = NeuralSolver(gno_var;epochs=3,batch_size=0,verbose=false)
      op_var = neural_operator(slv_var,features(μ_train),uh_train,points)
      pred_var = solve(slv_var,op_var,features(μ_test),points)
      @test size(pred_var) == (1,N,3)
      @test all(isfinite,pred_var)
    end

    # projection measure + H¹ ProjectionLoss through the integration space + interpolate
    integr_projection = Projection(TestFESpace(Ω,reffe;conformity=:L2),points)
    loss_projection = RieszProjection(test_space,points;style=H1())
    h1_loss = ProjectionLoss(
      test_space;
      loss_projection,
      neural_loss_projection=loss_projection ∘ integr_projection,
      style=H1()
    )
    pno = KernelNeuralModel(InducedMeasure(integr_projection);hidden_layers=(8,8),activation=tanh)
    psolver = NeuralSolver(pno;epochs=15,batch_size=0,loss=h1_loss,verbose=false)
    pop = neural_operator(psolver,features(μ_train),uh_train,points)
    pred_p = solve(psolver,pop,features(μ_test),points)
    @test size(pred_p) == (1,N,3)
    @test all(isfinite,pred_p)

    pred_uh = interpolate(Projection(trial_space(μ_test),points),pred_p)
    @test size(get_all_data(get_free_dof_values(pred_uh))) == size(get_all_data(get_free_dof_values(uh_test)))
  end

  @testset "replace_measure & module exports" begin
    for sym in names(NonlinearROMs)
      @test isdefined(NonlinearROMs,sym)
    end

    # an operator trained on a coarse mesh is evaluated on a finer one, with the same
    # message rule
    model_c = CartesianDiscreteModel((0,1,0,1),(5,5))
    model_f = CartesianDiscreteModel((0,1,0,1),(8,8))
    reffe = ReferenceFE(lagrangian,Float64,1)
    Vc = TestFESpace(model_c,reffe;conformity=:H1,dirichlet_tags="boundary")
    Vf = TestFESpace(model_f,reffe;conformity=:H1,dirichlet_tags="boundary")
    points_c = EvaluationPoints(Vc)
    points_f = EvaluationPoints(Vf)

    pspace = ParamSpace((1.0,3.0))
    μ = realisation(pspace;nparams=4)
    c(μ) = x -> μ[1]
    cμ(μ) = parameterise(c,μ)
    fb = FeatureBundle((cμ(μ),))

    Ωc = Triangulation(model_c)
    dΩc = Measure(Ωc,2)
    feop_c = LinearParamFEOperator(
      (μ,v) -> ∫(cμ(μ)*v)dΩc,(μ,u,v) -> ∫(∇(v)⋅∇(u))dΩc,
      pspace,ParamTrialFESpace(Vc),Vc
    )
    uh_c = solve(LinearFESolver(LUSolver()),feop_c,μ)

    for rule in (DifferenceMP(),PlainMP(),CompositeMP(),AnchoredMP())
      meas_c = InducedMeasure(build_graph(points_c;radius=0.4);message_rule=rule)
      meas_f = InducedMeasure(build_graph(points_f;radius=0.25);message_rule=rule)
      gno = KernelNeuralModel(meas_c;hidden_layers=(8,8),activation=tanh)
      slv = NeuralSolver(gno;epochs=2,verbose=false)
      op_c = neural_operator(slv,fb,uh_c,points_c)
      op_f = replace_measure(op_c,meas_f)
      @test op_f.chain.layers.layer_2.kernel.measure === meas_f
      @test get_message_rule(op_f.chain.layers.layer_2.kernel.measure) isa typeof(rule)
      pred_f = solve(slv,op_f,fb,points_f)
      @test size(pred_f) == (1,num_points(points_f),4)
      @test all(isfinite,pred_f)
    end
  end
end
