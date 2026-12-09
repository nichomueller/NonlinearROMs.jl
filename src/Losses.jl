abstract type LossCache end

struct EnergyLossCache{A<:AbstractVector,B<:AbstractVector} <: LossCache
  rows::A
  cols::A
  vals::B
end

function LossCache(rows::AbstractVector,cols::AbstractVector,vals::AbstractVector)
  EnergyLossCache(rows,cols,vals)
end

function LossCache(space::FESpace;style=H1())
  X = assemble_extended_operator(style,space)
  rows,cols,vals = findnz(X)
  EnergyLossCache(rows,cols,vals)
end

"""
    struct SBMEnergyLossCache{A,B,T} <: LossCache
      rows::A
      cols::A
      vals::B
      points::A
      channel::Int
      feature::Int
      scale::T
      shift::T
    end

Norm `‖e‖²_α = eᵀ X(α) e` with a per-sample, cell-wise constant weight α (e.g. the
SBM weights): `X(α) = Σ_c α_c X_c`, where `X_c` are the unweighted element matrices
of `style` (`L2()`, `H1()`, or an `EnergyNorm`). The entries are stored unassembled
(`rows`, `cols`, `vals`, one per local entry of every cell) together with
`points`, the id of an evaluation point inside the entry's cell, so that α is read
from the network inputs `x` of the batch at training time:

- `channel` is the row of `x` holding α: the coordinates come first in `x`, so
  `channel = dimension(points) + feature`, with `feature` the position of α among the
  input features;
- `scale`, `shift` undo the input normalisation of that channel,
  `α = scale*x[channel,...] + shift` (set when the loss is moved to the device, see
  `_to_device_loss`).

α being read per sample from its own inputs, the batches can be of any size and
shuffled. Requires `CellPoints` (one α value per cell) and no point subsampling.
"""
struct SBMEnergyLossCache{A<:AbstractVector,B<:AbstractVector,T<:Real} <: LossCache
  rows::A
  cols::A
  vals::B
  points::A
  channel::Int
  feature::Int
  scale::T
  shift::T
end

function SBMEnergyLossCache(
  space::SingleFieldFESpace,
  points::EvaluationPoints,
  feature::Integer;
  style=H1()
  )

  @notimplementedif !isa(points,CellPoints) "α must be read from points lying in a single cell: use CellPoints"
  form = RBSteady.get_form(style,space,space)
  dc = form(get_trial_fe_basis(space),get_fe_basis(space))
  trians = get_domains(dc)
  cellmats,cellrows,cellcols = collect_cell_matrix(space,space,dc)

  nf = num_free_dofs(space)
  rows = Int[]
  cols = Int[]
  vals = TData[]
  pids = Int[]
  for (trian,cmats,crows,ccols) in zip(trians,cellmats,cellrows,cellcols)
    @notimplementedif num_cell_dims(trian) != dimension(points) "only volume terms can be weighted cell-wise"
    cellpids = _cell_to_point_ids(trian,points)
    cachem = array_cache(cmats)
    cacher = array_cache(crows)
    cachec = array_cache(ccols)
    for cell in eachindex(cmats)
      mat = getindex!(cachem,cmats,cell)
      rs = getindex!(cacher,crows,cell)
      cs = getindex!(cachec,ccols,cell)
      cpids = cellpids[cell]
      @check !isempty(cpids) "cell $cell of the loss space contains no evaluation point"
      pid = first(cpids)
      for j in eachindex(cs), i in eachindex(rs)
        # Dirichlet DoFs: the projected prediction and target share the same
        # Dirichlet values, so the error vanishes there
        (rs[i] < 0 || cs[j] < 0 || iszero(mat[i,j])) && continue
        push!(rows,_to_mf_dof(rs[i],nf))
        push!(cols,_to_mf_dof(cs[j],nf))
        push!(vals,TData(mat[i,j]))
        push!(pids,pid)
      end
    end
  end

  channel = dimension(points) + feature
  SBMEnergyLossCache(rows,cols,vals,pids,channel,Int(feature),one(TData),zero(TData))
end

"""
    struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: AbstractLossFunction
      loss_projection::A 
      neural_loss_projection::B
      metadata::C
    end
"""
struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: AbstractLossFunction
  loss_projection::A
  neural_loss_projection::B
  metadata::C
  function ProjectionLoss(
    loss_projection::NeuralProjection,
    neural_loss_projection::NeuralProjection,
    metadata
    )
    
    lp = traceable(loss_projection)
    nlp = traceable(neural_loss_projection)
    A = typeof(lp)
    B = typeof(nlp)
    C = typeof(metadata)
    new{A,B,C}(lp,nlp,metadata)
  end
end

function ProjectionLoss(
  loss_projection::NeuralProjection,
  neural_loss_projection::NeuralProjection;
  kwargs...
  )

  metadata = nothing
  ProjectionLoss(loss_projection,neural_loss_projection,metadata)
end

function ProjectionLoss(
  loss_projection::NeuralProjection,
  neural_loss_projection::NeuralProjection,
  space::FESpace;
  kwargs...
  )

  for proj in (loss_projection,neural_loss_projection)
    if isa(proj,LinearProjection)
      @check _is_compatible(space,proj.space)
    end
  end
  metadata = LossCache(space;kwargs...)
  ProjectionLoss(loss_projection,neural_loss_projection,metadata)
end

function ProjectionLoss(
  args...;
  loss_projection::NeuralProjection=Projection(),
  neural_loss_projection::NeuralProjection=Projection(),
  kwargs...
  )

  ProjectionLoss(loss_projection,neural_loss_projection,args...;kwargs...)
end

function SBMProjectionLoss(
  loss_projection::NeuralProjection,
  neural_loss_projection::NeuralProjection,
  space::FESpace;
  weight_feature=1,
  kwargs...
  )

  for proj in (loss_projection,neural_loss_projection)
    if isa(proj,LinearProjection)
      @check _is_compatible(space,proj.space)
    end
  end
  
  msg = "a weighted norm needs the evaluation points of the loss projection"
  @check isa(loss_projection,LinearProjection) msg
  metadata = SBMEnergyLossCache(space,loss_projection.points,weight_feature;kwargs...)
  ProjectionLoss(loss_projection,neural_loss_projection,metadata)
end

function SBMProjectionLoss(
  args...;
  loss_projection::NeuralProjection=Projection(),
  neural_loss_projection::NeuralProjection=Projection(),
  kwargs...
  )

  SBMProjectionLoss(loss_projection,neural_loss_projection,args...;kwargs...)
end

const ProjectionEnergyLoss{A<:NeuralProjection,B<:NeuralProjection} = ProjectionLoss{A,B,<:LossCache}

const SBMProjectionEnergyLoss{A<:NeuralProjection,B<:NeuralProjection} = ProjectionLoss{A,B,<:SBMEnergyLossCache}

function (loss::SBMProjectionEnergyLoss)(model::AbstractLuxLayer,ps,st,(x,y))
  ŷ,stₙ = model(x,ps,st)
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  @check size(projection_ŷ) == size(y) "projected prediction of size $(size(projection_ŷ)) does not match the target of size $(size(y))"
  projection_e = projection_ŷ .- y
  return _energy_mul(projection_e,loss.metadata,x),stₙ,(;)
end

# must defer to unsafe_apply_loss to avoid check on size of y and ŷ
(loss::ProjectionLoss)(ŷ,y) = Lux.unsafe_apply_loss(loss,ŷ,y)

function Lux.unsafe_apply_loss(loss::ProjectionLoss,ŷ,y)
  projection_y = y # project(loss.loss_projection,y) this should be run before the training
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  Lux.unsafe_apply_loss(MSELoss(),projection_ŷ,projection_y)
end

function Lux.unsafe_apply_loss(loss::ProjectionEnergyLoss,ŷ,y)
  projection_y = y # project(loss.loss_projection,y) this should be run before the training
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  @check size(projection_ŷ) == size(projection_y) "projected prediction of size $(size(projection_ŷ)) does not match the target of size $(size(projection_y))"
  projection_e = projection_ŷ .- projection_y
  _energy_mul(projection_e,loss.metadata)
end

# physics-informed

struct PhysicsInformedLoss{A<:AbstractLossFunction,B<:Function,C<:Real} <: AbstractLossFunction
  loss::A
  physical_loss::B
  λ::C
end

function PhysicsInformedLoss(
  op::ParamFEOperator,
  loss::AbstractLossFunction,
  μ::AbstractRealisation;
  λ=1.0
  )

  physical_loss = get_physical_loss(op,loss,μ)
  PhysicsInformedLoss(loss,physical_loss,λ)
end

function Lux.unsafe_apply_loss(loss::PhysicsInformedLoss,ŷ,y)
  Lux.unsafe_apply_loss(loss.loss,ŷ,y) + loss.λ * loss.physical_loss(ŷ)
end

(loss::PhysicsInformedLoss)(ŷ,y) = loss.loss(ŷ,y) + loss.λ * loss.physical_loss(ŷ)

function get_physical_loss(op::ParamFEOperator,loss::AbstractLossFunction,args...;kwargs...)
  proj = Projection(get_trial(op))
  get_physical_loss(op,proj,args...;kwargs...)
end

function get_physical_loss(op::ParamFEOperator,loss::ProjectionLoss,args...;kwargs...)
  get_physical_loss(op,loss.neural_loss_projection,args...;kwargs...)
end

function get_physical_loss(
  op::ParamFEOperator,
  proj::LinearProjection,
  μ::AbstractRealisation;
  kwargs...
  )
  
  @abstractmethod
end

function get_physical_loss(
  op::ParamFEOperator,
  proj::LinearProjection,
  μ::Realisation;
  kwargs...
  )

  trial = get_trial(op)
  dΩ = get_measure(trial)
  v = get_fe_basis(trial)
  res = get_res(op)
  err(u) = meanₚ(sum(∫(u⋅u)dΩ))
  function physical_loss(ŷ)
    ŷh = interpolate(proj,ŷ)
    rh = res(μ,v,ŷh)
    err(rh)
  end
  return physical_loss
end

function get_physical_loss(
  op::TransientParamFEOperator,
  proj::LinearProjection,
  r::TransientRealisation;
  step::Integer
  )

  μ = get_params(r)
  t = get_times(r)
  count = Ref(1)
  trial = get_trial(op)
  dΩ = get_measure(trial)
  v = get_fe_basis(trial)
  res = get_res(op)
  err(u) = meanₚ(sum(∫(u⋅u)dΩ))
  function physical_loss(ŷ)
    tstep = get_tstep(t,count[],step)
    ŷh = interpolate(proj,ŷ)
    rh = res(μ,tstep,v,ŷh)
    count[] += step
    err(rh)
  end
  return physical_loss
end

function get_measure(V)
  Ω = get_triangulation(V)
  order = get_polynomial_order(V)
  Measure(Ω,2*order)
end

meanₚ(a) = a
meanₚ(a::ParamBlock) = mean(a.data)

function _energy_mul(err,metadata::EnergyLossCache)
  @unpack rows,cols,vals = metadata
  D,N,K = size(err)
  sp = (1,K,N*D)
  w = reshape(vals,1,1,length(vals))
  perr = reshape(permutedims(err,(3,2,1)),sp)
  perr′ = gather(perr,cols)
  Xperr = scatter(+,perr′ .* w,rows;dstsize=sp)
  return sum(perr .* Xperr) / K
end

function _energy_mul(err,metadata::SBMEnergyLossCache,x)
  @unpack rows,cols,vals,points,channel,scale,shift = metadata
  D,N,K = size(err)
  sp = (1,K,N*D)
  # α at the entries' cells, per sample, back to its unnormalised values
  xα = permutedims(x[channel:channel,:,:],(1,3,2)) # (1,K,npoints)
  α = gather(xα,points) .* scale .+ shift           # (1,K,nentries)
  w = reshape(vals,1,1,:) .* α
  perr = reshape(permutedims(err,(3,2,1)),sp)
  perr′ = gather(perr,cols)
  Xperr = scatter(+,perr′ .* w,rows;dstsize=sp)
  return sum(perr .* Xperr) / K
end

get_tstep(tgrid,count::Integer,step::Integer) = tgrid[count:count+step-1]

_is_compatible(f::FESpace,g::FESpace) = f === g 
_is_compatible(f::AbstractTrialFESpace,g::FESpace) = _is_compatible(get_fe_space(f),g)
_is_compatible(f::FESpace,g::AbstractTrialFESpace) = _is_compatible(f,get_fe_space(g))
_is_compatible(f::AbstractTrialFESpace,g::AbstractTrialFESpace) = _is_compatible(get_fe_space(f),get_fe_space(g))