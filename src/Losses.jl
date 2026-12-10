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

const ParamEnergyLossCache{A<:AbstractVector,B<:AbstractParamVector} = EnergyLossCache{A,B}

struct BatchEnergyLossCache{A<:AbstractVector} <: LossCache
  rows::A
  cols::A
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

const ProjectionEnergyLoss{A<:NeuralProjection,B<:NeuralProjection} = ProjectionLoss{A,B,<:LossCache}

const ParamProjectionEnergyLoss{A<:NeuralProjection,B<:NeuralProjection} = ProjectionLoss{A,B,<:ParamEnergyLossCache}

const BatchProjectionEnergyLoss{A<:NeuralProjection,B<:NeuralProjection} = ProjectionLoss{A,B,<:BatchEnergyLossCache}

# due to batching, we cannot store the values of the norm matrix in the loss; instead,
# they are passed along as an additional argument to the neural operator. for this reason,
# we need to extend this method
function (loss::BatchProjectionEnergyLoss)(model::AbstractLuxLayer,ps,st,(x,y,w))
  ŷ,stₙ = model(x,ps,st)
  projection_y = y # project(loss.loss_projection,y) this should be run before the training
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  @check size(projection_ŷ) == size(projection_y) "projected prediction of size $(size(projection_ŷ)) does not match the target of size $(size(y))"
  projection_e = projection_ŷ .- projection_y
  @unpack rows,cols = loss.metadata
  return _energy_mul(projection_e,rows,cols,w),stₙ,(;)
end

function Lux.unsafe_apply_loss(loss::Union{ParamProjectionEnergyLoss,BatchProjectionEnergyLoss},ŷ,y)
  @notimplemented "a parametric energy loss needs the norm values of the batch: call it as loss(model,ps,st,(x,y,w))"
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
  w = reshape(vals,1,1,length(vals))
  _energy_mul(err,rows,cols,w)
end

# w: norm matrix values, of size (1,1,nnz) (same norm for every sample) or
# (1,K,nnz) (one norm per sample of the batch)
function _energy_mul(err,rows,cols,w)
  D,N,K = size(err)
  sp = (1,K,N*D)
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