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
    isa(proj,NoProjection) && continue
    @check _is_compatible(space,get_space(proj))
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
  return apply_batch_loss(loss,ŷ,y,w),stₙ,(;)
end

# loss of a batch, given the values `w` selected by `batch_values` for its samples
apply_batch_loss(loss,ŷ,y,::Nothing) = loss(ŷ,y)

function apply_batch_loss(loss::BatchProjectionEnergyLoss,ŷ,y,w)
  projection_y = y # already projected, see `project_targets`
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  @check size(projection_ŷ) == size(projection_y) "projected prediction of size $(size(projection_ŷ)) does not match the target of size $(size(y))"
  projection_e = projection_ŷ .- projection_y
  @unpack rows,cols = loss.metadata
  _energy_mul(projection_e,rows,cols,w)
end

# values the loss needs for the samples `index` of a batch (on the host)
batch_values(loss,index) = nothing

function batch_values(loss::ParamProjectionEnergyLoss,index)
  _select_samples(get_all_data(loss.metadata.vals),index)
end

# loss seen by the compiled training step: the sample-dependent values are removed, as
# they come with each batch
step_loss(loss) = loss

function step_loss(loss::ParamProjectionEnergyLoss)
  @unpack rows,cols = loss.metadata
  ProjectionLoss(loss.loss_projection,loss.neural_loss_projection,BatchEnergyLossCache(rows,cols))
end

function Lux.unsafe_apply_loss(loss::Union{ParamProjectionEnergyLoss,BatchProjectionEnergyLoss},ŷ,y)
  @notimplemented "a parametric energy loss needs the norm values of the batch: call it as loss(model,ps,st,(x,y,w))"
end

# must defer to unsafe_apply_loss to avoid check on size of y and ŷ
(loss::ProjectionLoss)(ŷ,y) = Lux.unsafe_apply_loss(loss,ŷ,y)

function Lux.unsafe_apply_loss(loss::ProjectionLoss,ŷ,y)
  projection_y = y # already projected, see `project_targets`
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  Lux.unsafe_apply_loss(MSELoss(),projection_ŷ,projection_y)
end

function Lux.unsafe_apply_loss(loss::ProjectionEnergyLoss,ŷ,y)
  projection_y = y # already projected, see `project_targets`
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  @check size(projection_ŷ) == size(projection_y) "projected prediction of size $(size(projection_ŷ)) does not match the target of size $(size(projection_y))"
  projection_e = projection_ŷ .- projection_y
  _energy_mul(projection_e,loss.metadata)
end

# physics-informed

"""
    struct ResidualLossCache{A,B,C,D,E} <: LossCache
      projection::A
      rows::B
      cols::B
      jacobian::C
      residual::C
      riesz::D
      scaling::E
      ndofs::Int
    end

Residual `r(μ) = A(μ)u + r₀(μ)` of a linear problem on the free DoFs, assembled offline
for every training parameter:

- `projection`: triplets `(rows,cols,vals)` of the map from point values to free DoFs;
- `rows`,`cols`: sparsity pattern of `A`, common to all the parameters;
- `jacobian`: nonzero values of `A`, of size `(nnz,nparams)`;
- `residual`: `r₀(μ)`, the residual at zero free values, of size `(ndofs,nparams)`. It
  holds the forcing (with a minus sign) and the lifting of the Dirichlet data;
- `riesz`: `L⁻ᵀ`, where `LLᵀ` is the Riesz matrix, or `nothing` for the `ℓ²` norm;
- `scaling`: `(scale,shift)` that brings the network output back to physical units;
- `ndofs`: number of free DoFs.

`jacobian` and `residual` are `nothing` in the compiled training step, where their values
are passed along with each batch.
"""
struct ResidualLossCache{A,B,C,D,E} <: LossCache
  projection::A
  rows::B
  cols::B
  jacobian::C
  residual::C
  riesz::D
  scaling::E
  ndofs::Int
end

"""
    struct PhysicsInformedLoss{A<:AbstractLossFunction,B<:ResidualLossCache} <: AbstractLossFunction
      loss::A
      metadata::B
      λ::TData
    end

    PhysicsInformedLoss(op,loss,μ,points::EvaluationPoints;λ=1.0,style=H1(),riesz_projector)
    PhysicsInformedLoss(op,loss,μ,projection::LinearProjection;kwargs...)

Data loss `loss` plus `λ` times the batch average of `r(μ)ᵀX⁻¹r(μ)`, where `r(μ) = A(μ)u-f(μ)`
is the residual of the linear steady problem `op`, and `X` is the `riesz_projector`: a
symmetric positive definite matrix (by default, the norm matrix of `style`), or `I` for the
`ℓ²` norm of the residual.

`μ` must be the training parameters, in the order of the training samples. The network
output, sampled at `points`, is interpolated onto the FE space of `op`, with the Dirichlet
data imposed strongly. The residual is computed in physical units.

`X⁻¹` is stored as a dense triangular factor, of size (number of free DoFs)².
"""
struct PhysicsInformedLoss{A<:AbstractLossFunction,B<:ResidualLossCache} <: AbstractLossFunction
  loss::A
  metadata::B
  λ::TData
end

function PhysicsInformedLoss(
  op::ParamFEOperator,
  loss::AbstractLossFunction,
  μ::AbstractRealisation,
  points::EvaluationPoints;
  kwargs...
  )

  @notimplementedif isa(get_test(op),MultiFieldFESpace) "Only single-field problems are supported"
  PhysicsInformedLoss(op,loss,μ,Projection(get_test(op),points);kwargs...)
end

function PhysicsInformedLoss(
  op::ParamFEOperator,
  loss::AbstractLossFunction,
  μ::AbstractRealisation,
  projection::LinearProjection;
  λ=1.0,
  kwargs...
  )

  metadata = ResidualLossCache(op,projection,μ;kwargs...)
  PhysicsInformedLoss(loss,metadata,TData(λ))
end

function ResidualLossCache(
  op::ParamFEOperator,
  projection::LinearProjection,
  μ::AbstractRealisation;
  kwargs...
  )

  @notimplemented """
  Only linear steady problems are supported: their residual A(μ)u-f(μ) can be assembled
  offline, whereas a nonlinear residual must be evaluated at every training step.
  """
end

function ResidualLossCache(
  op::ParamFEOperator{LinearParamEq},
  projection::LinearProjection,
  μ::Realisation;
  style=H1(),
  riesz_projector=assemble_extended_operator(style,op)
  )

  test = get_test(op)
  @notimplementedif isa(test,MultiFieldFESpace) "Only single-field problems are supported"
  @check _is_compatible(test,get_space(projection)) "The projection must be onto the FE space of the operator"

  nlop = parameterise(get_algebraic_operator(op),μ)
  x = zero_initial_guess(nlop)
  rows,cols,vals = findnz(Algebra.jacobian(nlop,x))
  # residual at zero free values: -f(μ) plus the contribution of the Dirichlet data
  r₀ = Algebra.residual(nlop,x)

  # the free DoFs come first, see `build_projection`
  nfdofs = num_free_dofs(test)
  P = sparse(get_projection(projection))[1:nfdofs,:]
  prows,pcols,pvals = findnz(P)

  ResidualLossCache(
    (prows,pcols,TData.(pvals)),
    rows,
    cols,
    TData.(get_all_data(vals)),
    TData.(get_all_data(r₀)),
    _riesz_factor(riesz_projector,nfdofs),
    nothing,
    nfdofs
  )
end

function (loss::PhysicsInformedLoss)(model::AbstractLuxLayer,ps,st,(x,y,w))
  ŷ,stₙ = model(x,ps,st)
  return apply_batch_loss(loss,ŷ,y,w),stₙ,(;)
end

function apply_batch_loss(loss::PhysicsInformedLoss,ŷ,y,(w,A,r₀))
  apply_batch_loss(loss.loss,ŷ,y,w) + loss.λ * _residual_energy(loss.metadata,ŷ,A,r₀)
end

function batch_values(loss::PhysicsInformedLoss,index)
  @unpack jacobian,residual = loss.metadata
  (batch_values(loss.loss,index),_select_samples(jacobian,index),_select_samples(residual,index))
end

function step_loss(loss::PhysicsInformedLoss)
  m = loss.metadata
  metadata = ResidualLossCache(m.projection,m.rows,m.cols,nothing,nothing,m.riesz,m.scaling,m.ndofs)
  PhysicsInformedLoss(step_loss(loss.loss),metadata,loss.λ)
end

function Lux.unsafe_apply_loss(loss::PhysicsInformedLoss,ŷ,y)
  @notimplemented "a physics-informed loss needs the residual values of the batch: call it as loss(model,ps,st,(x,y,w))"
end

(loss::PhysicsInformedLoss)(ŷ,y) = Lux.unsafe_apply_loss(loss,ŷ,y)

# the network is trained on normalised outputs: the residual needs the normalisation to
# recover the physical ones
set_scaling(loss,stats) = loss

function set_scaling(loss::PhysicsInformedLoss,stats::Normalisation)
  m = loss.metadata
  scaling = map(a -> reshape(TData.(a),:,1,1),_scale_and_shift(stats.output_score))
  metadata = ResidualLossCache(m.projection,m.rows,m.cols,m.jacobian,m.residual,m.riesz,scaling,m.ndofs)
  PhysicsInformedLoss(loss.loss,metadata,loss.λ)
end

# batch average of r'*X⁻¹*r, with r = A*u + r₀.
# ŷ: (D,N,K) normalised point values; A: (1,K,nnz); r₀: (1,K,ndofs)
function _residual_energy(metadata::ResidualLossCache,ŷ,A,r₀)
  @unpack projection,rows,cols,riesz,scaling,ndofs = metadata
  scale,shift = scaling
  prows,pcols,pvals = projection
  K = size(ŷ,3)
  û = _dofs_last(ŷ .* scale .+ shift)
  u = _coo_mul(û,prows,pcols,reshape(pvals,1,1,:),ndofs)
  r = _coo_mul(u,rows,cols,A,ndofs) .+ r₀
  return sum(abs2,_apply_riesz(riesz,reshape(r,K,ndofs))) / K
end

_apply_riesz(::Nothing,r) = r
_apply_riesz(riesz,r) = r * riesz

# with X = LLᵀ, r'*X⁻¹*r = |L⁻¹r|²; the samples are stored by rows, hence the transpose
function _riesz_factor(X::AbstractMatrix,ndofs::Int)
  @check size(X,1) == size(X,2) >= ndofs "The Riesz matrix must be defined on (at least) the free DoFs"
  Xff = Matrix(X[1:ndofs,1:ndofs])
  @check Xff ≈ Xff' "The Riesz matrix must be symmetric"
  L = cholesky(Symmetric(Xff)).L
  TData.(Matrix(inv(L)'))
end

function _riesz_factor(X::UniformScaling,ndofs::Int)
  @check isone(X.λ) "Use the weight λ of the loss to scale the residual"
  nothing
end

# values of the samples `index`, from size (n,nsamples) to size (1,K,n)
function _select_samples(vals::AbstractMatrix,index)
  TData.(reshape(permutedims(vals[:,index]),1,length(index),:))
end

function _energy_mul(err,metadata::EnergyLossCache)
  @unpack rows,cols,vals = metadata
  w = reshape(vals,1,1,length(vals))
  _energy_mul(err,rows,cols,w)
end

# w: norm matrix values, of size (1,1,nnz) (same norm for every sample) or
# (1,K,nnz) (one norm per sample of the batch)
function _energy_mul(err,rows,cols,w)
  perr = _dofs_last(err)
  Xperr = _coo_mul(perr,rows,cols,w,size(perr,3))
  return sum(perr .* Xperr) / size(err,3)
end

# (D,N,K) → (1,K,D*N). The DoFs are numbered as in `project`: the first dimension of `a`
# runs fastest
function _dofs_last(a)
  D,N,K = size(a)
  reshape(permutedims(a,(3,1,2)),(1,K,D*N))
end

# product of a sparse matrix with n rows, given by its triplets, and the K vectors stored
# in x, of size (1,K,ncols). w has size (1,1,nnz) (same matrix for every sample) or (1,K,nnz)
# (one matrix per sample). Indexed operations are used since they can be traced
function _coo_mul(x,rows,cols,w,n::Int)
  scatter(+,gather(x,cols) .* w,rows;dstsize=(1,size(x,2),n))
end

_is_compatible(f::FESpace,g::FESpace) = @notimplemented
_is_compatible(f::SingleFieldFESpace,g::SingleFieldFESpace) = f === g 
_is_compatible(f::AbstractTrialFESpace,g::FESpace) = _is_compatible(get_fe_space(f),g)
_is_compatible(f::FESpace,g::AbstractTrialFESpace) = _is_compatible(f,get_fe_space(g))
_is_compatible(f::AbstractTrialFESpace,g::AbstractTrialFESpace) = _is_compatible(get_fe_space(f),get_fe_space(g))