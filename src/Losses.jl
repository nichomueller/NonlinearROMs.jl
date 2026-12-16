# caches 

"""
    struct ResidualLossCache{A,B,C,D}
      projection::A
      jacobian::B
      residual::C
      normalisation::D
    end

Residual `r(μ) = A(μ)u + r₀(μ)` of a linear problem on the free DoFs, assembled offline
for every training parameter:

- `projection`: a `TraceableRieszProjection`, made of the map from point values to free
  DoFs and of `L⁻ᵀ`, where `LLᵀ` is the Riesz matrix restricted to the free DoFs;
- `jacobian`: `A(μ)`, as a `TraceableSparseMatrix` with values of size `(nnz,nparams)`;
- `residual`: `r₀(μ)`, the residual at zero free values, of size `(ndofs,nparams)`. It
  holds the forcing (with a minus sign) and the lifting of the Dirichlet data;
- `normalisation`: `(scale,shift)`, of size `(D,1,1)` each, that bring the network output
  back to physical units. It is `nothing` until the normalisation of the training data is
  known, see [`set_normalisation`](@ref).

The values of `jacobian` and `residual` depend on the sample: they are passed along with
each batch, see [`batch_values`](@ref).
"""
struct ResidualLossCache{A,B,C,D}
  projection::A
  jacobian::B
  residual::C
  normalisation::D
end

function ResidualLossCache(
  op::ParamFEOperator,
  projection::NeuralProjection,
  μ::AbstractRealisation;
  kwargs...
  )

  @notimplemented """
  Only linear steady problems are supported: their residual A(μ)u-f(μ) can be assembled
  offline, whereas a nonlinear residual must be evaluated at every training step.
  """
end

function ResidualLossCache(
  op::ParamFEOperator,
  projection::LinearProjection,
  μ::AbstractRealisation;
  style=H1()
  )

  rproj = RieszProjection(projection;style)
  ResidualLossCache(op,rproj,μ)
end

function ResidualLossCache(
  feop::ParamFEOperator{LinearParamEq},
  projection::RieszProjection,
  μ::Realisation
  )

  test = get_test(feop)
  @notimplementedif isa(test,MultiFieldFESpace) "Only single-field problems are supported"
  @check _is_compatible(test,get_space(projection)) "The projection must be onto the FE space of the operator"

  op = get_algebraic_operator(feop)
  nlop = parameterise(op,μ)
  x = zero_initial_guess(nlop)

  jac = Algebra.jacobian(nlop,x)
  res = Algebra.residual(nlop,x)

  # the free DoFs come first, see `build_projection`
  nfdofs = num_free_dofs(test)
  fproj = sparse(get_projection(projection))[1:nfdofs,:]
  riesz = TraceableProjection(projection).riesz # restricted to the free DoFs
  tproj = TraceableRieszProjection(TraceableProjection(traceable(fproj),nothing),riesz)

  ResidualLossCache(tproj,traceable(jac),traceable(get_all_data(res)),nothing)
end

# losses

"""
    abstract type NeuralLoss <: AbstractLossFunction end

Loss evaluated batch by batch. A batch is `(x,y)`, or `(x,y,w)` when the loss needs
values that depend on the samples of the batch (e.g. a parametric norm matrix, or the
residual of a parametric problem); `w` is selected on the host by [`batch_values`](@ref)
and passed to [`batch_loss`](@ref).
"""
abstract type NeuralLoss <: AbstractLossFunction end

function (loss::NeuralLoss)(model::AbstractLuxLayer,ps,st,(x,y,w...))
  ŷ,stₙ = model(x,ps,st)
  return batch_loss(loss,ŷ,y,w...),stₙ,(;)
end

# must defer to unsafe_apply_loss to avoid the check on the sizes of y and ŷ
(loss::NeuralLoss)(ŷ,y) = Lux.unsafe_apply_loss(loss,ŷ,y)

"""
    batch_loss(loss,ŷ,y[,w])

Loss of a batch, given the values `w` that [`batch_values`](@ref) selected for its samples
"""
batch_loss(loss,ŷ,y) = loss(ŷ,y)

function batch_loss(loss,ŷ,y,w)
  @notimplementedif !isnothing(w) "$(nameof(typeof(loss))) does not take values per batch"
  loss(ŷ,y)
end

"""
    batch_values(loss,index)

Values that `loss` needs for the samples `index` of a batch, or `nothing`. They are
selected on the host, and moved to the device with the batch.
"""
batch_values(a,index) = nothing
batch_values(a::TraceableSparseMatrix,index) = _select_samples(a.vals,index)

"""
    num_sample_values(loss) -> Union{Int,Nothing}

Number of samples for which `loss` stores values, or `nothing` if they do not depend on
the sample
"""
num_sample_values(a) = nothing
num_sample_values(a::TraceableSparseMatrix) = _num_samples(a.vals)

"""
    set_normalisation(loss,stats::Normalisation)

Returns `loss` with the normalisation of the training data, for the losses that need
the network output in physical units
"""
set_normalisation(loss,stats) = loss

"""
    struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: NeuralLoss
      loss_projection::A 
      neural_loss_projection::B
      metadata::C
    end

Squared norm of `project(neural_loss_projection,ŷ) - y`, averaged over the batch, `y`
being the targets projected with `loss_projection`. `metadata` is the norm matrix, as a
`TraceableSparseMatrix` (possibly with one matrix per sample), or `nothing` for the `ℓ²`
norm.
"""
struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: NeuralLoss
  loss_projection::A
  neural_loss_projection::B
  metadata::C
  function ProjectionLoss(
    loss_projection::NeuralProjection,
    neural_loss_projection::NeuralProjection,
    metadata::C
    ) where C
    
    lp = traceable(loss_projection)
    nlp = traceable(neural_loss_projection)
    A = typeof(lp)
    B = typeof(nlp)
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
  style=H1()
  )

  for proj in (loss_projection,neural_loss_projection)
    isa(proj,NoProjection) && continue
    @check _is_compatible(space,get_space(proj))
  end
  metadata = build_extended_operator(style,space) |> traceable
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

function Lux.unsafe_apply_loss(loss::ProjectionLoss,ŷ,y)
  _batch_mul(_projection_error(loss,ŷ,y),loss.metadata)
end

function batch_loss(loss::ProjectionLoss,ŷ,y,w)
  _batch_mul(_projection_error(loss,ŷ,y),loss.metadata,w)
end

batch_values(loss::ProjectionLoss,index) = batch_values(loss.metadata,index)
num_sample_values(loss::ProjectionLoss) = num_sample_values(loss.metadata)

"""
    struct PhysicsInformedLoss{A<:AbstractLossFunction,B<:ResidualLossCache} <: NeuralLoss
      loss::A
      metadata::B
      λ::TData
    end

    PhysicsInformedLoss(op,loss,μ,points::EvaluationPoints;λ=1.0,style=H1())
    PhysicsInformedLoss(op,loss,μ,projection::NeuralProjection;λ=1.0,kwargs...)

Data loss `loss` plus `λ` times the batch average of `r(μ)ᵀX⁻¹r(μ)`, where `r(μ) = A(μ)u-f(μ)`
is the residual of the linear steady problem `op`, and `X` is the Riesz matrix of the
projection: the norm matrix of `style` when `projection` is a `LinearProjection` (or
`points` are given), or that of a [`RieszProjection`](@ref).

`μ` must be the training parameters, in the order of the training samples. The network
output, sampled at the points of the projection, is interpolated onto the FE space of
`op`, with the Dirichlet data imposed strongly. The residual is computed in physical
units.

`X⁻¹` is stored as a dense triangular factor, of size (number of free DoFs)².
"""
struct PhysicsInformedLoss{A<:AbstractLossFunction,B<:ResidualLossCache} <: NeuralLoss
  loss::A
  metadata::B
  λ::TData
end

function PhysicsInformedLoss(
  op::ParamFEOperator,
  loss::AbstractLossFunction,
  μ::AbstractRealisation,
  projection::NeuralProjection;
  λ=1.0,
  kwargs...
  )

  metadata = ResidualLossCache(op,projection,μ;kwargs...)
  PhysicsInformedLoss(loss,metadata,TData(λ))
end

function PhysicsInformedLoss(
  op::ParamFEOperator,
  loss::AbstractLossFunction,
  μ::AbstractRealisation,
  points::EvaluationPoints;
  kwargs...
  )

  @notimplementedif isa(get_test(op),MultiFieldFESpace) "Only single-field problems are supported"
  proj = Projection(get_test(op),points)
  PhysicsInformedLoss(op,loss,μ,proj;kwargs...)
end

function Lux.unsafe_apply_loss(loss::PhysicsInformedLoss,ŷ,y)
  @notimplemented "a physics-informed loss needs the residual values of the batch: call it as loss(model,ps,st,(x,y,w))"
end

function batch_loss(loss::PhysicsInformedLoss,ŷ,y,(w,A,r₀))
  batch_loss(loss.loss,ŷ,y,w) + loss.λ * _batch_residual(loss.metadata,ŷ,A,r₀)
end

function batch_values(loss::PhysicsInformedLoss,index)
  @unpack jacobian,residual = loss.metadata
  (batch_values(loss.loss,index),batch_values(jacobian,index),_select_samples(residual,index))
end

function num_sample_values(loss::PhysicsInformedLoss)
  ns = size(loss.metadata.residual,2)
  nl = num_sample_values(loss.loss)
  @check isnothing(nl) || nl == ns "The data loss and the residual have different numbers of samples"
  ns
end

function set_normalisation(loss::PhysicsInformedLoss,stats::Normalisation)
  @unpack projection,jacobian,residual = loss.metadata
  normalisation = map(a -> reshape(TData.(a),:,1,1),_scale_and_shift(stats.output_score))
  metadata = ResidualLossCache(projection,jacobian,residual,normalisation)
  PhysicsInformedLoss(set_normalisation(loss.loss,stats),metadata,loss.λ)
end

# utils

function _projection_error(loss::ProjectionLoss,ŷ,y)
  projection_y = y # already projected, see `project_targets`
  projection_ŷ = project(loss.neural_loss_projection,ŷ)
  @check size(projection_ŷ) == size(projection_y) "projected prediction of size $(size(projection_ŷ)) does not match the target of size $(size(projection_y))"
  projection_ŷ .- projection_y
end

# batch average of the squared norm of err, of size (D,N,K). The norm matrix is the
# identity (metadata = nothing) or a sparse matrix, common to all the samples or with
# values w of size (1,K,nnz) for the samples of the batch
_batch_mul(err,::Nothing) = sum(abs2,err) / size(err,3)
_batch_mul(err,metadata,::Nothing) = _batch_mul(err,metadata)

function _batch_mul(err,metadata::TraceableSparseMatrix)
  @notimplementedif isa(metadata.vals,AbstractMatrix) "a parametric norm needs the norm values of the batch: call the loss as loss(model,ps,st,(x,y,w))"
  vals = metadata.vals
  _batch_mul(err,metadata,reshape(vals,1,1,length(vals)))
end

function _batch_mul(err,metadata::TraceableSparseMatrix,w::AbstractArray)
  @unpack rows,cols = metadata
  perr = _dofs_last(err)
  Xperr = _coo_mul(perr,rows,cols,w,size(perr,3))
  sum(perr .* Xperr) / size(err,3)
end

# batch average of r'*X⁻¹*r = |L⁻¹r|², with r = A*u + r₀.
# ŷ: (D,N,K) normalised point values; A: (1,K,nnz); r₀: (1,K,ndofs)
function _batch_residual(metadata::ResidualLossCache,ŷ,A,r₀)
  @unpack projection,jacobian,normalisation = metadata
  K = size(ŷ,3)
  ndofs = size(r₀,3)
  û = _dofs_last(_denormalise(ŷ,normalisation))
  P = projection.projection.projection
  u = _coo_mul(û,P.rows,P.cols,reshape(P.vals,1,1,:),ndofs)
  r = _coo_mul(u,jacobian.rows,jacobian.cols,A,ndofs) .+ r₀
  # the samples are stored by rows: (L⁻¹rₖ)ᵀ = rₖᵀL⁻ᵀ
  return sum(abs2,reshape(r,K,ndofs)*projection.riesz) / K
end

_denormalise(ŷ,(scale,shift)) = ŷ .* scale .+ shift
_denormalise(ŷ,::Nothing) = @notimplemented "The residual needs the normalisation of the training data, see `set_normalisation`"

# (D,N,K) → (1,K,D*N). The DoFs are numbered as in `project`: the first dimension of `a`
# runs fastest
function _dofs_last(a)
  D,N,K = size(a)
  reshape(permutedims(a,(3,1,2)),(1,K,D*N))
end

# product of a sparse matrix with n rows, given by its triplets, and the K vectors stored
# in x, of size (1,K,ncols). w has size (1,1,nnz) (same matrix for every sample) or (1,K,nnz)
# (one matrix per sample). Indexed operations are used since they can be traced
function _coo_mul(x,rows,cols,w,n)
  scatter(+,gather(x,cols) .* w,rows;dstsize=(1,size(x,2),n))
end

# values common to all the samples, of size (1,1,n)
function _select_samples(vals::AbstractVector,index)
  reshape(vals,1,1,:)
end

# values of the samples `index`, from size (n,nsamples) to size (1,K,n)
function _select_samples(vals::AbstractMatrix,index)
  reshape(permutedims(vals[:,index]),1,length(index),:)
end

_num_samples(vals::AbstractVector) = nothing
_num_samples(vals::AbstractMatrix) = size(vals,2)

_is_compatible(f::FESpace,g::FESpace) = @notimplemented
_is_compatible(f::SingleFieldFESpace,g::SingleFieldFESpace) = f === g

for T in (:AbstractTrialFESpace,:SBMFESpace)
  @eval begin
    _is_compatible(f::$T,g::SingleFieldFESpace) = _is_compatible(get_fe_space(f),g)
    _is_compatible(f::SingleFieldFESpace,g::$T) = _is_compatible(f,get_fe_space(g))
    _is_compatible(f::$T,g::$T) = _is_compatible(get_fe_space(f),get_fe_space(g))
  end
end

# (scale,shift) such that the denormalised data is `data .* scale .+ shift`, per channel
for T in (NoRScore,NoZScore,NoMScore)
  @eval _scale_and_shift(::$T) = ([one(TData)],[zero(TData)])
end
_scale_and_shift(score::MScore{<:Number}) = ([score.scale],[zero(score.scale)])
_scale_and_shift(score::MScore) = (score.scale,zero(score.scale))
_scale_and_shift(score::RScore) = (score.upper .- score.lower,score.lower)
_scale_and_shift(score::ZScore) = (score.σ,score.μ)