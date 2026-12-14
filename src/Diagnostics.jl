"""
    struct DiagnosticLayer{A<:KernelNeuralLayer} <: AbstractLuxLayer
      layer::A
    end

Wraps a trained [`KernelNeuralLayer`](@ref) so that it also reports its latent
fields. It computes the same output from the same parameters and states as
`layer`, and returns in its state an additional `diagnostics` entry containing:

- `v`: the output `σ(W v + K v + b)` of the layer
- `Kv`: the non-local (integral) term
- `Wv`: the pointwise (channel mixing) term

See [`diagnose`](@ref).
"""
struct DiagnosticLayer{A<:KernelNeuralLayer} <: AbstractLuxLayer
  layer::A
end

Lux.initialparameters(rng::AbstractRNG,d::DiagnosticLayer) = Lux.initialparameters(rng,d.layer)
Lux.initialstates(rng::AbstractRNG,d::DiagnosticLayer) = Lux.initialstates(rng,d.layer)

function (d::DiagnosticLayer)((fixed_data,v),ps,st)
  l = d.layer
  (_,Kv),kst = l.kernel((fixed_data,v),ps.kernel,st.kernel)
  sz = size(v)
  Wv = reshape(ps.weights*reshape(v,sz[1],:),l.out_dims,Base.tail(sz)...)
  y = l.activation.(Wv .+ Kv .+ ps.bias)
  return (fixed_data,y),(kernel=kst,diagnostics=(v=y,Kv=Kv,Wv=Wv))
end

"""
    diagnose(op::NeuralOperator) -> NeuralOperator
    diagnose(solver::NeuralSolver,op::NeuralOperator,input,points::EvaluationPoints) -> NamedTuple

Latent space diagnostics of a trained operator. The first method returns `op` with
every [`KernelNeuralLayer`](@ref) wrapped in a [`DiagnosticLayer`](@ref), keeping the
trained parameters, states and normalisation. The second one runs it on `input`
sampled at `points` (as in `solve`), and returns the latent fields `(v,Kv,Wv)` of each
kernel layer, as arrays of size `(channels,points,samples)`.

`input` should be held out from the training; comparing with the diagnostics on the
training inputs tells apart what does not generalise from what was never learned.

```julia
diag = diagnose(solver,op,features(μ),points)
u = discretise(uh,points)
map(branch_ratio,diag)
map(effective_rank,diag)
map(saturation,diag)
map(d -> probe_r2(d,u),diag)
```
"""
diagnose(l::AbstractLuxLayer) = l
diagnose(l::KernelNeuralLayer) = DiagnosticLayer(l)
diagnose(c::Lux.Chain) = Lux.Chain(map(diagnose,c.layers))

function diagnose(op::NeuralOperator)
  NeuralOperator(diagnose(op.chain),op.parameters,op.states,op.stats)
end

function diagnose(solver::NeuralSolver,op::NeuralOperator,input,points)
  dop = diagnose(op)
  data = fetch_data_from_stats(solver,input,points,op.stats)
  _,st = dop.chain(data,dop.parameters,dop.states)
  layers = filter(k -> haskey(st[k],:diagnostics),keys(st))
  @check !isempty(layers) "The operator has no kernel layers to diagnose"
  d = NamedTuple{layers}(map(k -> st[k].diagnostics,layers))
  (
    Branch_Ratio = map(branch_ratio,d),
    Effective_Rank = map(effective_rank,d),
    Saturation = map(saturation,d)
  )
end

function diagnose(solver::NeuralSolver,op::NeuralOperator,input,output,points)
  dop = diagnose(op)
  data = fetch_data_from_stats(solver,input,points,op.stats)
  vals = discretise(output,points)
  _,st = dop.chain(data,dop.parameters,dop.states)
  layers = filter(k -> haskey(st[k],:diagnostics),keys(st))
  @check !isempty(layers) "The operator has no kernel layers to diagnose"
  d = NamedTuple{layers}(map(k -> st[k].diagnostics,layers))
  (
    Branch_Ratio = map(branch_ratio,d),
    Effective_Rank = map(effective_rank,d),
    Saturation = map(saturation,d),
    Probe_R2 = map(d -> probe_r2(d,vals),d)
  )
end

# diagnostic tools

"""
    branch_ratio(d) -> Real

`‖Kv‖/‖Wv‖` for the latent fields `d` of one layer (see [`diagnose`](@ref)). A value
close to zero means that the layer is nearly pointwise, i.e. that the integral kernel
contributes very little.
"""
branch_ratio(d::NamedTuple) = norm(d.Kv)/norm(d.Wv)

"""
    effective_rank(d) -> Real
    effective_rank(v::AbstractData) -> Real

Participation ratio `(Σλ)²/Σλ²` of the eigenvalues `λ` of the channel covariance of
`v`, over all points and samples. It ranges from 1 (all the channels are multiples of
one field) to the number of channels (uncorrelated, with equal variances); it is 0 if
every channel is constant.
"""
effective_rank(d::NamedTuple) = effective_rank(d.v)

function effective_rank(v::AbstractData)
  a = reshape(v,size(v,1),:)
  a = a .- mean(a;dims=2) # not in place: `a` shares the memory of `v`
  c = a*a'
  t = tr(c) # = Σλ, the total variance
  # constant channels: after centring only round-off is left
  t ≤ eps(float(eltype(c)))*sum(abs2,v) && return 0.0
  t^2/sum(abs2,c) # sum(abs2,c) = Σλ²
end

"""
    saturation(d;threshold=0.95) -> Real
    saturation(v::AbstractData;threshold=0.95) -> Real

Fraction of the entries of `v` larger than `threshold` in absolute value. Meaningful
only for activations with values in `[-1,1]`, e.g. `tanh`.
"""
saturation(d::NamedTuple;kwargs...) = saturation(d.v;kwargs...)
saturation(v::AbstractData;threshold=0.95) = count(x -> abs(x) > threshold,v)/length(v)

"""
    probe_r2(d,u,[mask];ridge=1e-6) -> Real
    probe_r2(v::AbstractData,u::AbstractData,[mask];ridge=1e-6) -> Real

Coefficient of determination `R²` of a linear probe: an affine map, the same at every
point, from the channels of `v` to the field `u`, of size `(components,points,samples)`.
The prediction on each sample uses the map fitted (by ridge regression) on all the
others, so at least two samples are needed. 1 means that `u` can be read linearly
from the latent space, 0 (or less) that the probe does no better than the mean of `u`.

`mask`, of size `(1,points,samples)`, selects the entries to consider, e.g.
`discretise(α(μ),points) .> 0` to discard the points outside of the physical domain.
"""
probe_r2(d::NamedTuple,args...;kwargs...) = probe_r2(d.v,args...;kwargs...)

function probe_r2(
  v::AbstractData,
  u::AbstractData,
  mask::AbstractData{Bool}=trues(1,num_coords(v),num_samples(v));
  ridge=1e-6
  )

  np,ns = num_coords(v),num_samples(v)
  @check ns > 1 "At least two samples are needed to fit and evaluate the probe"
  @check (num_coords(u),num_samples(u)) == (np,ns) "The latent field and the target must have the same points and samples"
  @check size(mask) == (1,np,ns) "The mask must be of size $((1,np,ns)); got size $(size(mask))"

  xs = map(1:ns) do k
    @views x = v[:,mask[1,:,k],k]
    vcat(x,ones(1,size(x,2)))
  end
  ys = map(k -> u[:,mask[1,:,k],k],1:ns)

  # normal equations of each sample: leaving one out amounts to a subtraction
  xx = map(x -> x*x',xs)
  xy = map((x,y) -> x*y',xs,ys)
  XX,XY = sum(xx),sum(xy)

  sse = 0.0
  for k in 1:ns
    A = XX - xx[k]
    λ = ridge*tr(A)/size(A,1)
    w = Symmetric(A + λ*I) \ (XY - xy[k])
    sse += sum(abs2,w'*xs[k] - ys[k])
  end

  y = reduce(hcat,ys)
  1 - sse/sum(abs2,y .- mean(y;dims=2))
end
