abstract type NeuralSolver <: ROMSolver end

get_formatter(s::NeuralSolver) = @abstractmethod
get_optimiser(s::NeuralSolver) = @abstractmethod
get_scheduler(s::NeuralSolver) = @abstractmethod
get_batch_size(s::NeuralSolver) = @abstractmethod
get_loss(s::NeuralSolver) = @abstractmethod
get_logger(s::NeuralSolver) = @abstractmethod
build_model(s::NeuralSolver,args...;kwargs...) = @abstractmethod

function resolve_batch_size(s::NeuralSolver,(inputs,outputs))
  bs = get_batch_size(s)
  ns = num_samples(inputs)
  bs > 0 ? min(bs,ns) : ns
end

"""
    struct GenericNeuralSolver{A<:NeuralModel} <: NeuralSolver
      model::A
      epochs::Int
      batch_size::Int
      formatter::DataFormatter
      optimiser::Optimiser
      loss::Function
      trainlog::TrainingLog
    end

    NeuralSolver(
      model::NeuralModel;
      epochs::Int=20000,
      batch_size::Int=0,
      formatter=DataFormatter(model),
      lr_scheduler=CosineAnnealing(epochs),
      loss=Lux.MSELoss(),
      name=string(nameof(typeof(model))),
      verbose::Bool=true,
      print_every::Int=500,
      kwargs...
      )

The Reduced Basis Solver for Neural Operators: bundles a neural architecture
with its training hyperparameters. The keyword constructor is the intended
entry point: it builds the `optimiser`/`trainlog` fields from
`lr_scheduler`(`;kwargs...`) and `verbose`/`print_every` respectively.

# Arguments
- `model`: Any [`NeuralModel`](@ref) architecture — [`DeepONet`](@ref)/[`NOMAD`](@ref),
  [`MultiLayerPerceptron`](@ref), [`AutoEncoder`](@ref)/[`AutoDecoder`](@ref)/
  [`VariationalAutoEncoder`](@ref), or a [`KernelNeuralModel`](@ref).
- `epochs::Int`: Total number of training epochs. Default: `20000`.
- `batch_size::Int`: The batch size for training. If `0` (or negative), defaults
  to the total number of available samples (full-batch). Default: `0`.
- `formatter::DataFormatter`: Controls which of the model's `(coords,features)`
  inputs are passed/sampled. Default: `DataFormatter(model)`.
- `lr_scheduler`: The learning rate scheduler to use (e.g., `CosineAnnealing(epochs)`,
  `ReduceLROnPlateau()`). Default: `CosineAnnealing(epochs)`.
- `loss`: The training loss. Default: `Lux.MSELoss()`.
- `verbose::Bool`: If `true`, prints compilation times, training progress, and
  loss metrics. Default: `true`.
- `print_every::Int`: Frequency (in epochs) of the training progress output.
  Default: `500`.

# Examples

**Minimal Default Initialization:**
```julia
# Default hyperparameters (20000 epochs, full-batch, etc.)
solver = NeuralSolver(DeepONet(2,2))
```
**Custom Initialization:**
```julia
using Lux

solver = NeuralSolver(
  DeepONet(2,2;width=128,depth=4,activation=Lux.gelu),
  epochs=1000
)
```
"""
struct GenericNeuralSolver{A<:NeuralModel} <: NeuralSolver
  model::A
  epochs::Int
  batch_size::Int
  formatter::DataFormatter
  optimiser::Optimiser
  loss::Function
  trainlog::TrainingLog
end

function NeuralSolver(
  model::NeuralModel;
  epochs::Int=20000,
  batch_size::Int=0,
  formatter=DataFormatter(model),
  lr_scheduler=CosineAnnealing(epochs),
  loss=Lux.MSELoss(),
  name=string(nameof(typeof(model))),
  verbose::Bool=true,
  print_every::Int=500,
  kwargs...
  )

  optimiser = Optimiser(;lr_scheduler,kwargs...)
  trainlog = TrainingLog(name,epochs;verbose,print_every)
  GenericNeuralSolver(
    model,
    epochs,
    batch_size,
    formatter,
    optimiser,
    loss,
    trainlog
  )
end

get_formatter(s::GenericNeuralSolver) = s.formatter
get_optimiser(s::GenericNeuralSolver) = s.optimiser.opt
get_scheduler(s::GenericNeuralSolver) = s.optimiser.lr_scheduler
get_batch_size(s::GenericNeuralSolver) = s.batch_size
get_loss(s::GenericNeuralSolver) = s.loss
get_logger(s::GenericNeuralSolver) = s.trainlog
build_model(s::GenericNeuralSolver,args...;kwargs...) = build_model(s.model,args...;kwargs...)

"""
    RolloutNeuralSolver(model::NeuralModel;warmup_epochs=0,λ=1.0,kwargs...)

[`NeuralSolver`](@ref) for autoregressive (rollout) training on
[`RolloutData`](@ref), with temporal bundling and the pushforward trick of
Brandstetter et al.; `kwargs` are those of [`NeuralSolver`](@ref). Writing
`F₁ᶜ,F₂ᶜ` for the features and `s₁ᶜ,s₂ᶜ` for the states at the two stages of
cluster `c`, the network `N` maps `[x;F;previous state block]` to the next state
block, and is trained on the loss
```math
ℓ(N([x;F₂ᶜ;s₁ᶜ]),s₂ᶜ) + λ\\,ℓ(N([x;F₁ᶜ;\\mathrm{sg}(N([x;F₂ᶜ⁻¹;s₁ᶜ⁻¹]))]),s₁ᶜ),
```
summed over all clusters (the second term for `c ≥ 2` only), `sg` being a
stop-gradient. For the first `warmup_epochs` epochs only the one-step term is
trained. The trained operator is evaluated by `solve(solver,op,input_space,
initial_output_space)`, which rolls the network out from the initial state (see
[`rollout`](@ref)).
"""
struct RolloutNeuralSolver{A<:NeuralModel} <: NeuralSolver
  solver::GenericNeuralSolver{A}
  warmup_epochs::Int
  λ::Real
end

function RolloutNeuralSolver(args...;warmup_epochs::Int=0,λ::Real=1.0,kwargs...)
  solver = NeuralSolver(args...;kwargs...)
  RolloutNeuralSolver(solver,warmup_epochs,λ)
end

get_formatter(s::RolloutNeuralSolver) = get_formatter(s.solver)
get_optimiser(s::RolloutNeuralSolver) = get_optimiser(s.solver)
get_scheduler(s::RolloutNeuralSolver) = get_scheduler(s.solver)
get_batch_size(s::RolloutNeuralSolver) = get_batch_size(s.solver)
get_loss(s::RolloutNeuralSolver) = get_loss(s.solver)
get_logger(s::RolloutNeuralSolver) = get_logger(s.solver)
build_model(s::RolloutNeuralSolver,args...;kwargs...) = build_model(s.solver,args...;kwargs...)

"""
    struct NeuralOperator{A,B,C,D} <: AbstractLuxLayer
      chain::A
      parameters::B
      states::C
      stats::D
    end

A trained Lux `chain` bundled with its optimised parameters/states and the
normalisation `stats` (a [`Normalisation`](@ref)/[`ZScore`](@ref)) used to 
pre-normalise inputs and de-normalise outputs. Evaluable as `(a::NeuralOperator)(x) -> AbstractMatrix`.
"""
struct NeuralOperator{A,B,C,D} <: AbstractLuxLayer
  chain::A
  parameters::B
  states::C
  stats::D
end

function NeuralOperator(train_state::Lux.Training.TrainState,args...)
  parameters = train_state.parameters |> CDEV
  states = Lux.testmode(train_state.states) |> CDEV
  NeuralOperator(train_state.model,parameters,states,args...)
end

"""
    replace_measure(op::NeuralOperator,meas::InducedMeasure) -> NeuralOperator

Returns `op` with every kernel's measure rebuilt on `space`, keeping the trained
parameters, states and normalisation: this is how a kernel operator trained on
some point cloud(s) is evaluated on a new one. `space` must be of the same kind as
the training one (graph-induced for a model trained on graphs, also when the
training space is a [`MultipleSpaces`](@ref) of graphs, e.g. a moving geometry), and
the inputs must then live on `get_coords(space)`.
"""
function replace_measure(op::NeuralOperator,meas::InducedMeasure)
  chain = replace_measure(op.chain,meas)
  NeuralOperator(chain,op.parameters,op.states,op.stats)
end

"""
    (m::NeuralOperator)(inputs) -> AbstractArray

Applies `m` to `inputs` (a `(params,coords)`/`(pin,xin)` tuple for DeepONet/NOMAD, or
a plain matrix): normalises `inputs` in place with `m.stats`, runs the Lux chain, then
rescales the prediction back with `m.stats`.
"""
function (m::NeuralOperator)(inputs)
  normalise!(inputs,m.stats)
  pred, = m.chain(inputs,m.parameters,m.states)
  denormalise!(pred,m.stats)
  return pred
end

"""
    neural_operator(solver::NeuralSolver,input,output,points::EvaluationPoints;kwargs...) -> NeuralOperator
    neural_operator(solver::NeuralSolver,old_op::NeuralOperator,input,output,points::EvaluationPoints;kwargs...) -> NeuralOperator

Executes the **Offline Phase**: trains `solver`'s model on `input` (a
[`FeatureBundle`](@ref)/[`RolloutData`](@ref), or any `input` [`discretise`](@ref)
accepts) and `output` (the reference solution: a `ParamFEFunction`,
`TransientParamFESolution`/[`RolloutData`](@ref), ...), both sampled at `points`
(an [`EvaluationPoints`](@ref)) via `discretise`.

The second method continues training from `old_op`, reusing its normalisation
`stats` instead of recomputing fresh ones, so the data stays on the scale the
already-trained parameters expect. It does **not** warm-start the network's
own weights -- `build_model` still initialises a fresh model -- so this is
only meaningful for retraining under the same normalisation (e.g. on a
different `input`/`output`/`points`), not for fine-tuning `old_op` itself.
"""
function neural_operator(
  solver::NeuralSolver,
  input,output,
  points::EvaluationPoints;
  kwargs...
  )

  data,stats = fetch_data_and_stats(solver,input,output,points)
  train(solver,data,stats;kwargs...)
end

function neural_operator(
  solver::NeuralSolver,
  old_op::NeuralOperator,
  input,output,
  points::EvaluationPoints;
  kwargs...
  )

  data,stats = fetch_data_and_stats(solver,old_op,input,output,points)
  train(solver,data,stats;kwargs...)
end

"""
    solve(solver::NeuralSolver,op::NeuralOperator,input,points::EvaluationPoints) -> AbstractData

Executes the **Online Phase**: evaluates the trained `op` on `input` sampled
at `points`, de-normalising the prediction back to physical units. See
[`NeuralProjection`](@ref)/[`interpolate`](@ref) to turn the result into an
`FEFunction`.
"""
function Algebra.solve(
  solver::NeuralSolver,
  op::NeuralOperator,
  input,
  points::EvaluationPoints
  )

  data = fetch_data_from_stats(solver,input,points,op.stats)
  output, = op.chain(data,op.parameters,op.states)
  denormalise!(output,op.stats)
  return output
end

"""
    solve(solver::RolloutNeuralSolver,op::NeuralOperator,input,initial_output,points::EvaluationPoints) -> TwoStageBuckets

Autoregressive online phase: rolls `op` out from `initial_output` (the
initial state, sampled at `points`, e.g. a `ParamFEFunction`) over `input`'s
clusters (see [`rollout`](@ref)).
"""
function Algebra.solve(
  solver::RolloutNeuralSolver,
  op::NeuralOperator,
  input,
  initial_output,
  points::EvaluationPoints
  )

  ic = discretise(initial_output,points)
  normalise!(ic,op.stats)
  data = fetch_data_from_stats(solver,input,points,op.stats)
  output = rollout(op,data,ic)
  denormalise!(output,op.stats)
  return output
end

# rollout 

"""
    rollout(op::NeuralOperator,data::TwoStageBuckets,state::AbstractData) -> TwoStageBuckets

Autoregressive evaluation of a network trained by a [`RolloutNeuralSolver`](@ref):
starting from the initial state block `state` (one sample per parameter), every
cluster `c` is advanced as `ŷ₁ᶜ = N([x;F₁ᶜ;ŷ₂ᶜ⁻¹])`, `ŷ₂ᶜ = N([x;F₂ᶜ;ŷ₁ᶜ])`, with
`ŷ₂⁰ = state`. `data` and `state` must be normalised; the predictions are fed
back, and returned, normalised.
"""
function rollout(op::NeuralOperator,data::TwoStageBuckets,state::AbstractData)
  msg = "Initial state and input have incompatible numbers of samples"
  nc = num_clusters(data)
  @check num_samples(data) == nc*num_samples(state) msg
  first_outputs = Vector{typeof(state)}(undef,nc)
  second_outputs = Vector{typeof(state)}(undef,nc)
  for c in 1:nc
    state = rollout_step(op,_get_clusters(data.first_stage,c:c,nc),state)
    first_outputs[c] = state
    state = rollout_step(op,_get_clusters(data.second_stage,c:c,nc),state)
    second_outputs[c] = state
  end
  TwoStageBuckets(
    cat(first_outputs...;dims=3),
    cat(second_outputs...;dims=3),
    nc
  )
end

function rollout_step(op::NeuralOperator,data::AbstractData,state::AbstractData)
  output, = op.chain(_merge_data(data,state),op.parameters,op.states)
  return output
end

# utils

fetch_data(solver::NeuralSolver,args...) = fetch_data(get_formatter(solver),args...)
fetch_stats(solver::NeuralSolver,args...) = fetch_stats(get_formatter(solver),args...)
merge_data(solver::NeuralSolver,args...) = merge_data(get_formatter(solver),args...)

function fetch_input(solver::NeuralSolver,input,points::EvaluationPoints)
  features = discretise(input,points)
  coords = dataset(points;K=num_samples(features))
  fetch_data(solver,(coords=coords,features=features))
end

function fetch_output(solver::NeuralSolver,output,points::EvaluationPoints)
  proj(l,a) = a 
  proj(l::ProjectionLoss,a) = project(l.loss_projection,a)
  targets = discretise(output,points)
  out_data = fetch_data(solver,targets)
  proj(get_loss(solver),out_data)
end

function fetch_data_and_stats(
  solver::NeuralSolver,
  input,output,
  points::EvaluationPoints
  )

  in_data = fetch_input(solver,input,points)
  out_data = fetch_output(solver,output,points)
  stats = fetch_stats(solver,(in_data,out_data))
  data = (input=merge_data(solver,in_data),output=out_data)
  return data,stats
end

function fetch_data_and_stats(
  solver::NeuralSolver,
  input,
  points::EvaluationPoints
  )

  @notimplemented "Must provide an output/target to properly build a normalisation factor"
end

function fetch_data_and_stats(
  solver::NeuralSolver,
  old_op::NeuralOperator,
  input,output,
  points::EvaluationPoints
  )

  stats = old_op.stats
  in_data = fetch_input(solver,input,points)
  out_data = fetch_output(solver,output,points)
  normalise!(in_data,stats)
  normalise!(out_data,stats)
  data = (input=merge_data(solver,in_data),output=out_data)
  return data,stats
end

function fetch_data_from_stats(
  solver::NeuralSolver,
  input,
  points::EvaluationPoints,
  stats::Normalisation
  )

  in_data = fetch_input(solver,input,points)
  normalise!(in_data,stats)
  return merge_data(solver,in_data)
end

# samples are stored cluster by cluster: cluster c spans (c-1)*Δ+1:c*Δ on axis 3
function _get_clusters(a::AbstractData,r::UnitRange{Int},nc::Int)
  K = num_samples(a)
  @check K % nc == 0 "Number of samples must be divisible by the number of clusters"
  Δ = K ÷ nc
  inds = (first(r)-1)*Δ+1:last(r)*Δ
  view(a,:,:,inds)
end