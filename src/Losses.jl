abstract type LossCache end

struct EnergyLossCache{A<:AbstractVector,B<:AbstractVector} <: LossCache
  rows::A
  cols::A
  vals::B
end

function LossCache(space::FESpace;style=H1())
  X = RBSteady._assemble_operator(style,space,space)
  rows,cols,vals = findnz(X)
  LossCache(rows,cols,vals)
end

"""
    struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: Lux.AbstractLossFunction
      loss_proj::A 
      neural_loss_proj::B
      metadata::C
    end
"""
struct ProjectionLoss{A<:NeuralProjection,B<:NeuralProjection,C} <: Lux.AbstractLossFunction
  loss_proj::A
  neural_loss_proj::B
  metadata::C
  function ProjectionLoss(
    loss_proj::NeuralProjection,
    neural_loss_proj::NeuralProjection,
    metadata
    )
    
    lp = traceable(loss_proj)
    nlp = traceable(neural_loss_proj)
    A = typeof(lp)
    B = typeof(nlp)
    C = typeof(metadata)
    new{A,B,C}(lp,nlp,metadata)
  end
end

function ProjectionLoss(loss_proj::NeuralProjection,neural_loss_proj::NeuralProjection)
  metadata = nothing
  ProjectionLoss(loss_proj,neural_loss_proj,metadata)
end

function ProjectionLoss(;
  loss_proj::NeuralProjection=Projection(),
  neural_proj::NeuralProjection=Projection(),
  kwargs...
  )

  neural_loss_proj = loss_proj ∘ neural_proj
  ProjectionLoss(loss_proj,neural_loss_proj)
end

function ProjectionLoss(
  space::FESpace;
  loss_proj::NeuralProjection=Projection(),
  neural_proj::NeuralProjection=Projection(),
  nn_loss_proj::NeuralProjection=Projection(),
  kwargs...
  )

  if isa(loss_proj,LinearProjection)
    @check space === loss_proj.space
  end
  neural_loss_proj = nn_loss_proj ∘ neural_proj
  metadata = LossCache(space;kwargs...)
  ProjectionLoss(loss_proj,neural_loss_proj,metadata)
end

const ProjectionEnergyLoss{A<:NeuralProjection,B<:NeuralProjection} = ProjectionLoss{A,B,<:LossCache}

function Lux.unsafe_apply_loss(loss::ProjectionLoss,ŷ,y)
  proj_y = y # project(loss.loss_proj,y) this should be run before the training
  proj_ŷ = project(loss.neural_loss_proj,ŷ)
  Lux.unsafe_apply_loss(MSELoss(),proj_ŷ,proj_y)
end

function Lux.unsafe_apply_loss(loss::ProjectionEnergyLoss,ŷ,y)
  proj_y = y # project(loss.loss_proj,y) this should be run before the training
  proj_ŷ = project(loss.neural_loss_proj,ŷ)
  proj_e = proj_ŷ .- proj_y
  @unpack rows,cols,vals = loss.metadata
  D,N,K = size(proj_e)
  sp = (1,K,N*D)
  w = reshape(vals,1,1,length(vals))
  proj_ep = reshape(permutedims(proj_e,(3,2,1)),sp)
  proj_ep′ = gather(proj_ep,cols)
  proj_normed_ep = scatter(+,proj_ep′ .* w,rows;dstsize=sp)
  return sum(proj_ep .* proj_normed_ep) / K
end