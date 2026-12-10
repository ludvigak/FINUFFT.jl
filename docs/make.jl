using Documenter
using CUDA, FINUFFT

const CUFINUFFTExt = Base.get_extension(FINUFFT, :CUFINUFFTExt)

makedocs(sitename="FINUFFT.jl")

deploydocs(
    repo = "github.com/ludvigak/FINUFFT.jl.git",
)

