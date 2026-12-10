# FINUFFT.jl Reference

For installation and basic usage, see the README at <https://github.com/ludvigak/FINUFFT.jl>

For documentation of the library functions that are being called, see the FINUFFT documentation at <https://finufft.readthedocs.io>

## Index
```@index
```

# Types

```@autodocs
Modules = [FINUFFT]
Order = [:type]
```

# Functions

```@autodocs
Modules = [FINUFFT]
Order = [:function]
```

# CUDA Functions

Load CUDA.jl alongside FINUFFT.jl to use these methods.

```@autodocs
Modules = [CUFINUFFTExt]
Order = [:function]
Filter = f -> parentmodule(f) === FINUFFT
```
