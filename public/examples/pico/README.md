# Pico

A small tensor language built on MLIR 20, written to be read. It is explained step by step in
[Build a tensor language with MLIR](https://irshadcc.github.io/blog/build-a-tensor-language-with-mlir).

Needs Ubuntu 24.04 (or another system with MLIR 20.1):

```bash
sudo apt install g++ cmake ninja-build python3 llvm-20-dev llvm-20-tools libmlir-20-dev mlir-20-tools
cmake -S . -B build -G Ninja
ninja -C build
build/picoc examples/layer.pico               # run a program
build/picoc examples/layer.pico --emit=linalg # look inside: pico, opt, linalg, fused, buffers, loops, llvm, llvm-ir
ninja -C build check                          # run the tests
```

| File | What it does |
| --- | --- |
| `src/Parser.cpp`, `src/Ast.h` | Source text to syntax tree |
| `src/PicoOps.td` | The dialect: its operations and types |
| `src/PicoDialect.cpp` | Shape rules, folds and rewrite patterns |
| `src/IRGen.cpp` | Syntax tree to the `pico` dialect |
| `src/LowerToLinalg.cpp` | The `pico` dialect to `linalg` |
| `src/Pipeline.cpp` | The order of the passes, down to the LLVM dialect |
| `src/Runtime.cpp` | The `print` function that compiled programs call |
| `src/picoc.cpp`, `src/pico-opt.cpp` | The compiler, and `mlir-opt` with Pico added |
| `exercises/sum.patch` | A solution to the first exercise: `patch -p1 < exercises/sum.patch` |
