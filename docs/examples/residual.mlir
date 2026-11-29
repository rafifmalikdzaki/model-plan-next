module @residual {
  func.func public @main(%input: tensor<?x4xf32>, %update: tensor<?x4xf32>) -> tensor<?x4xf32> {
    %merged = stablehlo.add %input, %update : tensor<?x4xf32>
    %output = stablehlo.tanh %merged : tensor<?x4xf32>
    return %output : tensor<?x4xf32>
  }
}
