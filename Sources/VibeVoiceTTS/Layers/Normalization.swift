// SPDX-License-Identifier: MIT
//
// Adapted from https://github.com/mzbac/vibevoice.swift (MIT License).
// Copyright (c) 2025 VibeVoice.swift contributors.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, subject to the conditions in the upstream LICENSE.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

import MLX
import MLXFast
import MLXNN

public class ConvRMSNorm: Module, UnaryLayer {
    public let weight: MLXArray
    public let eps: Float

    public init(dimensions: Int, eps: Float = 1e-5) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let transposed = x.transposed(0, 2, 1)
        let normalized = MLXFast.rmsNorm(transposed, weight: weight, eps: eps)
        return normalized.transposed(0, 2, 1)
    }

    public func forwardToNLC(_ x: MLXArray) -> MLXArray {
        let transposed = x.transposed(0, 2, 1)
        return MLXFast.rmsNorm(transposed, weight: weight, eps: eps)
    }
}

public class ConvLayerNorm: Module, UnaryLayer {
    public let weight: MLXArray
    public let bias: MLXArray
    public let eps: Float

    public init(dimensions: Int, eps: Float = 1e-5) {
        self.weight = MLXArray.ones([dimensions])
        self.bias = MLXArray.zeros([dimensions])
        self.eps = eps
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let transposed = x.transposed(0, 2, 1)
        let normalized = MLXFast.layerNorm(transposed, weight: weight, bias: bias, eps: eps)
        return normalized.transposed(0, 2, 1)
    }
}
