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

import Foundation
import MLX
import MLXFast
import MLXNN

public class Qwen2TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") public var attention: Qwen2Attention
    public let mlp: Qwen2MLP

    @ModuleInfo(key: "input_layernorm") public var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionLayerNorm: RMSNorm

    public init(_ config: Qwen2Configuration) {
        _attention.wrappedValue = Qwen2Attention(config)
        self.mlp = Qwen2MLP(config)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .causal,
        cache: KVCache? = nil
    ) -> MLXArray {
        let normedInput = inputLayerNorm(x)
        let r = attention(normedInput, mask: mask, cache: cache)
        let h = x + r

        let mlpOut = mlp(postAttentionLayerNorm(h))
        return h + mlpOut
    }
}
