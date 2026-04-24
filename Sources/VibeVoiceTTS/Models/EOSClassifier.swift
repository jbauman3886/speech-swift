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
import MLXNN

public class EOSClassifier: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(hiddenSize: Int) {
        _fc1.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
        _fc2.wrappedValue = Linear(hiddenSize, 1, bias: true)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var out = relu(fc1(x))
        out = fc2(out)
        return out
    }

    public func probability(_ x: MLXArray) -> MLXArray {
        return sigmoid(callAsFunction(x))
    }
}
