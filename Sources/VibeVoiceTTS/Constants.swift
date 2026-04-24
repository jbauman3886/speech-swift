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

public enum AudioConstants {
    public static let sampleRate: Int = 24000
}

public enum TTSConstants {
    public static let textWindowSize: Int = 5
    public static let speechWindowSize: Int = 6
    public static let lmBaseLayers: Int = 4
}

public enum TokenConstants {
    public static let speechStartId: Int = 151652
    public static let speechEndId: Int = 151653
    public static let speechDiffusionId: Int = 151654
    public static let negativeTextId: Int = 151655
    public static let eosTokenId: Int = 151643
}
