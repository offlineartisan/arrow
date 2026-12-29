// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#pragma once

#include <cstdint>

#include "arrow/util/visibility.h"

namespace arrow::internal {

ARROW_EXPORT int64_t CountSetBitsAlignedScalar(const uint64_t* u64_data,
                                               int64_t aligned_words);

#if defined(ARROW_HAVE_RUNTIME_AVX2)
ARROW_EXPORT int64_t CountSetBitsAlignedAvx2(const uint64_t* u64_data,
                                             int64_t aligned_words);
#endif

#if defined(ARROW_HAVE_RUNTIME_AVX512)
ARROW_EXPORT int64_t CountSetBitsAlignedAvx512(const uint64_t* u64_data,
                                               int64_t aligned_words);
#endif

}  // namespace arrow::internal
