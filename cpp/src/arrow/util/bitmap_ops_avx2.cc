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

#include "arrow/util/bitmap_ops_internal.h"

#include <bit>
#include <cstdint>

#include "arrow/util/simd.h"

namespace arrow::internal {

namespace {

inline void Csa256(__m256i& h, __m256i& l, __m256i a, __m256i b, __m256i c) {
  const __m256i u = _mm256_xor_si256(a, b);
  const __m256i carry = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
  const __m256i sum = _mm256_xor_si256(u, c);
  h = carry;
  l = sum;
}

inline __m256i Popcnt256(__m256i v) {
  const __m256i lookup = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                          0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
  const __m256i low_mask = _mm256_set1_epi8(0x0f);
  const __m256i lo = _mm256_and_si256(v, low_mask);
  const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
  const __m256i popcnt1 = _mm256_shuffle_epi8(lookup, lo);
  const __m256i popcnt2 = _mm256_shuffle_epi8(lookup, hi);
  return _mm256_sad_epu8(_mm256_add_epi8(popcnt1, popcnt2), _mm256_setzero_si256());
}

inline __m256i Load256(const uint64_t* ptr) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
}

}  // namespace

// Harley-Seal carry-save adder (CSA) popcount with 4-bit nibble lookup (vpshufb).
// Reference: Muła, Kurz, Lemire, "Faster Population Counts Using AVX2 Instructions"
// (Computer Journal, 2018).
int64_t CountSetBitsAlignedAvx2(const uint64_t* u64_data, int64_t aligned_words) {
  __m256i total = _mm256_setzero_si256();
  int64_t i = 0;

  // Main 16-vector (512-byte / 64-word) Harley-Seal CSA loop.
  if (aligned_words >= 64) {
    __m256i ones = _mm256_setzero_si256();
    __m256i twos = _mm256_setzero_si256();
    __m256i fours = _mm256_setzero_si256();
    __m256i eights = _mm256_setzero_si256();

    for (; i + 64 <= aligned_words; i += 64) {
      __m256i twos_a, twos_b, fours_a, fours_b, eights_a, eights_b, sixteens;

      Csa256(twos_a, ones, ones, Load256(u64_data + i + 0), Load256(u64_data + i + 4));
      Csa256(twos_b, ones, ones, Load256(u64_data + i + 8), Load256(u64_data + i + 12));
      Csa256(fours_a, twos, twos, twos_a, twos_b);

      Csa256(twos_a, ones, ones, Load256(u64_data + i + 16), Load256(u64_data + i + 20));
      Csa256(twos_b, ones, ones, Load256(u64_data + i + 24), Load256(u64_data + i + 28));
      Csa256(fours_b, twos, twos, twos_a, twos_b);
      Csa256(eights_a, fours, fours, fours_a, fours_b);

      Csa256(twos_a, ones, ones, Load256(u64_data + i + 32), Load256(u64_data + i + 36));
      Csa256(twos_b, ones, ones, Load256(u64_data + i + 40), Load256(u64_data + i + 44));
      Csa256(fours_a, twos, twos, twos_a, twos_b);

      Csa256(twos_a, ones, ones, Load256(u64_data + i + 48), Load256(u64_data + i + 52));
      Csa256(twos_b, ones, ones, Load256(u64_data + i + 56), Load256(u64_data + i + 60));
      Csa256(fours_b, twos, twos, twos_a, twos_b);
      Csa256(eights_b, fours, fours, fours_a, fours_b);

      Csa256(sixteens, eights, eights, eights_a, eights_b);
      total = _mm256_add_epi64(total, Popcnt256(sixteens));
    }

    total = _mm256_slli_epi64(total, 4);
    total = _mm256_add_epi64(total, _mm256_slli_epi64(Popcnt256(eights), 3));
    total = _mm256_add_epi64(total, _mm256_slli_epi64(Popcnt256(fours), 2));
    total = _mm256_add_epi64(total, _mm256_slli_epi64(Popcnt256(twos), 1));
    total = _mm256_add_epi64(total, Popcnt256(ones));
  }

  // Optional 8-vector (256-byte / 32-word) CSA block for medium buffers and tails.
  if (i + 32 <= aligned_words) {
    const __m256i v0 = Load256(u64_data + i + 0);
    const __m256i v1 = Load256(u64_data + i + 4);
    __m256i ones = _mm256_xor_si256(v0, v1);
    const __m256i twos_a = _mm256_and_si256(v0, v1);
    __m256i twos_b, twos_c, twos_d, twos, fours_b;

    Csa256(twos_b, ones, ones, Load256(u64_data + i + 8), Load256(u64_data + i + 12));
    twos = _mm256_xor_si256(twos_a, twos_b);
    const __m256i fours_a = _mm256_and_si256(twos_a, twos_b);

    Csa256(twos_c, ones, ones, Load256(u64_data + i + 16), Load256(u64_data + i + 20));
    Csa256(twos_d, ones, ones, Load256(u64_data + i + 24), Load256(u64_data + i + 28));
    Csa256(fours_b, twos, twos, twos_c, twos_d);

    const __m256i fours = _mm256_xor_si256(fours_a, fours_b);
    const __m256i eights = _mm256_and_si256(fours_a, fours_b);

    total = _mm256_add_epi64(total, _mm256_slli_epi64(Popcnt256(eights), 3));
    total = _mm256_add_epi64(total, _mm256_slli_epi64(Popcnt256(fours), 2));
    total = _mm256_add_epi64(total, _mm256_slli_epi64(Popcnt256(twos), 1));
    total = _mm256_add_epi64(total, Popcnt256(ones));
    i += 32;
  }

  // Remaining full 32-byte vectors.
  for (; i + 4 <= aligned_words; i += 4) {
    total = _mm256_add_epi64(total, Popcnt256(Load256(u64_data + i)));
  }

  alignas(32) uint64_t lanes[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total);
  int64_t count = static_cast<int64_t>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);

  // Trailing 0..3 words.
  for (; i < aligned_words; ++i) {
    count += static_cast<int64_t>(std::popcount(u64_data[i]));
  }
  return count;
}

}  // namespace arrow::internal
