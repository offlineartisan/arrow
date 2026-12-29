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

inline void Csa512(__m512i& h, __m512i& l, __m512i a, __m512i b, __m512i c) {
  // 0xE8 = majority(a, b, c) = (a & b) | ((a ^ b) & c)
  // 0x96 = parity(a, b, c)   = a ^ b ^ c
  const __m512i carry = _mm512_ternarylogic_epi32(a, b, c, 0xE8);
  const __m512i sum = _mm512_ternarylogic_epi32(a, b, c, 0x96);
  h = carry;
  l = sum;
}

inline __m512i Popcnt512(__m512i v) {
  const __m512i lookup =
      _mm512_set4_epi32(0x04030302, 0x03020201, 0x03020201, 0x02010100);
  const __m512i low_mask = _mm512_set1_epi8(0x0f);
  const __m512i lo = _mm512_and_si512(v, low_mask);
  const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), low_mask);
  const __m512i popcnt1 = _mm512_shuffle_epi8(lookup, lo);
  const __m512i popcnt2 = _mm512_shuffle_epi8(lookup, hi);
  return _mm512_sad_epu8(_mm512_add_epi8(popcnt1, popcnt2), _mm512_setzero_si512());
}

inline __m512i Load512(const uint64_t* ptr) {
  return _mm512_loadu_si512(reinterpret_cast<const void*>(ptr));
}

}  // namespace

// AVX-512F+BW Harley-Seal CSA popcount using vpternlogd + vpshufb.
// Runs on all AVX-512 CPUs supported by CpuInfo::AVX512 without requiring
// AVX512VPOPCNTDQ.
int64_t CountSetBitsAlignedAvx512(const uint64_t* u64_data, int64_t aligned_words) {
  __m512i total = _mm512_setzero_si512();
  int64_t i = 0;

  // Main 16-vector (1024-byte / 128-word) Harley-Seal CSA loop.
  if (aligned_words >= 128) {
    __m512i ones = _mm512_setzero_si512();
    __m512i twos = _mm512_setzero_si512();
    __m512i fours = _mm512_setzero_si512();
    __m512i eights = _mm512_setzero_si512();

    for (; i + 128 <= aligned_words; i += 128) {
      __m512i twos_a, twos_b, fours_a, fours_b, eights_a, eights_b, sixteens;

      Csa512(twos_a, ones, ones, Load512(u64_data + i + 0), Load512(u64_data + i + 8));
      Csa512(twos_b, ones, ones, Load512(u64_data + i + 16), Load512(u64_data + i + 24));
      Csa512(fours_a, twos, twos, twos_a, twos_b);

      Csa512(twos_a, ones, ones, Load512(u64_data + i + 32), Load512(u64_data + i + 40));
      Csa512(twos_b, ones, ones, Load512(u64_data + i + 48), Load512(u64_data + i + 56));
      Csa512(fours_b, twos, twos, twos_a, twos_b);
      Csa512(eights_a, fours, fours, fours_a, fours_b);

      Csa512(twos_a, ones, ones, Load512(u64_data + i + 64), Load512(u64_data + i + 72));
      Csa512(twos_b, ones, ones, Load512(u64_data + i + 80), Load512(u64_data + i + 88));
      Csa512(fours_a, twos, twos, twos_a, twos_b);

      Csa512(twos_a, ones, ones, Load512(u64_data + i + 96), Load512(u64_data + i + 104));
      Csa512(twos_b, ones, ones, Load512(u64_data + i + 112),
             Load512(u64_data + i + 120));
      Csa512(fours_b, twos, twos, twos_a, twos_b);
      Csa512(eights_b, fours, fours, fours_a, fours_b);

      Csa512(sixteens, eights, eights, eights_a, eights_b);
      total = _mm512_add_epi64(total, Popcnt512(sixteens));
    }

    total = _mm512_slli_epi64(total, 4);
    total = _mm512_add_epi64(total, _mm512_slli_epi64(Popcnt512(eights), 3));
    total = _mm512_add_epi64(total, _mm512_slli_epi64(Popcnt512(fours), 2));
    total = _mm512_add_epi64(total, _mm512_slli_epi64(Popcnt512(twos), 1));
    total = _mm512_add_epi64(total, Popcnt512(ones));
  }

  // Optional 8-vector (512-byte / 64-word) CSA block for medium buffers and tails.
  if (i + 64 <= aligned_words) {
    const __m512i v0 = Load512(u64_data + i + 0);
    const __m512i v1 = Load512(u64_data + i + 8);
    __m512i ones = _mm512_xor_si512(v0, v1);
    const __m512i twos_a = _mm512_and_si512(v0, v1);
    __m512i twos_b, twos_c, twos_d, twos, fours_b;

    Csa512(twos_b, ones, ones, Load512(u64_data + i + 16), Load512(u64_data + i + 24));
    twos = _mm512_xor_si512(twos_a, twos_b);
    const __m512i fours_a = _mm512_and_si512(twos_a, twos_b);

    Csa512(twos_c, ones, ones, Load512(u64_data + i + 32), Load512(u64_data + i + 40));
    Csa512(twos_d, ones, ones, Load512(u64_data + i + 48), Load512(u64_data + i + 56));
    Csa512(fours_b, twos, twos, twos_c, twos_d);

    const __m512i fours = _mm512_xor_si512(fours_a, fours_b);
    const __m512i eights = _mm512_and_si512(fours_a, fours_b);

    total = _mm512_add_epi64(total, _mm512_slli_epi64(Popcnt512(eights), 3));
    total = _mm512_add_epi64(total, _mm512_slli_epi64(Popcnt512(fours), 2));
    total = _mm512_add_epi64(total, _mm512_slli_epi64(Popcnt512(twos), 1));
    total = _mm512_add_epi64(total, Popcnt512(ones));
    i += 64;
  }

  // Remaining full 64-byte vectors.
  for (; i + 8 <= aligned_words; i += 8) {
    total = _mm512_add_epi64(total, Popcnt512(Load512(u64_data + i)));
  }

  alignas(64) uint64_t lanes[8];
  _mm512_store_si512(reinterpret_cast<void*>(lanes), total);
  int64_t count = static_cast<int64_t>((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) +
                                       (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));

  // Trailing 0..7 words.
  for (; i < aligned_words; ++i) {
    count += static_cast<int64_t>(std::popcount(u64_data[i]));
  }
  return count;
}

}  // namespace arrow::internal
