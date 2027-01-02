use crate::backend_imports::*;

pick! {
  if #[cfg(target_feature="sse2")] {
    pub(crate) type Inner = __m128i;
  } else if #[cfg(target_feature="simd128")] {
    pub(crate) type Inner = v128;
  } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
    pub(crate) type Inner = uint8x16_t;
  } else {
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub(crate) struct Inner {
      pub arr: [u8; 16],
    }
  }
}

safe_target_feature! {
// Backend of general-SIMD functions.
//
// It is important that only backends of public functions from `src/simd.rs` are
// placed in this `impl` block (no unrelated items such as helper functions),
// because on the `generics` branch which cannot be merged until Rust
// `v1.102.0`, this `impl` block turns into a trait implementation of a
// `SimdBackend` trait, meaning unrelated items result in a compile error.
// There should be a utilities `impl` block at the bottom of the file.
impl u8x16 {
    #[inline]
    pub(crate) fn simd_eq_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_cmpeq_epi8(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_eq(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vceqq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              if self.0.arr[0] == rhs.0.arr[0] { u8::MAX } else { 0 },
              if self.0.arr[1] == rhs.0.arr[1] { u8::MAX } else { 0 },
              if self.0.arr[2] == rhs.0.arr[2] { u8::MAX } else { 0 },
              if self.0.arr[3] == rhs.0.arr[3] { u8::MAX } else { 0 },
              if self.0.arr[4] == rhs.0.arr[4] { u8::MAX } else { 0 },
              if self.0.arr[5] == rhs.0.arr[5] { u8::MAX } else { 0 },
              if self.0.arr[6] == rhs.0.arr[6] { u8::MAX } else { 0 },
              if self.0.arr[7] == rhs.0.arr[7] { u8::MAX } else { 0 },
              if self.0.arr[8] == rhs.0.arr[8] { u8::MAX } else { 0 },
              if self.0.arr[9] == rhs.0.arr[9] { u8::MAX } else { 0 },
              if self.0.arr[10] == rhs.0.arr[10] { u8::MAX } else { 0 },
              if self.0.arr[11] == rhs.0.arr[11] { u8::MAX } else { 0 },
              if self.0.arr[12] == rhs.0.arr[12] { u8::MAX } else { 0 },
              if self.0.arr[13] == rhs.0.arr[13] { u8::MAX } else { 0 },
              if self.0.arr[14] == rhs.0.arr[14] { u8::MAX } else { 0 },
              if self.0.arr[15] == rhs.0.arr[15] { u8::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_ne_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            !self.simd_eq(rhs)
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_ne(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            !self.simd_eq(rhs)
          } else {
            Self::from_array([
              if self.0.arr[0] != rhs.0.arr[0] { u8::MAX } else { 0 },
              if self.0.arr[1] != rhs.0.arr[1] { u8::MAX } else { 0 },
              if self.0.arr[2] != rhs.0.arr[2] { u8::MAX } else { 0 },
              if self.0.arr[3] != rhs.0.arr[3] { u8::MAX } else { 0 },
              if self.0.arr[4] != rhs.0.arr[4] { u8::MAX } else { 0 },
              if self.0.arr[5] != rhs.0.arr[5] { u8::MAX } else { 0 },
              if self.0.arr[6] != rhs.0.arr[6] { u8::MAX } else { 0 },
              if self.0.arr[7] != rhs.0.arr[7] { u8::MAX } else { 0 },
              if self.0.arr[8] != rhs.0.arr[8] { u8::MAX } else { 0 },
              if self.0.arr[9] != rhs.0.arr[9] { u8::MAX } else { 0 },
              if self.0.arr[10] != rhs.0.arr[10] { u8::MAX } else { 0 },
              if self.0.arr[11] != rhs.0.arr[11] { u8::MAX } else { 0 },
              if self.0.arr[12] != rhs.0.arr[12] { u8::MAX } else { 0 },
              if self.0.arr[13] != rhs.0.arr[13] { u8::MAX } else { 0 },
              if self.0.arr[14] != rhs.0.arr[14] { u8::MAX } else { 0 },
              if self.0.arr[15] != rhs.0.arr[15] { u8::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_lt_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            // Convert from u8 to i8.
            let offset = Self::splat(0x80);
            let self_i8 = (self ^ offset).0;
            let rhs_i8 = (rhs ^ offset).0;
            Self(_mm_cmplt_epi8(self_i8, rhs_i8))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_lt(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vcltq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              if self.0.arr[0] < rhs.0.arr[0] { u8::MAX } else { 0 },
              if self.0.arr[1] < rhs.0.arr[1] { u8::MAX } else { 0 },
              if self.0.arr[2] < rhs.0.arr[2] { u8::MAX } else { 0 },
              if self.0.arr[3] < rhs.0.arr[3] { u8::MAX } else { 0 },
              if self.0.arr[4] < rhs.0.arr[4] { u8::MAX } else { 0 },
              if self.0.arr[5] < rhs.0.arr[5] { u8::MAX } else { 0 },
              if self.0.arr[6] < rhs.0.arr[6] { u8::MAX } else { 0 },
              if self.0.arr[7] < rhs.0.arr[7] { u8::MAX } else { 0 },
              if self.0.arr[8] < rhs.0.arr[8] { u8::MAX } else { 0 },
              if self.0.arr[9] < rhs.0.arr[9] { u8::MAX } else { 0 },
              if self.0.arr[10] < rhs.0.arr[10] { u8::MAX } else { 0 },
              if self.0.arr[11] < rhs.0.arr[11] { u8::MAX } else { 0 },
              if self.0.arr[12] < rhs.0.arr[12] { u8::MAX } else { 0 },
              if self.0.arr[13] < rhs.0.arr[13] { u8::MAX } else { 0 },
              if self.0.arr[14] < rhs.0.arr[14] { u8::MAX } else { 0 },
              if self.0.arr[15] < rhs.0.arr[15] { u8::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_gt_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            // Convert from u8 to i8.
            let offset = Self::splat(0x80);
            let self_i8 = (self ^ offset).0;
            let rhs_i8 = (rhs ^ offset).0;
            Self(_mm_cmpgt_epi8(self_i8, rhs_i8))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_gt(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vcgtq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              if self.0.arr[0] > rhs.0.arr[0] { u8::MAX } else { 0 },
              if self.0.arr[1] > rhs.0.arr[1] { u8::MAX } else { 0 },
              if self.0.arr[2] > rhs.0.arr[2] { u8::MAX } else { 0 },
              if self.0.arr[3] > rhs.0.arr[3] { u8::MAX } else { 0 },
              if self.0.arr[4] > rhs.0.arr[4] { u8::MAX } else { 0 },
              if self.0.arr[5] > rhs.0.arr[5] { u8::MAX } else { 0 },
              if self.0.arr[6] > rhs.0.arr[6] { u8::MAX } else { 0 },
              if self.0.arr[7] > rhs.0.arr[7] { u8::MAX } else { 0 },
              if self.0.arr[8] > rhs.0.arr[8] { u8::MAX } else { 0 },
              if self.0.arr[9] > rhs.0.arr[9] { u8::MAX } else { 0 },
              if self.0.arr[10] > rhs.0.arr[10] { u8::MAX } else { 0 },
              if self.0.arr[11] > rhs.0.arr[11] { u8::MAX } else { 0 },
              if self.0.arr[12] > rhs.0.arr[12] { u8::MAX } else { 0 },
              if self.0.arr[13] > rhs.0.arr[13] { u8::MAX } else { 0 },
              if self.0.arr[14] > rhs.0.arr[14] { u8::MAX } else { 0 },
              if self.0.arr[15] > rhs.0.arr[15] { u8::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_le_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            // Convert from u8 to i8.
            let offset = Self::splat(0x80);
            let self_i8 = (self ^ offset).0;
            let rhs_i8 = (rhs ^ offset).0;
            // a <= b  is equivalent to  !(b < a)  or  !(a > b)
            let gt_mask = u8x16(_mm_cmpgt_epi8(self_i8, rhs_i8));
            gt_mask ^ u8x16::splat(0xFF)
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_le(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vcleq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              if self.0.arr[0] <= rhs.0.arr[0] { u8::MAX } else { 0 },
              if self.0.arr[1] <= rhs.0.arr[1] { u8::MAX } else { 0 },
              if self.0.arr[2] <= rhs.0.arr[2] { u8::MAX } else { 0 },
              if self.0.arr[3] <= rhs.0.arr[3] { u8::MAX } else { 0 },
              if self.0.arr[4] <= rhs.0.arr[4] { u8::MAX } else { 0 },
              if self.0.arr[5] <= rhs.0.arr[5] { u8::MAX } else { 0 },
              if self.0.arr[6] <= rhs.0.arr[6] { u8::MAX } else { 0 },
              if self.0.arr[7] <= rhs.0.arr[7] { u8::MAX } else { 0 },
              if self.0.arr[8] <= rhs.0.arr[8] { u8::MAX } else { 0 },
              if self.0.arr[9] <= rhs.0.arr[9] { u8::MAX } else { 0 },
              if self.0.arr[10] <= rhs.0.arr[10] { u8::MAX } else { 0 },
              if self.0.arr[11] <= rhs.0.arr[11] { u8::MAX } else { 0 },
              if self.0.arr[12] <= rhs.0.arr[12] { u8::MAX } else { 0 },
              if self.0.arr[13] <= rhs.0.arr[13] { u8::MAX } else { 0 },
              if self.0.arr[14] <= rhs.0.arr[14] { u8::MAX } else { 0 },
              if self.0.arr[15] <= rhs.0.arr[15] { u8::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_ge_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            // Convert from u8 to i8.
            let offset = Self::splat(0x80);
            let self_i8 = (self ^ offset).0;
            let rhs_i8 = (rhs ^ offset).0;
            // a >= b  is equivalent to  !(b > a)  or  !(a < b)
            let lt_mask = u8x16(_mm_cmplt_epi8(self_i8, rhs_i8));
            lt_mask ^ u8x16::splat(0xFF)
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_ge(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vcgeq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              if self.0.arr[0] >= rhs.0.arr[0] { u8::MAX } else { 0 },
              if self.0.arr[1] >= rhs.0.arr[1] { u8::MAX } else { 0 },
              if self.0.arr[2] >= rhs.0.arr[2] { u8::MAX } else { 0 },
              if self.0.arr[3] >= rhs.0.arr[3] { u8::MAX } else { 0 },
              if self.0.arr[4] >= rhs.0.arr[4] { u8::MAX } else { 0 },
              if self.0.arr[5] >= rhs.0.arr[5] { u8::MAX } else { 0 },
              if self.0.arr[6] >= rhs.0.arr[6] { u8::MAX } else { 0 },
              if self.0.arr[7] >= rhs.0.arr[7] { u8::MAX } else { 0 },
              if self.0.arr[8] >= rhs.0.arr[8] { u8::MAX } else { 0 },
              if self.0.arr[9] >= rhs.0.arr[9] { u8::MAX } else { 0 },
              if self.0.arr[10] >= rhs.0.arr[10] { u8::MAX } else { 0 },
              if self.0.arr[11] >= rhs.0.arr[11] { u8::MAX } else { 0 },
              if self.0.arr[12] >= rhs.0.arr[12] { u8::MAX } else { 0 },
              if self.0.arr[13] >= rhs.0.arr[13] { u8::MAX } else { 0 },
              if self.0.arr[14] >= rhs.0.arr[14] { u8::MAX } else { 0 },
              if self.0.arr[15] >= rhs.0.arr[15] { u8::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn select_backend(self, if_true: Self, if_false: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse4.1")] {
            Self(_mm_blendv_epi8(if_false.0, if_true.0, self.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(v128_bitselect(if_true.0, if_false.0, self.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vbslq_u8(self.0, if_true.0, if_false.0))
          } else {
            generic_bit_blend(self, if_true, if_false)
          }
        }
    }

    #[inline]
    pub(crate) fn to_bitmask_backend(self) -> u32 {
        pick! {
          if #[cfg(target_feature="sse2")] {
            _mm_movemask_epi8(self.0) as u32
          } else if #[cfg(target_feature="simd128")] {
            u8x16_bitmask(self.0) as u32
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // as in `u8x64`, but with only the low 16 bits to extract
            let mut sums = self & Self::LANE_BITS;
            for _ in 0..3 {
              sums = sums.pairwise_add(sums);
            }
            cast::<_, u16x8>(sums).extract_const::<0>() as u32
           } else {
            ((self.0.arr[0].cast_signed() < 0) as u32) |
            ((self.0.arr[1].cast_signed() < 0) as u32) << 1 |
            ((self.0.arr[2].cast_signed() < 0) as u32) << 2 |
            ((self.0.arr[3].cast_signed() < 0) as u32) << 3 |
            ((self.0.arr[4].cast_signed() < 0) as u32) << 4 |
            ((self.0.arr[5].cast_signed() < 0) as u32) << 5 |
            ((self.0.arr[6].cast_signed() < 0) as u32) << 6 |
            ((self.0.arr[7].cast_signed() < 0) as u32) << 7 |
            ((self.0.arr[8].cast_signed() < 0) as u32) << 8 |
            ((self.0.arr[9].cast_signed() < 0) as u32) << 9 |
            ((self.0.arr[10].cast_signed() < 0) as u32) << 10 |
            ((self.0.arr[11].cast_signed() < 0) as u32) << 11 |
            ((self.0.arr[12].cast_signed() < 0) as u32) << 12 |
            ((self.0.arr[13].cast_signed() < 0) as u32) << 13 |
            ((self.0.arr[14].cast_signed() < 0) as u32) << 14 |
            ((self.0.arr[15].cast_signed() < 0) as u32) << 15
          }
        }
    }

    #[inline]
    pub(crate) fn from_bitmask_backend(bitmask: u32) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))] {
            Self(_mm_movm_epi8(bitmask as u16))
          } else if #[cfg(target_arch = "aarch64")] {
            const LANE_BYTES: u8x16 = u8x16::from_array(
              [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            );
            Self(vtstq_u8(Self(vreinterpretq_u8_u32(vdupq_n_u32(bitmask)))
              .shuffle(LANE_BYTES).0, Self::LANE_BITS.0))
          } else {
            const LANE_BYTES: u8x16 = u8x16::from_array(
              [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            );
            (cast::<u32x4, u8x16>(u32x4::splat(bitmask)).shuffle(LANE_BYTES) & Self::LANE_BITS)
              .simd_ne(Self::ZERO)
          }
        }
    }

    #[inline]
    pub(crate) fn any_backend(self) -> bool {
        pick! {
          if #[cfg(target_feature="sse2")] {
            _mm_movemask_epi8(self.0) != 0
          } else if #[cfg(target_feature="simd128")] {
            u8x16_bitmask(self.0) != 0
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            vminvq_s8(self.cast_signed().0) < 0
          } else {
            let v : [u64;2] = cast(self);
            ((v[0] | v[1]) & 0x8080808080808080) != 0
          }
        }
    }

    #[inline]
    pub(crate) fn all_backend(self) -> bool {
        pick! {
          if #[cfg(target_feature="sse2")] {
            _mm_movemask_epi8(self.0) == 0b1111_1111_1111_1111
          } else if #[cfg(target_feature="simd128")] {
            u8x16_bitmask(self.0) == 0b1111_1111_1111_1111
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            vmaxvq_s8(self.cast_signed().0) < 0
          } else {
            let v : [u64;2] = cast(self);
            (v[0] & v[1] & 0x8080808080808080) == 0x8080808080808080
          }
        }
    }

    #[inline]
    pub(crate) fn interleave_low_backend(self, other: Self) -> Self {
        pick! {
            if #[cfg(target_feature = "sse2")] {
                u8x16(_mm_unpacklo_epi8(self.0, other.0))
            } else if #[cfg(target_feature = "simd128")] {
              u8x16(u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(self.0, other.0))
            } else if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
                u8x16(vzip1q_u8(self.0, other.0))
            } else {
                u8x16::from_array([
                    self.as_array()[0], other.as_array()[0],
                    self.as_array()[1], other.as_array()[1],
                    self.as_array()[2], other.as_array()[2],
                    self.as_array()[3], other.as_array()[3],
                    self.as_array()[4], other.as_array()[4],
                    self.as_array()[5], other.as_array()[5],
                    self.as_array()[6], other.as_array()[6],
                    self.as_array()[7], other.as_array()[7],
                ])
            }
        }
    }

    #[inline]
    pub(crate) fn interleave_high_backend(self, other: Self) -> Self {
        pick! {
            if #[cfg(target_feature = "sse2")] {
                u8x16(_mm_unpackhi_epi8(self.0, other.0))
            } else if #[cfg(target_feature = "simd128")] {
                u8x16(u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(self.0, other.0))
            } else if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
                u8x16(vzip2q_u8(self.0, other.0))
            } else {
                u8x16::from_array([
                    self.as_array()[8], other.as_array()[8],
                    self.as_array()[9], other.as_array()[9],
                    self.as_array()[10], other.as_array()[10],
                    self.as_array()[11], other.as_array()[11],
                    self.as_array()[12], other.as_array()[12],
                    self.as_array()[13], other.as_array()[13],
                    self.as_array()[14], other.as_array()[14],
                    self.as_array()[15], other.as_array()[15],
                ])
            }
        }
    }

    #[inline]
    pub(crate) fn shuffle_backend(self, indices: u8x16) -> Self {
        pick! {
          if #[cfg(target_feature="ssse3")] {
            Self(_mm_shuffle_epi8(self.0, indices.0))
          } else if #[cfg(target_feature="relaxed-simd")] {
            Self(u8x16_relaxed_swizzle(self.0, indices.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_swizzle(self.0, indices.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            Self(vqtbl1q_u8(self.0, indices.0))
          } else {
            let self_array = self.to_array();
            let indices_array = indices.to_array();

            let mut result = [0; 16];
            for i in 0..16 {
              let index = indices_array[i] as usize;
              if index < 16 {
                result[i] = self_array[index];
              }
            }

            Self::from_array(result)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_backend(self, indices: u8x16) -> Self {
        pick! {
          if #[cfg(target_feature="ssse3")] {
            Self(_mm_shuffle_epi8(
              self.0,
              _mm_adds_epu8(indices.0, _mm_set1_epi8(0x70)),
            ))
          } else if #[cfg(target_feature="simd128")] {
            Self(i8x16_swizzle(self.0, indices.0))
          } else {
            // The remaining branches of `shuffle` already have the behavior we want
            self.shuffle(indices)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_backend(self, indices: u8x16) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vl"))] {
            Self(_mm_permutexvar_epi8(indices.0, self.0))
          } else {
            self.shuffle(indices & 15)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_2_backend(inputs: [Self; 2], indices: u8x16) -> u8x16 {
        pick! {
          if #[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vl"))] {
            u8x16(_mm_permutex2var_epi8(inputs[0].0, indices.0, inputs[1].0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            let table = uint8x16x2_t(inputs[0].0, inputs[1].0);
            u8x16(vqtbl2q_u8(table, indices.0))
          } else {
            inputs[0].shuffle_zeroing(indices) | inputs[1].shuffle_zeroing(indices - 16)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_2_backend(inputs: [Self; 2], indices: u8x16) -> u8x16 {
        pick! {
          if #[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vl"))] {
            inputs.shuffle(indices) & indices.simd_lt(32)
          } else {
            inputs.shuffle(indices)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_2_backend(inputs: [Self; 2], indices: u8x16) -> u8x16 {
        pick! {
          if #[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vl"))] {
            // `avx512` shuffle intrinsics are wrapping
            inputs.shuffle(indices)
          } else {
            inputs.shuffle(indices & 31)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_3_backend(inputs: [Self; 3], indices: u8x16) -> u8x16 {
        pick! {
          if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            let table = uint8x16x3_t(inputs[0].0, inputs[1].0, inputs[2].0);
            u8x16(vqtbl3q_u8(table, indices.0))
          } else {
            [inputs[0], inputs[1]].shuffle_zeroing(indices) | inputs[2].shuffle_zeroing(indices - 32)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_3_backend(inputs: [Self; 3], indices: u8x16) -> u8x16 {
        inputs.shuffle(indices)
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_3_backend(inputs: [Self; 3], indices: u8x16) -> u8x16 {
        inputs.shuffle(indices % 48)
    }

    #[inline]
    pub(crate) fn shuffle_4_backend(inputs: [Self; 4], indices: u8x16) -> u8x16 {
        pick! {
          if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            let table = uint8x16x4_t(inputs[0].0, inputs[1].0, inputs[2].0, inputs[3].0);
            u8x16(vqtbl4q_u8(table, indices.0))
          } else {
            [inputs[0], inputs[1]].shuffle_zeroing(indices)
              | [inputs[2], inputs[3]].shuffle_zeroing(indices - 32)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_4_backend(inputs: [Self; 4], indices: u8x16) -> u8x16 {
        inputs.shuffle(indices)
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_4_backend(inputs: [Self; 4], indices: u8x16) -> u8x16 {
        inputs.shuffle(indices & 63)
    }

    #[inline]
    pub(crate) fn transpose_backend(data: [Self; 16]) -> [Self; 16] {
        pick! {
          if #[cfg(target_feature="simd128")] {
            // interleaving neighbours leaves two transposes of pairs of lanes,
            // which each fit in registers
            let pairs: [[Self; 2]; 8] = cast(data);
            let low = pairs.map(|[a, b]| a.interleave_low(b));
            let high = pairs.map(|[a, b]| a.interleave_high(b));
            cast([u16x8::transpose(cast(low)), u16x8::transpose(cast(high))])
          } else {
            transpose_interleaved!(data, [a b c d e f g h], [i j k l m n o p])
          }
        }
    }

    #[inline]
    pub(crate) fn replace_const_backend<const INDEX: usize>(self, value: u8) -> Self {
        /// Because of limitations in const generics, this must have separate
        /// branches per index. This macro is used to avoid duplication.
        macro_rules! use_indices {
      (0..16 = [$($INDEX:literal),*]) => {
        pick! {
          if #[cfg(target_feature = "sse4.1")] {
            match INDEX {
              $($INDEX => Self(_mm_insert_epi8::<$INDEX>(self.0, value as i32)),)*
              16.. => unreachable!()
            }
          } else if #[cfg(target_feature = "sse2")] {
            let replace_mask = const {
              let mut replace_mask = Self::ZERO;
              if INDEX < 16 {
                replace_mask.as_mut_array()[INDEX] = u8::MAX;
              }
              replace_mask
            };

            match INDEX {
              $($INDEX => {
                let value = _mm_cvtsi32_si128(value as i32);
                let shifted_value = Self(_mm_slli_si128::<$INDEX>(value));

                replace_mask.select(shifted_value, self)
              })*
              16.. => unreachable!(),
            }
          } else if #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
          ))] {
            match INDEX {
              $($INDEX => Self(vsetq_lane_u8::<$INDEX>(value, self.0)),)*
              16.. => unreachable!(),
            }
          } else if #[cfg(target_feature = "simd128")] {
            Self(u8x16_replace_lane::<INDEX>(self.0, value))
          } else {
            let mut result = self;
            result.as_mut_array()[INDEX] = value;
            result
          }
        }
      };
    }
        use_indices! { 0..16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] }
    }

    #[inline]
    pub(crate) fn extract_const_backend<const INDEX: usize>(self) -> u8 {
        /// Because of limitations in const generics, this must have separate
        /// branches per index. This macro is used to avoid duplication.
        macro_rules! use_indices {
      (
        0..16 = [$($INDEX:literal),*],
        1..16 = [$($INDEX_FROM_1:literal),*],
        4..16 = [$($INDEX_FROM_4:literal),*]
      ) => {
        pick! {
          if #[cfg(target_feature = "sse4.1")] {
            match INDEX {
              $($INDEX => _mm_extract_epi8::<$INDEX>(self.0).cast_unsigned() as u8,)*
              16.. => unreachable!()
            }
          } else if #[cfg(all(target_feature = "sse2"))] {
            // Shift bytes so that the element at `INDEX` becomes the lowest one
            let shifted_self = match INDEX {
              0 => self.0,
              $($INDEX_FROM_1 => _mm_srli_si128::<$INDEX_FROM_1>(self.0),)*
              16.. => unreachable!(),
            };

            _mm_cvtsi128_si32(shifted_self).cast_unsigned() as u8
          } else if #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
          ))] {
            match INDEX {
              $($INDEX => vgetq_lane_u8::<$INDEX>(self.0),)*
              16.. => unreachable!(),
            }
          } else if #[cfg(target_feature = "simd128")] {
            u8x16_extract_lane::<INDEX>(self.0)
          } else {
            self.to_array()[INDEX]
          }
        }
      };
    }
        use_indices! {
          0..16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
          1..16 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
          4..16 = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        }
    }
}
}

safe_target_feature! {
// Backend of SIMD integer functions.
//
// It is important that only backends of public functions from
// `src/simd_integer.rs` are placed in this `impl` block (no unrelated items
// such as helper functions), because on the `generics` branch which cannot be
// merged until Rust `v1.102.0`, this `impl` block turns into a trait
// implementation of a `SimdIntegerBackend` trait, meaning unrelated items
// result in a compile error. There should be a utilities `impl` block at the
// bottom of the file.
impl u8x16 {
    #[inline]
    pub(crate) fn neg_backend(self) -> Self {
        pick! {
            if #[cfg(all(target_arch = "aarch64", target_feature = "neon"))] {
                Self(vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(self.0))))
            } else {
                Self::default() - self
            }
        }
    }

    #[inline]
    pub(crate) fn not_backend(self) -> Self {
        self ^ cast::<u128, u8x16>(u128::MAX)
    }

    #[inline]
    pub(crate) fn add_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_add_epi8(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_add(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vaddq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0].wrapping_add(rhs.0.arr[0]),
              self.0.arr[1].wrapping_add(rhs.0.arr[1]),
              self.0.arr[2].wrapping_add(rhs.0.arr[2]),
              self.0.arr[3].wrapping_add(rhs.0.arr[3]),
              self.0.arr[4].wrapping_add(rhs.0.arr[4]),
              self.0.arr[5].wrapping_add(rhs.0.arr[5]),
              self.0.arr[6].wrapping_add(rhs.0.arr[6]),
              self.0.arr[7].wrapping_add(rhs.0.arr[7]),
              self.0.arr[8].wrapping_add(rhs.0.arr[8]),
              self.0.arr[9].wrapping_add(rhs.0.arr[9]),
              self.0.arr[10].wrapping_add(rhs.0.arr[10]),
              self.0.arr[11].wrapping_add(rhs.0.arr[11]),
              self.0.arr[12].wrapping_add(rhs.0.arr[12]),
              self.0.arr[13].wrapping_add(rhs.0.arr[13]),
              self.0.arr[14].wrapping_add(rhs.0.arr[14]),
              self.0.arr[15].wrapping_add(rhs.0.arr[15]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn sub_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_sub_epi8(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_sub(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vsubq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0].wrapping_sub(rhs.0.arr[0]),
              self.0.arr[1].wrapping_sub(rhs.0.arr[1]),
              self.0.arr[2].wrapping_sub(rhs.0.arr[2]),
              self.0.arr[3].wrapping_sub(rhs.0.arr[3]),
              self.0.arr[4].wrapping_sub(rhs.0.arr[4]),
              self.0.arr[5].wrapping_sub(rhs.0.arr[5]),
              self.0.arr[6].wrapping_sub(rhs.0.arr[6]),
              self.0.arr[7].wrapping_sub(rhs.0.arr[7]),
              self.0.arr[8].wrapping_sub(rhs.0.arr[8]),
              self.0.arr[9].wrapping_sub(rhs.0.arr[9]),
              self.0.arr[10].wrapping_sub(rhs.0.arr[10]),
              self.0.arr[11].wrapping_sub(rhs.0.arr[11]),
              self.0.arr[12].wrapping_sub(rhs.0.arr[12]),
              self.0.arr[13].wrapping_sub(rhs.0.arr[13]),
              self.0.arr[14].wrapping_sub(rhs.0.arr[14]),
              self.0.arr[15].wrapping_sub(rhs.0.arr[15]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn mul_backend(self, rhs: Self) -> Self {
        // For x86 and wasm, this technically can be done explicitly by converting
        // to `i16` then converting back after multiplication, but that may not
        // actually be faster than auto-vectorization.
        pick! {
          if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vmulq_u8(self.0, rhs.0))
          } else {
            let self_array: [u8; 16] = cast(self);
            let rhs_array: [u8; 16] = cast(rhs);

            Self::from_array([
              self_array[0].wrapping_mul(rhs_array[0]),
              self_array[1].wrapping_mul(rhs_array[1]),
              self_array[2].wrapping_mul(rhs_array[2]),
              self_array[3].wrapping_mul(rhs_array[3]),
              self_array[4].wrapping_mul(rhs_array[4]),
              self_array[5].wrapping_mul(rhs_array[5]),
              self_array[6].wrapping_mul(rhs_array[6]),
              self_array[7].wrapping_mul(rhs_array[7]),
              self_array[8].wrapping_mul(rhs_array[8]),
              self_array[9].wrapping_mul(rhs_array[9]),
              self_array[10].wrapping_mul(rhs_array[10]),
              self_array[11].wrapping_mul(rhs_array[11]),
              self_array[12].wrapping_mul(rhs_array[12]),
              self_array[13].wrapping_mul(rhs_array[13]),
              self_array[14].wrapping_mul(rhs_array[14]),
              self_array[15].wrapping_mul(rhs_array[15]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn bitand_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_and_si128(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(v128_and(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vandq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0] & rhs.0.arr[0],
              self.0.arr[1] & rhs.0.arr[1],
              self.0.arr[2] & rhs.0.arr[2],
              self.0.arr[3] & rhs.0.arr[3],
              self.0.arr[4] & rhs.0.arr[4],
              self.0.arr[5] & rhs.0.arr[5],
              self.0.arr[6] & rhs.0.arr[6],
              self.0.arr[7] & rhs.0.arr[7],
              self.0.arr[8] & rhs.0.arr[8],
              self.0.arr[9] & rhs.0.arr[9],
              self.0.arr[10] & rhs.0.arr[10],
              self.0.arr[11] & rhs.0.arr[11],
              self.0.arr[12] & rhs.0.arr[12],
              self.0.arr[13] & rhs.0.arr[13],
              self.0.arr[14] & rhs.0.arr[14],
              self.0.arr[15] & rhs.0.arr[15],
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn bitor_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_or_si128(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(v128_or(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vorrq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0] | rhs.0.arr[0],
              self.0.arr[1] | rhs.0.arr[1],
              self.0.arr[2] | rhs.0.arr[2],
              self.0.arr[3] | rhs.0.arr[3],
              self.0.arr[4] | rhs.0.arr[4],
              self.0.arr[5] | rhs.0.arr[5],
              self.0.arr[6] | rhs.0.arr[6],
              self.0.arr[7] | rhs.0.arr[7],
              self.0.arr[8] | rhs.0.arr[8],
              self.0.arr[9] | rhs.0.arr[9],
              self.0.arr[10] | rhs.0.arr[10],
              self.0.arr[11] | rhs.0.arr[11],
              self.0.arr[12] | rhs.0.arr[12],
              self.0.arr[13] | rhs.0.arr[13],
              self.0.arr[14] | rhs.0.arr[14],
              self.0.arr[15] | rhs.0.arr[15],
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn bitxor_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_xor_si128(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(v128_xor(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(veorq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0] ^ rhs.0.arr[0],
              self.0.arr[1] ^ rhs.0.arr[1],
              self.0.arr[2] ^ rhs.0.arr[2],
              self.0.arr[3] ^ rhs.0.arr[3],
              self.0.arr[4] ^ rhs.0.arr[4],
              self.0.arr[5] ^ rhs.0.arr[5],
              self.0.arr[6] ^ rhs.0.arr[6],
              self.0.arr[7] ^ rhs.0.arr[7],
              self.0.arr[8] ^ rhs.0.arr[8],
              self.0.arr[9] ^ rhs.0.arr[9],
              self.0.arr[10] ^ rhs.0.arr[10],
              self.0.arr[11] ^ rhs.0.arr[11],
              self.0.arr[12] ^ rhs.0.arr[12],
              self.0.arr[13] ^ rhs.0.arr[13],
              self.0.arr[14] ^ rhs.0.arr[14],
              self.0.arr[15] ^ rhs.0.arr[15],
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_add_backend(self) -> u8 {
        #[allow(dead_code)]
        const SHUFFLE_1: u8x16
          = u8x16::from_array([8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_2: u8x16
          = u8x16::from_array([4, 5, 6, 7, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_3: u8x16
          = u8x16::from_array([2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_4: u8x16
          = u8x16::from_array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

        pick! {
          if #[cfg(target_feature="ssse3")] {
            let rhs = _mm_shuffle_epi8(self.0, SHUFFLE_1.0);
            let sum = _mm_add_epi8(self.0, rhs);
            let rhs = _mm_shuffle_epi8(sum, SHUFFLE_2.0);
            let sum = _mm_add_epi8(sum, rhs);
            let rhs = _mm_shuffle_epi8(sum, SHUFFLE_3.0);
            let sum = _mm_add_epi8(sum, rhs);
            let rhs = _mm_shuffle_epi8(sum, SHUFFLE_4.0);
            let sum = _mm_add_epi8(sum, rhs);
            _mm_cvtsi128_si32(sum) as u8
          } else if #[cfg(target_feature="simd128")] {
            // the low 8 bits of the sum of the pairs are the wrapping sum
            u16x8(u16x8_extadd_pairwise_u8x16(self.0)).reduce_add() as u8
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            vaddvq_u8(self.0)
          } else {
            let array: [u8; 16] = cast(self);
            array.into_iter().reduce(u8::wrapping_add).unwrap()
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_mul_backend(self) -> u8 {
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            const HIGH_64: u8x16
              = u8x16::from_array([8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0]);
            const HIGH_32: u8x16
              = u8x16::from_array([4, 5, 6, 7, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
            const HIGH_16: u8x16
              = u8x16::from_array([2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            const HIGH_8: u8x16
              = u8x16::from_array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

            let high_64 = vqtbl1q_u8(self.0, HIGH_64.0);
            let reduce_64 = vmulq_u8(self.0, high_64);
            let high_32 = vqtbl1q_u8(reduce_64, HIGH_32.0);
            let reduce_32 = vmulq_u8(reduce_64, high_32);
            let high_16 = vqtbl1q_u8(reduce_32, HIGH_16.0);
            let reduce_16 = vmulq_u8(reduce_32, high_16);
            let high_8 = vqtbl1q_u8(reduce_16, HIGH_8.0);
            let reduce_8 = vmulq_u8(reduce_16, high_8);
            vgetq_lane_u8::<0>(reduce_8)
          } else {
            self.to_array().into_iter().reduce(u8::wrapping_mul).unwrap()
          }
        }
    }

    #[inline]
    pub(crate) fn count_ones_backend(self) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bitalg", target_feature="avx512vl"))] {
            Self(_mm_popcnt_epi8(self.0))
          } else if #[cfg(target_feature="ssse3")] {
            // Look up the counts of the low and high 4 bits of each element
            const COUNTS: u8x16 = u8x16::from_array([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4]);
            COUNTS.shuffle(self & 0xF) + COUNTS.shuffle(self >> 4)
          } else if #[cfg(target_feature="sse2")] {
            // Add up the bits in pairs, then in groups of 4 and 8
            let pairs = self - ((self >> 1) & 0x55_u8);
            let nibbles = (pairs & 0x33_u8) + ((pairs >> 2) & 0x33_u8);
            // The bits that a 16-bit shift moves in from the neighbouring element
            // are masked out at the end
            let high_nibbles: Self = cast(cast::<u8x16, u16x8>(nibbles) >> 4);
            (nibbles + high_nibbles) & 0xF_u8
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_popcnt(self.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            Self(vcntq_u8(self.0))
          } else {
            Self::from_array(self.to_array().map(|x| x.count_ones() as u8))
          }
        }
    }

    #[inline]
    pub(crate) fn bitselect_backend(self, if_one: Self, if_zero: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_or_si128(_mm_and_si128(if_one.0, self.0), _mm_andnot_si128(self.0, if_zero.0)))
          } else if #[cfg(target_feature="simd128")] {
            Self(v128_bitselect(if_one.0, if_zero.0, self.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vbslq_u8(self.0, if_one.0, if_zero.0))
          } else {
            generic_bit_blend(self, if_one, if_zero)
          }
        }
    }

    #[inline]
    pub(crate) fn shl_backend(self, rhs: Self) -> Self {
        // For x86, this technically can be done explicitly by converting
        // to `u16` or `u32` then converting back after multiplication, but that may
        // not actually be faster than auto-vectorization.
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            // Mask `rhs` to 7 to match `wrapping_shl`.
            let shift_by = vreinterpretq_s8_u8(vandq_u8(rhs.0, vmovq_n_u8(7)));
            Self(vshlq_u8(self.0, shift_by))
          } else {
            let self_array: [u8; 16] = cast(self);
            let rhs_array: [u8; 16] = cast(rhs);

            Self::from_array([
              self_array[0].wrapping_shl(rhs_array[0] as u32),
              self_array[1].wrapping_shl(rhs_array[1] as u32),
              self_array[2].wrapping_shl(rhs_array[2] as u32),
              self_array[3].wrapping_shl(rhs_array[3] as u32),
              self_array[4].wrapping_shl(rhs_array[4] as u32),
              self_array[5].wrapping_shl(rhs_array[5] as u32),
              self_array[6].wrapping_shl(rhs_array[6] as u32),
              self_array[7].wrapping_shl(rhs_array[7] as u32),
              self_array[8].wrapping_shl(rhs_array[8] as u32),
              self_array[9].wrapping_shl(rhs_array[9] as u32),
              self_array[10].wrapping_shl(rhs_array[10] as u32),
              self_array[11].wrapping_shl(rhs_array[11] as u32),
              self_array[12].wrapping_shl(rhs_array[12] as u32),
              self_array[13].wrapping_shl(rhs_array[13] as u32),
              self_array[14].wrapping_shl(rhs_array[14] as u32),
              self_array[15].wrapping_shl(rhs_array[15] as u32),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn shl_scalar_backend(self, rhs: u32) -> Self {
        // For x86, this technically can be done explicitly by converting
        // to `u16` or `u32` then converting back after multiplication, but that
        // may not actually be faster than auto-vectorization.
        pick! {
          if #[cfg(target_feature="simd128")] {
            // Mask `rhs` to 7 to match `wrapping_shl`.
            Self(u8x16_shl(self.0, rhs & 7))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // Mask `rhs` to 7 to match `wrapping_shl`.
            Self(vshlq_u8(self.0, vmovq_n_s8(rhs as i8 & 7)))
          } else {
            let values: u16x8 = cast(self);
            let shift = rhs & 7;
            let shifted = values << shift;
            let crossed = u16x8::splat(!((0x00FFu16 << shift) & 0xFF00));
            cast(shifted & crossed)
          }
        }
    }

    #[inline]
    pub(crate) fn shr_backend(self, rhs: Self) -> Self {
        // For x86, this technically can be done explicitly by converting
        // to `u16` or `u32` then converting back after multiplication, but that may
        // not actually be faster than auto-vectorization.
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            // Mask `rhs` to 7 to match `wrapping_shr`, and negate it because
            // there is no shift-right intrinsic.
            let neg_rhs = vnegq_s8(vreinterpretq_s8_u8(vandq_u8(rhs.0, vmovq_n_u8(7))));
            Self(vshlq_u8(self.0, neg_rhs))
          } else {
            let self_array: [u8; 16] = cast(self);
            let rhs_array: [u8; 16] = cast(rhs);

            Self::from_array([
              self_array[0].wrapping_shr(rhs_array[0] as u32),
              self_array[1].wrapping_shr(rhs_array[1] as u32),
              self_array[2].wrapping_shr(rhs_array[2] as u32),
              self_array[3].wrapping_shr(rhs_array[3] as u32),
              self_array[4].wrapping_shr(rhs_array[4] as u32),
              self_array[5].wrapping_shr(rhs_array[5] as u32),
              self_array[6].wrapping_shr(rhs_array[6] as u32),
              self_array[7].wrapping_shr(rhs_array[7] as u32),
              self_array[8].wrapping_shr(rhs_array[8] as u32),
              self_array[9].wrapping_shr(rhs_array[9] as u32),
              self_array[10].wrapping_shr(rhs_array[10] as u32),
              self_array[11].wrapping_shr(rhs_array[11] as u32),
              self_array[12].wrapping_shr(rhs_array[12] as u32),
              self_array[13].wrapping_shr(rhs_array[13] as u32),
              self_array[14].wrapping_shr(rhs_array[14] as u32),
              self_array[15].wrapping_shr(rhs_array[15] as u32),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn shr_scalar_backend(self, rhs: u32) -> Self {
        // For x86, this technically can be done explicitly by converting
        // to `u16` or `u32` then converting back after multiplication, but that
        // may not actually be faster than auto-vectorization.
        pick! {
          if #[cfg(target_feature="simd128")] {
            // Mask `rhs` to 7 to match `wrapping_shr`.
            Self(u8x16_shr(self.0, rhs & 7))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // Mask `rhs` to 7 to match `wrapping_shr`, and negate it because
            // there is no shift-right intrinsic.
            Self(vshlq_u8(self.0, vmovq_n_s8(-(rhs as i8 & 7))))
          } else {
            let values: u16x8 = cast(self);
            let shift = rhs & 7;
            let shifted = values >> shift;
            let crossed = u16x8::splat(!((0xFF00u16 >> shift) & 0x00FF));
            cast(shifted & crossed)
          }
        }
    }

    #[inline]
    pub(crate) fn max_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_max_epu8(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_max(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vmaxq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0].max(rhs.0.arr[0]),
              self.0.arr[1].max(rhs.0.arr[1]),
              self.0.arr[2].max(rhs.0.arr[2]),
              self.0.arr[3].max(rhs.0.arr[3]),
              self.0.arr[4].max(rhs.0.arr[4]),
              self.0.arr[5].max(rhs.0.arr[5]),
              self.0.arr[6].max(rhs.0.arr[6]),
              self.0.arr[7].max(rhs.0.arr[7]),
              self.0.arr[8].max(rhs.0.arr[8]),
              self.0.arr[9].max(rhs.0.arr[9]),
              self.0.arr[10].max(rhs.0.arr[10]),
              self.0.arr[11].max(rhs.0.arr[11]),
              self.0.arr[12].max(rhs.0.arr[12]),
              self.0.arr[13].max(rhs.0.arr[13]),
              self.0.arr[14].max(rhs.0.arr[14]),
              self.0.arr[15].max(rhs.0.arr[15]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn min_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_min_epu8(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_min(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vminq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0].min(rhs.0.arr[0]),
              self.0.arr[1].min(rhs.0.arr[1]),
              self.0.arr[2].min(rhs.0.arr[2]),
              self.0.arr[3].min(rhs.0.arr[3]),
              self.0.arr[4].min(rhs.0.arr[4]),
              self.0.arr[5].min(rhs.0.arr[5]),
              self.0.arr[6].min(rhs.0.arr[6]),
              self.0.arr[7].min(rhs.0.arr[7]),
              self.0.arr[8].min(rhs.0.arr[8]),
              self.0.arr[9].min(rhs.0.arr[9]),
              self.0.arr[10].min(rhs.0.arr[10]),
              self.0.arr[11].min(rhs.0.arr[11]),
              self.0.arr[12].min(rhs.0.arr[12]),
              self.0.arr[13].min(rhs.0.arr[13]),
              self.0.arr[14].min(rhs.0.arr[14]),
              self.0.arr[15].min(rhs.0.arr[15]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_max_backend(self) -> u8 {
        #[allow(dead_code)]
        const SHUFFLE_1: u8x16
          = u8x16::from_array([8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_2: u8x16
          = u8x16::from_array([4, 5, 6, 7, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_3: u8x16
          = u8x16::from_array([2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_4: u8x16
          = u8x16::from_array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

        pick! {
          if #[cfg(target_feature="ssse3")] {
            let rhs = _mm_shuffle_epi8(self.0, SHUFFLE_1.0);
            let max = _mm_max_epu8(self.0, rhs);
            let rhs = _mm_shuffle_epi8(max, SHUFFLE_2.0);
            let max = _mm_max_epu8(max, rhs);
            let rhs = _mm_shuffle_epi8(max, SHUFFLE_3.0);
            let max = _mm_max_epu8(max, rhs);
            let rhs = _mm_shuffle_epi8(max, SHUFFLE_4.0);
            let max = _mm_max_epu8(max, rhs);
            _mm_cvtsi128_si32(max) as u8
          } else if #[cfg(target_feature="simd128")] {
            let rhs = u8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(self.0, self.0);
            let max = u8x16_max(self.0, rhs);
            let rhs = u8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0>(max, max);
            let max = u8x16_max(max, rhs);
            let rhs = u8x16_shuffle::<2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(max, max);
            let max = u8x16_max(max, rhs);
            let rhs = u8x16_shuffle::<1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(max, max);
            let max = u8x16_max(max, rhs);
            u8x16_extract_lane::<0>(max)
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            vmaxvq_u8(self.0)
          } else {
            let array: [u8; 16] = cast(self);
            array.into_iter().reduce(u8::max).unwrap()
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_min_backend(self) -> u8 {
        #[allow(dead_code)]
        const SHUFFLE_1: u8x16
          = u8x16::from_array([8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_2: u8x16
          = u8x16::from_array([4, 5, 6, 7, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_3: u8x16
          = u8x16::from_array([2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        #[allow(dead_code)]
        const SHUFFLE_4: u8x16
          = u8x16::from_array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

        pick! {
          if #[cfg(target_feature="ssse3")] {
            let rhs = _mm_shuffle_epi8(self.0, SHUFFLE_1.0);
            let min = _mm_min_epu8(self.0, rhs);
            let rhs = _mm_shuffle_epi8(min, SHUFFLE_2.0);
            let min = _mm_min_epu8(min, rhs);
            let rhs = _mm_shuffle_epi8(min, SHUFFLE_3.0);
            let min = _mm_min_epu8(min, rhs);
            let rhs = _mm_shuffle_epi8(min, SHUFFLE_4.0);
            let min = _mm_min_epu8(min, rhs);
            _mm_cvtsi128_si32(min) as u8
          } else if #[cfg(target_feature="simd128")] {
            let rhs = u8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(self.0, self.0);
            let min = u8x16_min(self.0, rhs);
            let rhs = u8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0>(min, min);
            let min = u8x16_min(min, rhs);
            let rhs = u8x16_shuffle::<2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(min, min);
            let min = u8x16_min(min, rhs);
            let rhs = u8x16_shuffle::<1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(min, min);
            let min = u8x16_min(min, rhs);
            u8x16_extract_lane::<0>(min)
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            vminvq_u8(self.0)
          } else {
            let array: [u8; 16] = cast(self);
            array.into_iter().reduce(u8::min).unwrap()
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shl_backend(self, rhs: Self) -> Self {
        // For x86, this technically can be done explicitly by converting to `u16`
        // or `u32` then converting back after multiplication, but that may not
        // actually be faster than auto-vectorization.
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            Self(vshlq_u8(self.0, vreinterpretq_s8_u8(rhs.0))) & rhs.simd_lt(8)
          } else {
            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            Self::from_array([
              self_array[0].unbounded_shl(rhs_array[0] as u32),
              self_array[1].unbounded_shl(rhs_array[1] as u32),
              self_array[2].unbounded_shl(rhs_array[2] as u32),
              self_array[3].unbounded_shl(rhs_array[3] as u32),
              self_array[4].unbounded_shl(rhs_array[4] as u32),
              self_array[5].unbounded_shl(rhs_array[5] as u32),
              self_array[6].unbounded_shl(rhs_array[6] as u32),
              self_array[7].unbounded_shl(rhs_array[7] as u32),
              self_array[8].unbounded_shl(rhs_array[8] as u32),
              self_array[9].unbounded_shl(rhs_array[9] as u32),
              self_array[10].unbounded_shl(rhs_array[10] as u32),
              self_array[11].unbounded_shl(rhs_array[11] as u32),
              self_array[12].unbounded_shl(rhs_array[12] as u32),
              self_array[13].unbounded_shl(rhs_array[13] as u32),
              self_array[14].unbounded_shl(rhs_array[14] as u32),
              self_array[15].unbounded_shl(rhs_array[15] as u32),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shl_scalar_backend(self, rhs: u32) -> Self {
        // For x86, this technically can be done explicitly by converting
        // to `u16` or `u32` then converting back after multiplication, but that
        // may not actually be faster than auto-vectorization.
        pick! {
          if #[cfg(target_feature="simd128")] {
            // The intrinsic performs wrapping shift so we need to mask the result.
            if rhs >= 8 { Self::ZERO } else { Self(u8x16_shl(self.0, rhs)) }
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // The intrinsic has different semantics so we need to saturate `rhs`.
            Self(vshlq_u8(self.0, vmovq_n_s8(rhs.min(i8::MAX as u32) as i8)))
          } else {
            let values: u16x8 = cast(self);
            let shifted = values.unbounded_shl_scalar(rhs);
            let crossed = u16x8::splat(!(0x00FFu16.wrapping_shl(rhs) & 0xFF00));
            cast(shifted & crossed)
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shr_backend(self, rhs: Self) -> Self {
        // For x86, this technically can be done explicitly by converting
        // to `u16` or `u32` then converting back after multiplication, but that may
        // not actually be faster than auto-vectorization.
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            // Negate `rhs` because there is no direct shift-right intrinsic, and
            // mask to hide `rhs` overflow.
            Self(vshlq_u8(self.0, vnegq_s8(vreinterpretq_s8_u8(rhs.0)))) & rhs.simd_lt(8)
          } else {
            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            Self::from_array([
              self_array[0].unbounded_shr(rhs_array[0] as u32),
              self_array[1].unbounded_shr(rhs_array[1] as u32),
              self_array[2].unbounded_shr(rhs_array[2] as u32),
              self_array[3].unbounded_shr(rhs_array[3] as u32),
              self_array[4].unbounded_shr(rhs_array[4] as u32),
              self_array[5].unbounded_shr(rhs_array[5] as u32),
              self_array[6].unbounded_shr(rhs_array[6] as u32),
              self_array[7].unbounded_shr(rhs_array[7] as u32),
              self_array[8].unbounded_shr(rhs_array[8] as u32),
              self_array[9].unbounded_shr(rhs_array[9] as u32),
              self_array[10].unbounded_shr(rhs_array[10] as u32),
              self_array[11].unbounded_shr(rhs_array[11] as u32),
              self_array[12].unbounded_shr(rhs_array[12] as u32),
              self_array[13].unbounded_shr(rhs_array[13] as u32),
              self_array[14].unbounded_shr(rhs_array[14] as u32),
              self_array[15].unbounded_shr(rhs_array[15] as u32),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shr_scalar_backend(self, rhs: u32) -> Self {
        // For x86, this technically can be done explicitly by converting
        // to `u16` or `u32` then converting back after multiplication, but that
        // may not actually be faster than auto-vectorization.
        pick! {
          if #[cfg(target_feature="simd128")] {
            if rhs < 8 { Self(u8x16_shr(self.0, rhs)) } else { Self::ZERO }
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // Negate `rhs` because there is no direct shift-right intrinsic, and
            // restrict it to prevent overflow.
            Self(vshlq_u8(self.0, vmovq_n_s8(-rhs.min(8).cast_signed() as i8)))
          } else {
            let values: u16x8 = cast(self);
            let shifted = values.unbounded_shr_scalar(rhs);
            let crossed = u16x8::splat(!(0xFF00u16.wrapping_shr(rhs) & 0x00FF));
            cast(shifted & crossed)
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_add_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_adds_epu8(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_add_sat(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vqaddq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0].saturating_add(rhs.0.arr[0]),
              self.0.arr[1].saturating_add(rhs.0.arr[1]),
              self.0.arr[2].saturating_add(rhs.0.arr[2]),
              self.0.arr[3].saturating_add(rhs.0.arr[3]),
              self.0.arr[4].saturating_add(rhs.0.arr[4]),
              self.0.arr[5].saturating_add(rhs.0.arr[5]),
              self.0.arr[6].saturating_add(rhs.0.arr[6]),
              self.0.arr[7].saturating_add(rhs.0.arr[7]),
              self.0.arr[8].saturating_add(rhs.0.arr[8]),
              self.0.arr[9].saturating_add(rhs.0.arr[9]),
              self.0.arr[10].saturating_add(rhs.0.arr[10]),
              self.0.arr[11].saturating_add(rhs.0.arr[11]),
              self.0.arr[12].saturating_add(rhs.0.arr[12]),
              self.0.arr[13].saturating_add(rhs.0.arr[13]),
              self.0.arr[14].saturating_add(rhs.0.arr[14]),
              self.0.arr[15].saturating_add(rhs.0.arr[15]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_sub_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_subs_epu8(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u8x16_sub_sat(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vqsubq_u8(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0].saturating_sub(rhs.0.arr[0]),
              self.0.arr[1].saturating_sub(rhs.0.arr[1]),
              self.0.arr[2].saturating_sub(rhs.0.arr[2]),
              self.0.arr[3].saturating_sub(rhs.0.arr[3]),
              self.0.arr[4].saturating_sub(rhs.0.arr[4]),
              self.0.arr[5].saturating_sub(rhs.0.arr[5]),
              self.0.arr[6].saturating_sub(rhs.0.arr[6]),
              self.0.arr[7].saturating_sub(rhs.0.arr[7]),
              self.0.arr[8].saturating_sub(rhs.0.arr[8]),
              self.0.arr[9].saturating_sub(rhs.0.arr[9]),
              self.0.arr[10].saturating_sub(rhs.0.arr[10]),
              self.0.arr[11].saturating_sub(rhs.0.arr[11]),
              self.0.arr[12].saturating_sub(rhs.0.arr[12]),
              self.0.arr[13].saturating_sub(rhs.0.arr[13]),
              self.0.arr[14].saturating_sub(rhs.0.arr[14]),
              self.0.arr[15].saturating_sub(rhs.0.arr[15]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_mul_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            let [low, high] = cast::<u16x16, [u16x8; 2]>(self.widening_mul(rhs));

            Self(vqmovn_high_u16(vqmovn_u16(low.0), high.0))
          } else if #[cfg(all(target_feature="avx512bw", target_feature="avx512vl"))] {
            Self(_mm256_cvtusepi16_epi8(self.widening_mul(rhs).0))
          } else if #[cfg(any(target_feature="ssse3", target_feature="simd128"))] {
            // Narrowing saturates, but reads products from 32768 up as negative.
            // `abs` makes them positive and leaves them above 255. It can't do
            // that for 32768 itself, but no two bytes have that product: it's
            // 2^15, and a byte is divisible by 2^7 at most.
            let products = cast::<u16x16, i16x16>(self.widening_mul(rhs)).abs();
            let [low, high] = cast::<i16x16, [i16x8; 2]>(products);

            Self::narrow_i16x8(low, high)
          } else if #[cfg(target_feature="sse2")] {
            // Narrowing saturates, but reads products from 32768 up as negative.
            // Such products need both inputs to be at least 128, and even 128 * 128
            // is above 255, so the result is 255 for all such inputs. Checking the
            // inputs is faster than `abs`, which has no instruction before SSSE3.
            let [low, high] = cast::<u16x16, [i16x8; 2]>(self.widening_mul(rhs));
            let both_large = cast::<u8x16, i8x16>(self & rhs).is_negative();

            Self::narrow_i16x8(low, high) | cast::<i8x16, u8x16>(both_large)
          } else {
            let (low, high) = self.mul_keep_low_high(rhs);
            low | high.simd_ne(Self::ZERO)
          }
        }
    }

    #[inline]
    pub(crate) fn overflowing_mul_backend(self, rhs: Self) -> (Self, Self) {
        let (low, high) = self.mul_keep_low_high(rhs);
        let overflow = high.simd_ne(Self::ZERO);
        (low, overflow)
    }

    #[inline]
    pub(crate) fn widening_mul_backend(self, rhs: Self) -> u16x16 {
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            let low_wide_mul = vmull_u8(vget_low_u8(self.0), vget_low_u8(rhs.0));
            let high_wide_mul = vmull_u8(vget_high_u8(self.0), vget_high_u8(rhs.0));

            u16x16(crate::u16x16_backend::Inner {
              lo: u16x8(low_wide_mul),
              hi: u16x8(high_wide_mul),
            })
          } else if #[cfg(target_feature="simd128")] {
            cast([
              u16x8(u16x8_extmul_low_u8x16(self.0, rhs.0)),
              u16x8(u16x8_extmul_high_u8x16(self.0, rhs.0)),
            ])
          } else {
            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            u16x16::from_array([
              (self_array[0] as u16).wrapping_mul(rhs_array[0] as u16),
              (self_array[1] as u16).wrapping_mul(rhs_array[1] as u16),
              (self_array[2] as u16).wrapping_mul(rhs_array[2] as u16),
              (self_array[3] as u16).wrapping_mul(rhs_array[3] as u16),
              (self_array[4] as u16).wrapping_mul(rhs_array[4] as u16),
              (self_array[5] as u16).wrapping_mul(rhs_array[5] as u16),
              (self_array[6] as u16).wrapping_mul(rhs_array[6] as u16),
              (self_array[7] as u16).wrapping_mul(rhs_array[7] as u16),
              (self_array[8] as u16).wrapping_mul(rhs_array[8] as u16),
              (self_array[9] as u16).wrapping_mul(rhs_array[9] as u16),
              (self_array[10] as u16).wrapping_mul(rhs_array[10] as u16),
              (self_array[11] as u16).wrapping_mul(rhs_array[11] as u16),
              (self_array[12] as u16).wrapping_mul(rhs_array[12] as u16),
              (self_array[13] as u16).wrapping_mul(rhs_array[13] as u16),
              (self_array[14] as u16).wrapping_mul(rhs_array[14] as u16),
              (self_array[15] as u16).wrapping_mul(rhs_array[15] as u16),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn mul_keep_low_high_backend(self, rhs: Self) -> (Self, Self) {
        pick! {
          if #[cfg(any(all(target_feature="avx2", not(target_feature="avx512bw")), target_feature="simd128", all(target_feature="neon", target_arch="aarch64")))] {
            Self::split_low_high(self.widening_mul(rhs))
          } else if #[cfg(all(target_feature="sse2", not(target_feature="avx2")))] {
            let [even, odd] = self.mul_even_odd(rhs);
            Self::join_even_odd(even, odd)
          } else {
            // TODO(perf): This implementation looks quite bad. Is there a better
            // one?

            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            let widening_mul = [
              (self_array[0] as u16).wrapping_mul(rhs_array[0] as u16),
              (self_array[1] as u16).wrapping_mul(rhs_array[1] as u16),
              (self_array[2] as u16).wrapping_mul(rhs_array[2] as u16),
              (self_array[3] as u16).wrapping_mul(rhs_array[3] as u16),
              (self_array[4] as u16).wrapping_mul(rhs_array[4] as u16),
              (self_array[5] as u16).wrapping_mul(rhs_array[5] as u16),
              (self_array[6] as u16).wrapping_mul(rhs_array[6] as u16),
              (self_array[7] as u16).wrapping_mul(rhs_array[7] as u16),
              (self_array[8] as u16).wrapping_mul(rhs_array[8] as u16),
              (self_array[9] as u16).wrapping_mul(rhs_array[9] as u16),
              (self_array[10] as u16).wrapping_mul(rhs_array[10] as u16),
              (self_array[11] as u16).wrapping_mul(rhs_array[11] as u16),
              (self_array[12] as u16).wrapping_mul(rhs_array[12] as u16),
              (self_array[13] as u16).wrapping_mul(rhs_array[13] as u16),
              (self_array[14] as u16).wrapping_mul(rhs_array[14] as u16),
              (self_array[15] as u16).wrapping_mul(rhs_array[15] as u16),
            ];

            (
              Self::from_array([
                widening_mul[0] as u8,
                widening_mul[1] as u8,
                widening_mul[2] as u8,
                widening_mul[3] as u8,
                widening_mul[4] as u8,
                widening_mul[5] as u8,
                widening_mul[6] as u8,
                widening_mul[7] as u8,
                widening_mul[8] as u8,
                widening_mul[9] as u8,
                widening_mul[10] as u8,
                widening_mul[11] as u8,
                widening_mul[12] as u8,
                widening_mul[13] as u8,
                widening_mul[14] as u8,
                widening_mul[15] as u8,
              ]),
              Self::from_array([
                (widening_mul[0] >> 8) as u8,
                (widening_mul[1] >> 8) as u8,
                (widening_mul[2] >> 8) as u8,
                (widening_mul[3] >> 8) as u8,
                (widening_mul[4] >> 8) as u8,
                (widening_mul[5] >> 8) as u8,
                (widening_mul[6] >> 8) as u8,
                (widening_mul[7] >> 8) as u8,
                (widening_mul[8] >> 8) as u8,
                (widening_mul[9] >> 8) as u8,
                (widening_mul[10] >> 8) as u8,
                (widening_mul[11] >> 8) as u8,
                (widening_mul[12] >> 8) as u8,
                (widening_mul[13] >> 8) as u8,
                (widening_mul[14] >> 8) as u8,
                (widening_mul[15] >> 8) as u8,
              ]),
            )
          }
        }
    }

    #[inline]
    pub(crate) fn mul_keep_high_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(any(target_feature="avx512bw", all(target_feature="sse2", not(target_feature="avx2"))))] {
            self.mul_even_odd_high(rhs)
          } else if #[cfg(any(target_feature="avx2", target_feature="simd128", all(target_feature="neon", target_arch="aarch64")))] {
            self.mul_keep_low_high(rhs).1
          } else {
            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            Self::from_array([
              ((self_array[0] as u16).wrapping_mul(rhs_array[0] as u16) >> 8) as u8,
              ((self_array[1] as u16).wrapping_mul(rhs_array[1] as u16) >> 8) as u8,
              ((self_array[2] as u16).wrapping_mul(rhs_array[2] as u16) >> 8) as u8,
              ((self_array[3] as u16).wrapping_mul(rhs_array[3] as u16) >> 8) as u8,
              ((self_array[4] as u16).wrapping_mul(rhs_array[4] as u16) >> 8) as u8,
              ((self_array[5] as u16).wrapping_mul(rhs_array[5] as u16) >> 8) as u8,
              ((self_array[6] as u16).wrapping_mul(rhs_array[6] as u16) >> 8) as u8,
              ((self_array[7] as u16).wrapping_mul(rhs_array[7] as u16) >> 8) as u8,
              ((self_array[8] as u16).wrapping_mul(rhs_array[8] as u16) >> 8) as u8,
              ((self_array[9] as u16).wrapping_mul(rhs_array[9] as u16) >> 8) as u8,
              ((self_array[10] as u16).wrapping_mul(rhs_array[10] as u16) >> 8) as u8,
              ((self_array[11] as u16).wrapping_mul(rhs_array[11] as u16) >> 8) as u8,
              ((self_array[12] as u16).wrapping_mul(rhs_array[12] as u16) >> 8) as u8,
              ((self_array[13] as u16).wrapping_mul(rhs_array[13] as u16) >> 8) as u8,
              ((self_array[14] as u16).wrapping_mul(rhs_array[14] as u16) >> 8) as u8,
              ((self_array[15] as u16).wrapping_mul(rhs_array[15] as u16) >> 8) as u8,
            ])
          }
        }
    }
}
}

safe_target_feature! {
// Backend of SIMD unsigned integer functions.
//
// It is important that only backends of public functions from
// `src/simd_unsigned.rs` are placed in this `impl` block (no unrelated items
// such as helper functions), because on the `generics` branch which cannot be
// merged until Rust `v1.102.0`, this `impl` block turns into a trait
// implementation of a `SimdUnsignedBackend` trait, meaning unrelated items
// result in a compile error. There should be a utilities `impl` block at the
// bottom of the file.
impl u8x16 {
    #[inline]
    pub(crate) fn saturating_add_signed_backend(self, rhs: i8x16) -> Self {
        pick! {
            if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
                Self(vsqaddq_u8(self.0, rhs.0))
            } else {
                let (result, overflow) = self.overflowing_add_signed(rhs);
                overflow.select(rhs.is_positive().cast_unsigned(), result)
            }
        }
    }
}
}

safe_target_feature! {
// Internal helpers and backend of inconsistent functions.
impl u8x16 {
    #[inline]
    pub(crate) fn narrow_i16x8_backend(lhs: i16x8, rhs: i16x8) -> Self {
        pick! {
            if #[cfg(target_feature = "sse2")] {
                u8x16(_mm_packus_epi16(lhs.0, rhs.0))
            } else if #[cfg(target_feature = "simd128")] {
                u8x16(u8x16_narrow_i16x8(lhs.0, rhs.0))
            } else if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
                let lhs = vqmovun_s16(lhs.0);
                let rhs = vqmovun_s16(rhs.0);
                u8x16(vcombine_u8(lhs, rhs))
            } else {
                fn clamp(a: i16) -> u8 {
                      if a < u8::MIN as i16 {
                          u8::MIN
                      } else if a > u8::MAX as i16 {
                          u8::MAX
                      } else {
                          a as u8
                      }
                }

                Self::from_array([
                    clamp(lhs.as_array()[0]),
                    clamp(lhs.as_array()[1]),
                    clamp(lhs.as_array()[2]),
                    clamp(lhs.as_array()[3]),
                    clamp(lhs.as_array()[4]),
                    clamp(lhs.as_array()[5]),
                    clamp(lhs.as_array()[6]),
                    clamp(lhs.as_array()[7]),
                    clamp(rhs.as_array()[0]),
                    clamp(rhs.as_array()[1]),
                    clamp(rhs.as_array()[2]),
                    clamp(rhs.as_array()[3]),
                    clamp(rhs.as_array()[4]),
                    clamp(rhs.as_array()[5]),
                    clamp(rhs.as_array()[6]),
                    clamp(rhs.as_array()[7]),
                ])
            }
        }
    }

    /// Adds each pair of adjacent lanes, first those of `self`, then of `rhs`.
    #[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
    #[inline]
    pub(crate) fn pairwise_add(self, rhs: Self) -> Self {
        Self(vpaddq_u8(self.0, rhs.0))
    }
}
}

impl_unsigned_mul_even_odd!(
    u8x16,
    u16x8,
    cfg(all(target_feature = "sse2", not(target_feature = "avx2")))
);

impl_unsigned_mul_even_odd_high!(
    u8x16,
    u16x8,
    cfg(any(
        target_feature = "avx512bw",
        all(target_feature = "sse2", not(target_feature = "avx2")),
    ))
);

#[cfg(any(
    all(target_feature = "avx2", not(target_feature = "avx512bw")),
    target_feature = "simd128",
    all(target_feature = "neon", target_arch = "aarch64"),
))]
safe_target_feature! {
impl u8x16 {
    /// Splits 16-bit lanes into their low and high bytes.
    #[inline]
    pub(crate) fn split_low_high(lanes: u16x16) -> (Self, Self) {
        pick! {
          if #[cfg(target_feature="avx2")] {
            // Moves the low bytes of each 128-bit half in front of its high bytes
            const INDICES: u8x32 = u8x32::from_array([
              0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
              0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            ]);
            let [a, b]: [u64x2; 2] = cast(_mm256_shuffle_epi8(lanes.0, INDICES.0));

            (cast(a.interleave_low(b)), cast(a.interleave_high(b)))
          } else if #[cfg(target_feature="simd128")] {
            let [a, b]: [Self; 2] = cast(lanes);

            (
              Self(u8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a.0, b.0)),
              Self(u8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a.0, b.0)),
            )
          } else {
            let [a, b]: [Self; 2] = cast(lanes);

            (Self(vuzp1q_u8(a.0, b.0)), Self(vuzp2q_u8(a.0, b.0)))
          }
        }
    }
}
}

impl u8x16 {
    /// The bit of each lane within its byte of a bitmask.
    #[allow(dead_code)]
    pub(crate) const LANE_BITS: Self = Self::from_array([
        1 << 0,
        1 << 1,
        1 << 2,
        1 << 3,
        1 << 4,
        1 << 5,
        1 << 6,
        1 << 7,
        1 << 0,
        1 << 1,
        1 << 2,
        1 << 3,
        1 << 4,
        1 << 5,
        1 << 6,
        1 << 7,
    ]);
}

safe_target_feature! {
// Internal helpers and backend of inconsistent functions.
impl u8x16 {
    // Wrap indices modulo sixteen so shuffle_consts_2 can pass its concatenated
    // indices through unchanged on stable Rust.
    #[inline]
    pub(crate) fn shuffle_consts_backend<
        const I0: usize,
        const I1: usize,
        const I2: usize,
        const I3: usize,
        const I4: usize,
        const I5: usize,
        const I6: usize,
        const I7: usize,
        const I8: usize,
        const I9: usize,
        const I10: usize,
        const I11: usize,
        const I12: usize,
        const I13: usize,
        const I14: usize,
        const I15: usize,
    >(
        self,
    ) -> Self {
        if const {
            matches!(
                [
                    I0 % 16, I1 % 16, I2 % 16, I3 % 16, I4 % 16, I5 % 16, I6 % 16, I7 % 16,
                    I8 % 16, I9 % 16, I10 % 16, I11 % 16, I12 % 16, I13 % 16, I14 % 16, I15 % 16,
                ],
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            )
        } {
            return self;
        }

        #[cfg(not(target_feature = "simd128"))]
        let lanes = const {
            [
                (I0 % 16) as u8, (I1 % 16) as u8, (I2 % 16) as u8, (I3 % 16) as u8,
                (I4 % 16) as u8, (I5 % 16) as u8, (I6 % 16) as u8, (I7 % 16) as u8,
                (I8 % 16) as u8, (I9 % 16) as u8, (I10 % 16) as u8, (I11 % 16) as u8,
                (I12 % 16) as u8, (I13 % 16) as u8, (I14 % 16) as u8, (I15 % 16) as u8,
            ]
        };

        pick! {
          if #[cfg(all(
            target_feature = "neon",
            target_arch = "aarch64",
            target_endian = "little",
          ))] {
            // Older compilers need these cases to avoid table lookups.
            let value = self.0;
            Self(match lanes {
              // Broadcasts.
              [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] => vdupq_laneq_u8::<0>(value),
              [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] => vdupq_laneq_u8::<1>(value),
              [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2] => vdupq_laneq_u8::<2>(value),
              [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3] => vdupq_laneq_u8::<3>(value),
              [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4] => vdupq_laneq_u8::<4>(value),
              [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5] => vdupq_laneq_u8::<5>(value),
              [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6] => vdupq_laneq_u8::<6>(value),
              [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7] => vdupq_laneq_u8::<7>(value),
              [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8] => vdupq_laneq_u8::<8>(value),
              [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9] => vdupq_laneq_u8::<9>(value),
              [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10] => vdupq_laneq_u8::<10>(value),
              [11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11] => vdupq_laneq_u8::<11>(value),
              [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12] => vdupq_laneq_u8::<12>(value),
              [13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13] => vdupq_laneq_u8::<13>(value),
              [14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14] => vdupq_laneq_u8::<14>(value),
              [15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15] => vdupq_laneq_u8::<15>(value),
              // Rotations.
              [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0] => vextq_u8::<1>(value, value),
              [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1] => vextq_u8::<2>(value, value),
              [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2] => vextq_u8::<3>(value, value),
              [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3] => vextq_u8::<4>(value, value),
              [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4] => vextq_u8::<5>(value, value),
              [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5] => vextq_u8::<6>(value, value),
              [7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6] => vextq_u8::<7>(value, value),
              [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7] => vextq_u8::<8>(value, value),
              [9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8] => vextq_u8::<9>(value, value),
              [10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9] => vextq_u8::<10>(value, value),
              [11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] => vextq_u8::<11>(value, value),
              [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] => vextq_u8::<12>(value, value),
              [13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] => vextq_u8::<13>(value, value),
              [14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] => vextq_u8::<14>(value, value),
              [15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] => vextq_u8::<15>(value, value),
              // Zips, unzips, and transposes.
              [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7] => vzip1q_u8(value, value),
              [8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15] => vzip2q_u8(value, value),
              [0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14] => vuzp1q_u8(value, value),
              [1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15] => vuzp2q_u8(value, value),
              [0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14] => vtrn1q_u8(value, value),
              [1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15] => vtrn2q_u8(value, value),
              // Reverse within 64-bit, 32-bit, and 16-bit groups.
              [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8] => vrev64q_u8(value),
              [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12] => vrev32q_u8(value),
              [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14] => vrev16q_u8(value),
              _ => vqtbl1q_u8(value, Self::from_array(lanes).0),
            })
          } else if #[cfg(target_feature = "simd128")] {
            Self(u8x16_shuffle::<
                I0, I1, I2, I3, I4, I5, I6, I7,
                I8, I9, I10, I11, I12, I13, I14, I15,
            >(self.0, self.0))
          } else {
            self.shuffle(Self::from_array(lanes))
          }
        }
    }

    /// Selects sixteen lanes from the concatenation of `a` and `b`.
    #[cfg(any(test, not(target_feature = "avx2")))]
    #[inline]
    pub(crate) fn shuffle_consts_2<
        const I0: usize,
        const I1: usize,
        const I2: usize,
        const I3: usize,
        const I4: usize,
        const I5: usize,
        const I6: usize,
        const I7: usize,
        const I8: usize,
        const I9: usize,
        const I10: usize,
        const I11: usize,
        const I12: usize,
        const I13: usize,
        const I14: usize,
        const I15: usize,
    >(
        a: Self,
        b: Self,
    ) -> Self {
        const {
            assert!(I0 < 32);
            assert!(I1 < 32);
            assert!(I2 < 32);
            assert!(I3 < 32);
            assert!(I4 < 32);
            assert!(I5 < 32);
            assert!(I6 < 32);
            assert!(I7 < 32);
            assert!(I8 < 32);
            assert!(I9 < 32);
            assert!(I10 < 32);
            assert!(I11 < 32);
            assert!(I12 < 32);
            assert!(I13 < 32);
            assert!(I14 < 32);
            assert!(I15 < 32);
        }

        pick! {
          if #[cfg(target_feature = "simd128")] {
            Self(u8x16_shuffle::<
                I0, I1, I2, I3, I4, I5, I6, I7,
                I8, I9, I10, I11, I12, I13, I14, I15,
            >(a.0, b.0))
          } else {
            if const {
                I0 / 16 == I1 / 16 && I0 / 16 == I2 / 16 && I0 / 16 == I3 / 16 &&
                I0 / 16 == I4 / 16 && I0 / 16 == I5 / 16 && I0 / 16 == I6 / 16 && I0 / 16 == I7 / 16 &&
                I0 / 16 == I8 / 16 && I0 / 16 == I9 / 16 && I0 / 16 == I10 / 16 && I0 / 16 == I11 / 16 &&
                I0 / 16 == I12 / 16 && I0 / 16 == I13 / 16 && I0 / 16 == I14 / 16 && I0 / 16 == I15 / 16
            } {
                let input = if const { I0 < 16 } { a } else { b };
                return input.shuffle_consts_backend::<
                    I0, I1, I2, I3, I4, I5, I6, I7,
                    I8, I9, I10, I11, I12, I13, I14, I15,
                >();
            }

            pick! {
              if #[cfg(all(
                target_feature = "neon",
                target_arch = "aarch64",
                target_endian = "little",
              ))] {
                // Put the source of the first output lane first.
                let (a, b) = if const { I0 < 16 } { (a, b) } else { (b, a) };
                let lanes = const {
                  [
                    (I0 % 16) as u8, (I1 ^ (I0 & 16)) as u8,
                    (I2 ^ (I0 & 16)) as u8, (I3 ^ (I0 & 16)) as u8,
                    (I4 ^ (I0 & 16)) as u8, (I5 ^ (I0 & 16)) as u8,
                    (I6 ^ (I0 & 16)) as u8, (I7 ^ (I0 & 16)) as u8,
                    (I8 ^ (I0 & 16)) as u8, (I9 ^ (I0 & 16)) as u8,
                    (I10 ^ (I0 & 16)) as u8, (I11 ^ (I0 & 16)) as u8,
                    (I12 ^ (I0 & 16)) as u8, (I13 ^ (I0 & 16)) as u8,
                    (I14 ^ (I0 & 16)) as u8, (I15 ^ (I0 & 16)) as u8,
                  ]
                };
                // Older compilers need these cases to avoid table lookups.
                Self(match lanes {
                  // Rotations.
                  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] => vextq_u8::<1>(a.0, b.0),
                  [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => vextq_u8::<2>(a.0, b.0),
                  [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] => vextq_u8::<3>(a.0, b.0),
                  [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] => vextq_u8::<4>(a.0, b.0),
                  [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] => vextq_u8::<5>(a.0, b.0),
                  [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] => vextq_u8::<6>(a.0, b.0),
                  [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] => vextq_u8::<7>(a.0, b.0),
                  [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] => vextq_u8::<8>(a.0, b.0),
                  [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24] => vextq_u8::<9>(a.0, b.0),
                  [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => vextq_u8::<10>(a.0, b.0),
                  [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26] => vextq_u8::<11>(a.0, b.0),
                  [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27] => vextq_u8::<12>(a.0, b.0),
                  [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28] => vextq_u8::<13>(a.0, b.0),
                  [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29] => vextq_u8::<14>(a.0, b.0),
                  [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30] => vextq_u8::<15>(a.0, b.0),
                  // Zips, unzips, and transposes.
                  [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23] => vzip1q_u8(a.0, b.0),
                  [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31] => vzip2q_u8(a.0, b.0),
                  [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30] => vuzp1q_u8(a.0, b.0),
                  [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31] => vuzp2q_u8(a.0, b.0),
                  [0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30] => vtrn1q_u8(a.0, b.0),
                  [1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31] => vtrn2q_u8(a.0, b.0),
                  _ => [a, b].shuffle(Self::from_array(lanes)).0,
                })
              } else if #[cfg(any(
                target_feature = "ssse3",
                all(target_feature = "neon", target_arch = "aarch64"),
              ))] {
                [a, b].shuffle(const {
                  Self::from_array([
                    I0 as u8, I1 as u8, I2 as u8, I3 as u8,
                    I4 as u8, I5 as u8, I6 as u8, I7 as u8,
                    I8 as u8, I9 as u8, I10 as u8, I11 as u8,
                    I12 as u8, I13 as u8, I14 as u8, I15 as u8,
                  ])
                })
              } else {
                // Without a byte lookup instruction, `shuffle` can stay a function call.
                // LLVM turns constant lane indices into moves and unpacks.
                let lanes: [u8; 32] = cast([a, b]);
                Self::from_array([
                  lanes[I0], lanes[I1], lanes[I2], lanes[I3],
                  lanes[I4], lanes[I5], lanes[I6], lanes[I7],
                  lanes[I8], lanes[I9], lanes[I10], lanes[I11],
                  lanes[I12], lanes[I13], lanes[I14], lanes[I15],
                ])
              }
            }
          }
        }
    }
}
}

#[cfg(test)]
mod tests {
    use crate::u8x16;

    #[test]
    fn test_shuffle_consts_2() {
        let lanes = core::array::from_fn::<_, 32, _>(|i| (i as u8).wrapping_mul(0x13));
        let (chunks, _) = lanes.as_chunks::<16>();
        let a = u8x16::from_array(chunks[0]);
        let b = u8x16::from_array(chunks[1]);

        macro_rules! permutations {
            ($([$($index:literal),+]),+ $(,)?) => {$(
                assert_eq!(
                    u8x16::shuffle_consts_2::<$($index),+>(a, b).to_array(),
                    [$(lanes[$index]),+],
                    "indices {:?}", [$($index),+],
                );
            )+};
        }
        permutations!(
            // Single source a or b.
            [3, 1, 0, 2, 6, 4, 7, 5, 12, 9, 14, 11, 9, 15, 15, 8],
            [
                19, 17, 16, 18, 22, 20, 23, 21, 28, 25, 30, 27, 25, 31, 31, 24
            ],
            [
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
            ],
            // Both sources, without a special case.
            [2, 16, 31, 5, 5, 27, 0, 17, 21, 7, 6, 29, 4, 10, 1, 17],
            [18, 0, 15, 21, 21, 11, 16, 1, 5, 23, 22, 13, 20, 26, 17, 1],
            // Rotations, alternating which input comes first.
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1],
            [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
            [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3],
            [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5],
            [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            [24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7],
            [
                9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
            ],
            [26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [
                11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26
            ],
            [28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            [
                13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
            ],
            [30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            [
                15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
            ],
            // Zips, unzips, and transposes, in both input orders.
            [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23],
            [24, 8, 25, 9, 26, 10, 27, 11, 28, 12, 29, 13, 30, 14, 31, 15],
            [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30],
            [17, 19, 21, 23, 25, 27, 29, 31, 1, 3, 5, 7, 9, 11, 13, 15],
            [0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30],
            [17, 1, 19, 3, 21, 5, 23, 7, 25, 9, 27, 11, 29, 13, 31, 15],
        );
    }
}
