use crate::backend_imports::*;

pick! {
  if #[cfg(target_feature="sse2")] {
    pub(crate) type Inner = __m128i;
  } else if #[cfg(target_feature="simd128")] {
    pub(crate) type Inner = v128;
  } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
    pub(crate) type Inner = uint16x8_t;
  } else {
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub(crate) struct Inner {
      pub arr: [u16; 8],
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
impl u16x8 {
    #[inline]
    pub(crate) fn simd_eq_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_cmpeq_epi16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_eq(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vceqq_u16(self.0, rhs.0))
          } else {
            Self::from_array([
              if self.0.arr[0] == rhs.0.arr[0] { u16::MAX } else { 0 },
              if self.0.arr[1] == rhs.0.arr[1] { u16::MAX } else { 0 },
              if self.0.arr[2] == rhs.0.arr[2] { u16::MAX } else { 0 },
              if self.0.arr[3] == rhs.0.arr[3] { u16::MAX } else { 0 },
              if self.0.arr[4] == rhs.0.arr[4] { u16::MAX } else { 0 },
              if self.0.arr[5] == rhs.0.arr[5] { u16::MAX } else { 0 },
              if self.0.arr[6] == rhs.0.arr[6] { u16::MAX } else { 0 },
              if self.0.arr[7] == rhs.0.arr[7] { u16::MAX } else { 0 },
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
            Self(u16x8_ne(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            !self.simd_eq(rhs)
          } else {
            Self::from_array([
              if self.0.arr[0] != rhs.0.arr[0] { u16::MAX } else { 0 },
              if self.0.arr[1] != rhs.0.arr[1] { u16::MAX } else { 0 },
              if self.0.arr[2] != rhs.0.arr[2] { u16::MAX } else { 0 },
              if self.0.arr[3] != rhs.0.arr[3] { u16::MAX } else { 0 },
              if self.0.arr[4] != rhs.0.arr[4] { u16::MAX } else { 0 },
              if self.0.arr[5] != rhs.0.arr[5] { u16::MAX } else { 0 },
              if self.0.arr[6] != rhs.0.arr[6] { u16::MAX } else { 0 },
              if self.0.arr[7] != rhs.0.arr[7] { u16::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_lt_backend(self, rhs: Self) -> Self {
        // no lt, so reverse gt
        Self::simd_gt(rhs, self)
    }

    #[inline]
    pub(crate) fn simd_gt_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature = "sse2")] {
            let bias = Self::from_array([0x8000u16; 8]).0;

            let a_biased = _mm_sub_epi16(self.0, bias);
            let b_biased = _mm_sub_epi16(rhs.0, bias);
            let mask = _mm_cmpgt_epi16(a_biased, b_biased);

            Self(mask)
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_gt(self.0, rhs.0))
          } else if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
            Self(vcgtq_u16(self.0, rhs.0))
          } else {
            Self::from_array([
                if self.0.arr[0] > rhs.0.arr[0] { u16::MAX } else { 0 },
                if self.0.arr[1] > rhs.0.arr[1] { u16::MAX } else { 0 },
                if self.0.arr[2] > rhs.0.arr[2] { u16::MAX } else { 0 },
                if self.0.arr[3] > rhs.0.arr[3] { u16::MAX } else { 0 },
                if self.0.arr[4] > rhs.0.arr[4] { u16::MAX } else { 0 },
                if self.0.arr[5] > rhs.0.arr[5] { u16::MAX } else { 0 },
                if self.0.arr[6] > rhs.0.arr[6] { u16::MAX } else { 0 },
                if self.0.arr[7] > rhs.0.arr[7] { u16::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_le_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            !self.simd_gt(rhs)
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_le(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            !self.simd_gt(rhs)
          } else {
            Self::from_array([
              if self.0.arr[0] <= rhs.0.arr[0] { u16::MAX } else { 0 },
              if self.0.arr[1] <= rhs.0.arr[1] { u16::MAX } else { 0 },
              if self.0.arr[2] <= rhs.0.arr[2] { u16::MAX } else { 0 },
              if self.0.arr[3] <= rhs.0.arr[3] { u16::MAX } else { 0 },
              if self.0.arr[4] <= rhs.0.arr[4] { u16::MAX } else { 0 },
              if self.0.arr[5] <= rhs.0.arr[5] { u16::MAX } else { 0 },
              if self.0.arr[6] <= rhs.0.arr[6] { u16::MAX } else { 0 },
              if self.0.arr[7] <= rhs.0.arr[7] { u16::MAX } else { 0 },
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn simd_ge_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            !self.simd_lt(rhs)
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_ge(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            !self.simd_lt(rhs)
          } else {
            Self::from_array([
              if self.0.arr[0] >= rhs.0.arr[0] { u16::MAX } else { 0 },
              if self.0.arr[1] >= rhs.0.arr[1] { u16::MAX } else { 0 },
              if self.0.arr[2] >= rhs.0.arr[2] { u16::MAX } else { 0 },
              if self.0.arr[3] >= rhs.0.arr[3] { u16::MAX } else { 0 },
              if self.0.arr[4] >= rhs.0.arr[4] { u16::MAX } else { 0 },
              if self.0.arr[5] >= rhs.0.arr[5] { u16::MAX } else { 0 },
              if self.0.arr[6] >= rhs.0.arr[6] { u16::MAX } else { 0 },
              if self.0.arr[7] >= rhs.0.arr[7] { u16::MAX } else { 0 },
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
            Self(vbslq_u16(self.0, if_true.0, if_false.0))
          } else {
            generic_bit_blend(self, if_true, if_false)
          }
        }
    }

    #[inline]
    pub(crate) fn to_bitmask_backend(self) -> u32 {
        pick! {
          if #[cfg(target_feature="sse2")] {
            (_mm_movemask_epi8( _mm_packs_epi16(self.0,self.0)) as u32) & 0xff
          } else if #[cfg(target_feature="simd128")] {
            u16x8_bitmask(self.0) as u32
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // select the right bit out of each lane, then combine them
            (self & Self::LANE_BITS).reduce_add() as u32
           } else {
            ((self.0.arr[0].cast_signed() < 0) as u32) |
            ((self.0.arr[1].cast_signed() < 0) as u32) << 1 |
            ((self.0.arr[2].cast_signed() < 0) as u32) << 2 |
            ((self.0.arr[3].cast_signed() < 0) as u32) << 3 |
            ((self.0.arr[4].cast_signed() < 0) as u32) << 4 |
            ((self.0.arr[5].cast_signed() < 0) as u32) << 5 |
            ((self.0.arr[6].cast_signed() < 0) as u32) << 6 |
            ((self.0.arr[7].cast_signed() < 0) as u32) << 7
          }
        }
    }

    #[inline]
    pub(crate) fn from_bitmask_backend(bitmask: u32) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))] {
            Self(_mm_movm_epi16(bitmask as u8))
          } else if #[cfg(target_arch = "aarch64")] {
            Self(vtstq_u16(vdupq_n_u16(bitmask as u16), Self::LANE_BITS.0))
          } else {
            (Self::splat(bitmask as u16) & Self::LANE_BITS).simd_ne(Self::ZERO)
          }
        }
    }

    #[inline]
    pub(crate) fn any_backend(self) -> bool {
        pick! {
          if #[cfg(target_feature="sse2")] {
            (_mm_movemask_epi8(self.0) & 0b1010101010101010) != 0
          } else if #[cfg(target_feature="simd128")] {
            u16x8_bitmask(self.0) != 0
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            vminvq_s16(self.cast_signed().0) < 0
          } else {
            let v : [u64;2] = cast(self);
            ((v[0] | v[1]) & 0x8000800080008000) != 0
          }
        }
    }

    #[inline]
    pub(crate) fn all_backend(self) -> bool {
        pick! {
          if #[cfg(target_feature="sse2")] {
            (_mm_movemask_epi8(self.0) & 0b1010101010101010) == 0b1010101010101010
          } else if #[cfg(target_feature="simd128")] {
            u16x8_bitmask(self.0) == 0b11111111
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            vmaxvq_s16(self.cast_signed().0) < 0
          } else {
            let v : [u64;2] = cast(self);
            (v[0] & v[1] & 0x8000800080008000) == 0x8000800080008000
          }
        }
    }

    #[inline]
    pub(crate) fn interleave_low_backend(self, other: Self) -> Self {
        pick! {
          if #[cfg(target_feature = "sse2")] {
            Self(_mm_unpacklo_epi16(self.0, other.0))
          } else if #[cfg(target_feature = "simd128")] {
            Self(u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(self.0, other.0))
          } else if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
            Self(vzip1q_u16(self.0, other.0))
          } else {
            Self::from_array([
              self.as_array()[0],
              other.as_array()[0],
              self.as_array()[1],
              other.as_array()[1],
              self.as_array()[2],
              other.as_array()[2],
              self.as_array()[3],
              other.as_array()[3],
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn interleave_high_backend(self, other: Self) -> Self {
        pick! {
          if #[cfg(target_feature = "sse2")] {
            Self(_mm_unpackhi_epi16(self.0, other.0))
          } else if #[cfg(target_feature = "simd128")] {
            Self(u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(self.0, other.0))
          } else if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
            Self(vzip2q_u16(self.0, other.0))
          } else {
            Self::from_array([
              self.as_array()[4],
              other.as_array()[4],
              self.as_array()[5],
              other.as_array()[5],
              self.as_array()[6],
              other.as_array()[6],
              self.as_array()[7],
              other.as_array()[7],
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_backend(self, indices: u16x8) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))] {
            Self(_mm_permutexvar_epi16(indices.0, self.0))
          } else if #[cfg(any(
            target_feature = "ssse3",
            all(target_arch = "aarch64", target_feature = "neon"),
            target_feature = "simd128",
          ))] {
            let self_bytes = cast::<u16x8, u8x16>(self);
            let byte_indices = indices.to_byte_indices();

            cast::<u8x16, u16x8>(self_bytes.shuffle(byte_indices))
          } else {
            let self_array = self.to_array();
            let indices_array = indices.to_array();

            let mut result = [0; 8];
            for i in 0..8 {
              let index = indices_array[i] as usize;
              if index < 8 {
                result[i] = self_array[index];
              }
            }

            Self::from_array(result)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_backend(self, indices: u16x8) -> Self {
        pick! {
          if #[cfg(any(
            target_feature = "ssse3",
            all(target_arch = "aarch64", target_feature = "neon"),
            target_feature = "simd128",
          ))] {
            // Even if the `u8x16::shuffle` implementation is zeroing, our 16-bit to
            // 8-bit can trigger an overflow causing incorrect behavior
            self.shuffle(indices) & indices.simd_lt(8)
          } else {
            // The fallback branch of `shuffle` already has the behavior we want
            self.shuffle(indices)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_backend(self, indices: u16x8) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))] {
            // `avx512` shuffle intrinsics are wrapping
            self.shuffle(indices)
          } else {
            self.shuffle(indices & 7)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_2_backend(inputs: [Self; 2], indices: u16x8) -> u16x8 {
        pick! {
          if #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))] {
            u16x8(_mm_permutex2var_epi16(inputs[0].0, indices.0, inputs[1].0))
          } else {
            let self_bytes = cast::<[u16x8; 2], [u8x16; 2]>(inputs);
            let byte_indices = indices.to_byte_indices();

            cast::<u8x16, u16x8>(self_bytes.shuffle(byte_indices))
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_2_backend(inputs: [Self; 2], indices: u16x8) -> u16x8 {
        // Even if the `u8x16` shuffle is zeroing, our 16-bit to 8-bit index
        // conversion breaks for out of bounds indices.
        inputs.shuffle(indices) & indices.simd_lt(16)
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_2_backend(inputs: [Self; 2], indices: u16x8) -> u16x8 {
        pick! {
          if #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))] {
            // `avx512` shuffle intrinsics are wrapping
            inputs.shuffle(indices)
          } else {
            inputs.shuffle(indices & 15)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_3_backend(inputs: [Self; 3], indices: u16x8) -> u16x8 {
        let self_bytes = cast::<[u16x8; 3], [u8x16; 3]>(inputs);
        let byte_indices = indices.to_byte_indices();

        cast::<u8x16, u16x8>(self_bytes.shuffle(byte_indices))
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_3_backend(inputs: [Self; 3], indices: u16x8) -> u16x8 {
        // Even if the `u8x16` shuffle is zeroing, our 16-bit to 8-bit index
        // conversion breaks for out of bounds indices.
        inputs.shuffle(indices) & indices.simd_lt(24)
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_3_backend(inputs: [Self; 3], indices: u16x8) -> u16x8 {
        inputs.shuffle(indices % 24)
    }

    #[inline]
    pub(crate) fn shuffle_4_backend(inputs: [Self; 4], indices: u16x8) -> u16x8 {
        let self_bytes = cast::<[u16x8; 4], [u8x16; 4]>(inputs);
        let byte_indices = indices.to_byte_indices();

        cast::<u8x16, u16x8>(self_bytes.shuffle(byte_indices))
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_4_backend(inputs: [Self; 4], indices: u16x8) -> u16x8 {
        // Even if the `u8x16` shuffle is zeroing, our 16-bit to 8-bit index
        // conversion breaks for out of bounds indices.
        inputs.shuffle(indices) & indices.simd_lt(32)
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_4_backend(inputs: [Self; 4], indices: u16x8) -> u16x8 {
        inputs.shuffle(indices & 31)
    }

    #[inline]
    pub(crate) fn transpose_backend(data: [Self; 8]) -> [Self; 8] {
        pick! {
          if #[cfg(target_feature="simd128")] {
            // interleaving neighbours leaves two transposes of pairs of lanes,
            // whose wider shuffles are faster in V8
            let pairs: [[Self; 2]; 4] = cast(data);
            let low = pairs.map(|[a, b]| a.interleave_low(b));
            let high = pairs.map(|[a, b]| a.interleave_high(b));
            cast([u32x4::transpose(cast(low)), u32x4::transpose(cast(high))])
          } else {
            transpose_interleaved!(data, [a b c d], [e f g h])
          }
        }
    }

    #[inline]
    pub(crate) fn replace_const_backend<const INDEX: usize>(self, value: u16) -> Self {
        /// Because of limitations in const generics, this must have separate
        /// branches per index. This macro is used to avoid duplication.
        macro_rules! use_indices {
      (0..8 = [$($INDEX:literal),*]) => {
        pick! {
          if #[cfg(target_feature = "sse2")] {
            match INDEX {
              $($INDEX => Self(_mm_insert_epi16::<$INDEX>(self.0, value as i32)),)*
              8.. => unreachable!(),
            }
          } else if #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
          ))] {
            match INDEX {
              $($INDEX => Self(vsetq_lane_u16::<$INDEX>(value, self.0)),)*
              8.. => unreachable!(),
            }
          } else if #[cfg(target_feature = "simd128")] {
            Self(u16x8_replace_lane::<INDEX>(self.0, value))
          } else {
            let mut result = self;
            result.as_mut_array()[INDEX] = value;
            result
          }
        }
      };
    }
        use_indices! { 0..8 = [0, 1, 2, 3, 4, 5, 6, 7] }
    }

    #[inline]
    pub(crate) fn extract_const_backend<const INDEX: usize>(self) -> u16 {
        /// Because of limitations in const generics, this must have separate
        /// branches per index. This macro is used to avoid duplication.
        macro_rules! use_indices {
      (0..8 = [$($INDEX:literal),*]) => {
        pick! {
          if #[cfg(target_feature = "sse2")] {
            match INDEX {
              $($INDEX => _mm_extract_epi16::<$INDEX>(self.0).cast_unsigned() as u16,)*
              8.. => unreachable!(),
            }
          } else if #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
          ))] {
            match INDEX {
              $($INDEX => vgetq_lane_u16::<$INDEX>(self.0),)*
              8.. => unreachable!(),
            }
          } else if #[cfg(target_feature = "simd128")] {
            u16x8_extract_lane::<INDEX>(self.0)
          } else {
            self.to_array()[INDEX]
          }
        }
      };
    }
        use_indices! { 0..8 = [0, 1, 2, 3, 4, 5, 6, 7] }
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
impl u16x8 {
    #[inline]
    pub(crate) fn neg_backend(self) -> Self {
        pick! {
            if #[cfg(all(target_arch = "aarch64", target_feature = "neon"))] {
                Self(vreinterpretq_u16_s16(vnegq_s16(vreinterpretq_s16_u16(self.0))))
            } else {
                Self::default() - self
            }
        }
    }

    #[inline]
    pub(crate) fn not_backend(self) -> Self {
        self ^ cast::<u128, u16x8>(u128::MAX)
    }

    #[inline]
    pub(crate) fn add_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_add_epi16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_add(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vaddq_u16(self.0, rhs.0))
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
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn sub_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_sub_epi16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_sub(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vsubq_u16(self.0, rhs.0))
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
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn mul_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_mullo_epi16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_mul(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vmulq_u16(self.0, rhs.0))
          } else {
            Self::from_array([
              self.0.arr[0].wrapping_mul(rhs.0.arr[0]),
              self.0.arr[1].wrapping_mul(rhs.0.arr[1]),
              self.0.arr[2].wrapping_mul(rhs.0.arr[2]),
              self.0.arr[3].wrapping_mul(rhs.0.arr[3]),
              self.0.arr[4].wrapping_mul(rhs.0.arr[4]),
              self.0.arr[5].wrapping_mul(rhs.0.arr[5]),
              self.0.arr[6].wrapping_mul(rhs.0.arr[6]),
              self.0.arr[7].wrapping_mul(rhs.0.arr[7]),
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
            Self(vandq_u16(self.0, rhs.0))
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
            Self(vorrq_u16(self.0, rhs.0))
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
            Self(veorq_u16(self.0, rhs.0))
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
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_add_backend(self) -> u16 {
        pick! {
          if #[cfg(target_feature="sse2")] {
            // there is a horizontal add instruction on ssse3, but apparently it is very slow on some AMD CPUs
            let hi64 = _mm_shuffle_epi32::<0b01_00_11_10>(self.0);
            let sum64 = _mm_add_epi16(self.0, hi64);
            let hi32 = _mm_shuffle_epi32::<0b11_10_00_01>(sum64);
            let sum32 = _mm_add_epi16(sum64, hi32);
            let lo16 = _mm_srli_epi32::<16>(sum32);
            let sum16 = _mm_add_epi16(sum32, lo16);
            _mm_extract_epi16::<0>(sum16) as u16
          } else if #[cfg(target_feature="simd128")] {
            // the low 16 bits of the sum of the pairs are the wrapping sum
            u32x4(u32x4_extadd_pairwise_u16x8(self.0)).reduce_add() as u16
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            vaddvq_u16(self.0)
          } else {
            let arr: [u16; 8] = cast(self);

            // most boring implementation possible so optimizer doesn't overthink this
            let mut r = arr[0];
            r = r.wrapping_add(arr[1]);
            r = r.wrapping_add(arr[2]);
            r = r.wrapping_add(arr[3]);
            r = r.wrapping_add(arr[4]);
            r = r.wrapping_add(arr[5]);
            r = r.wrapping_add(arr[6]);
            r.wrapping_add(arr[7])
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_mul_backend(self) -> u16 {
        pick! {
          if #[cfg(target_feature="sse2")] {
            let high_64 = _mm_shuffle_epi32::<0b01_00_11_10>(self.0);
            let reduce_64 = _mm_mullo_epi16(self.0, high_64);
            let high_32 = _mm_shuffle_epi32::<0b11_10_00_01>(reduce_64);
            let reduce_32 = _mm_mullo_epi16(reduce_64, high_32);
            let high_16 = _mm_srli_epi32::<16>(reduce_32);
            let reduce_16 = _mm_mullo_epi16(reduce_32, high_16);
            _mm_extract_epi16::<0>(reduce_16) as u16
          } else if #[cfg(target_feature="simd128")] {
            let high_64 = u64x2_shuffle::<1, 0>(self.0, self.0);
            let reduce_64 = u16x8_mul(self.0, high_64);
            let high_32 = u32x4_shuffle::<1, 0, 0, 0>(reduce_64, reduce_64);
            let reduce_32 = u16x8_mul(reduce_64, high_32);
            let high_16 = u16x8_shuffle::<1, 0, 0, 0, 0, 0, 0, 0>(reduce_32, reduce_32);
            let reduce_16 = u16x8_mul(reduce_32, high_16);
            u16x8_extract_lane::<0>(reduce_16)
          } else if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            let high_64 = vextq_u16::<4>(self.0, self.0);
            let reduce_64 = vmulq_u16(self.0, high_64);
            let high_32 = vrev64q_u16(reduce_64);
            let reduce_32 = vmulq_u16(reduce_64, high_32);
            let high_16 = vrev32q_u16(reduce_32);
            let reduce_16 = vmulq_u16(reduce_32, high_16);
            vgetq_lane_u16::<0>(reduce_16)
          } else {
            let array = self.to_array();

            // most boring implementation possible so optimizer doesn't overthink this
            let mut result = array[0];
            result = result.wrapping_mul(array[1]);
            result = result.wrapping_mul(array[2]);
            result = result.wrapping_mul(array[3]);
            result = result.wrapping_mul(array[4]);
            result = result.wrapping_mul(array[5]);
            result = result.wrapping_mul(array[6]);
            result.wrapping_mul(array[7])
          }
        }
    }

    #[inline]
    pub(crate) fn count_ones_backend(self) -> Self {
        // Without an instruction for this, add the counts of both bytes of each
        // element
        pick! {
          if #[cfg(all(target_feature="avx512bitalg", target_feature="avx512vl"))] {
            Self(_mm_popcnt_epi16(self.0))
          } else if #[cfg(target_feature="ssse3")] {
            let bytes = cast::<u16x8, u8x16>(self).count_ones();
            Self(_mm_maddubs_epi16(bytes.0, _mm_set1_epi8(1)))
          } else if #[cfg(target_feature="sse2")] {
            let bytes: Self = cast(cast::<u16x8, u8x16>(self).count_ones());
            (bytes + (bytes << 8)) >> 8
          } else if #[cfg(target_feature="simd128")] {
            let bytes = cast::<u16x8, u8x16>(self).count_ones();
            Self(u16x8_extadd_pairwise_u8x16(bytes.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            let bytes = cast::<u16x8, u8x16>(self).count_ones();
            Self(vpaddlq_u8(bytes.0))
          } else {
            Self::from_array(self.to_array().map(|x| x.count_ones() as u16))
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
            Self(vbslq_u16(self.0, if_one.0, if_zero.0))
          } else {
            generic_bit_blend(self, if_one, if_zero)
          }
        }
    }

    #[inline]
    pub(crate) fn shl_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bw", target_feature="avx512vl"))] {
            // Mask `rhs` to 15 to match `wrapping_shl`.
            let rhs = _mm_and_si128(rhs.0, _mm_set1_epi16(15));
            cast(_mm_sllv_epi16(self.0, rhs))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            // Mask `rhs` to 15 to match `wrapping_shl`.
            let rhs = vreinterpretq_s16_u16(vandq_u16(rhs.0, vmovq_n_u16(15)));
            Self(vshlq_u16(self.0, rhs))
          } else {
            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            Self::from_array([
              self_array[0].wrapping_shl(rhs_array[0] as u32),
              self_array[1].wrapping_shl(rhs_array[1] as u32),
              self_array[2].wrapping_shl(rhs_array[2] as u32),
              self_array[3].wrapping_shl(rhs_array[3] as u32),
              self_array[4].wrapping_shl(rhs_array[4] as u32),
              self_array[5].wrapping_shl(rhs_array[5] as u32),
              self_array[6].wrapping_shl(rhs_array[6] as u32),
              self_array[7].wrapping_shl(rhs_array[7] as u32),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn shl_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            // Use `rhs % 16` to perform wrapping shift and not unbounded shift.
            let shift = cast([rhs as u64 & 15, 0]);
            Self(_mm_sll_epi16(self.0, shift))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_shl(self.0, rhs))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // Use `rhs % 16` to perform wrapping shift and not unbounded shift.
            Self(vshlq_u16(self.0, vmovq_n_s16(rhs as i16 & 15)))
          } else {
            Self::from_array([
              self.0.arr[0].wrapping_shl(rhs),
              self.0.arr[1].wrapping_shl(rhs),
              self.0.arr[2].wrapping_shl(rhs),
              self.0.arr[3].wrapping_shl(rhs),
              self.0.arr[4].wrapping_shl(rhs),
              self.0.arr[5].wrapping_shl(rhs),
              self.0.arr[6].wrapping_shl(rhs),
              self.0.arr[7].wrapping_shl(rhs),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn shr_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bw", target_feature="avx512vl"))] {
            // Mask `rhs` to 15 to match `wrapping_shr`.
            let rhs = _mm_and_si128(rhs.0, _mm_set1_epi16(15));
            cast(_mm_srlv_epi16(self.0, rhs))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            // Mask `rhs` to 15 to match `wrapping_shr`, and negate it because
            // there is no shift-right intrinsic.
            let neg_rhs = vnegq_s16(vreinterpretq_s16_u16(vandq_u16(rhs.0, vmovq_n_u16(15))));
            Self(vshlq_u16(self.0, neg_rhs))
          } else {
            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            Self::from_array([
              self_array[0].wrapping_shr(rhs_array[0] as u32),
              self_array[1].wrapping_shr(rhs_array[1] as u32),
              self_array[2].wrapping_shr(rhs_array[2] as u32),
              self_array[3].wrapping_shr(rhs_array[3] as u32),
              self_array[4].wrapping_shr(rhs_array[4] as u32),
              self_array[5].wrapping_shr(rhs_array[5] as u32),
              self_array[6].wrapping_shr(rhs_array[6] as u32),
              self_array[7].wrapping_shr(rhs_array[7] as u32),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn shr_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            // Use `rhs % 16` to perform wrapping shift and not unbounded shift.
            let shift = cast([rhs as u64 & 15, 0]);
            Self(_mm_srl_epi16(self.0, shift))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_shr(self.0, rhs))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // Use `rhs % 16` to perform wrapping shift and not unbounded shift.
            Self(vshlq_u16(self.0, vmovq_n_s16( -(rhs as i16 & 15))))
          } else {
            Self::from_array([
              self.0.arr[0].wrapping_shr(rhs),
              self.0.arr[1].wrapping_shr(rhs),
              self.0.arr[2].wrapping_shr(rhs),
              self.0.arr[3].wrapping_shr(rhs),
              self.0.arr[4].wrapping_shr(rhs),
              self.0.arr[5].wrapping_shr(rhs),
              self.0.arr[6].wrapping_shr(rhs),
              self.0.arr[7].wrapping_shr(rhs),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn max_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse4.1")] {
            Self(_mm_max_epu16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_max(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vmaxq_u16(self.0, rhs.0))
          } else {
            let arr: [u16; 8] = cast(self);
            let rhs: [u16; 8] = cast(rhs);
            cast([
              arr[0].max(rhs[0]),
              arr[1].max(rhs[1]),
              arr[2].max(rhs[2]),
              arr[3].max(rhs[3]),
              arr[4].max(rhs[4]),
              arr[5].max(rhs[5]),
              arr[6].max(rhs[6]),
              arr[7].max(rhs[7]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn min_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse4.1")] {
            Self(_mm_min_epu16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_min(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vminq_u16(self.0, rhs.0))
          } else {
            let arr: [u16; 8] = cast(self);
            let rhs: [u16; 8] = cast(rhs);
            cast([
              arr[0].min(rhs[0]),
              arr[1].min(rhs[1]),
              arr[2].min(rhs[2]),
              arr[3].min(rhs[3]),
              arr[4].min(rhs[4]),
              arr[5].min(rhs[5]),
              arr[6].min(rhs[6]),
              arr[7].min(rhs[7]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_max_backend(self) -> u16 {
        pick! {
          if #[cfg(all(target_feature="ssse3", target_feature="sse4.1"))] {
            let hi64 = _mm_shuffle_epi32::<0b01_00_11_10>(self.0);
            let sum64 = _mm_max_epu16(self.0, hi64);
            let hi32 = _mm_shuffle_epi32::<0b11_10_00_01>(sum64);
            let sum32 = _mm_max_epu16(sum64, hi32);
            let lo16 = _mm_srli_epi32::<16>(sum32);
            let sum16 = _mm_max_epu16(sum32, lo16);
            _mm_extract_epi16::<0>(sum16) as u16
          } else if #[cfg(target_feature="simd128")] {
            let reduce_4 = self.max(cast(cast::<_, u64x2>(self).shuffle_consts::<1, 0>()));
            let reduce_2 = reduce_4.max(cast(cast::<_, u64x2>(reduce_4) >> 32));
            let reduce_1 = reduce_2.max(cast(cast::<_, u32x4>(reduce_2) >> 16));
            reduce_1.extract_const::<0>()
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            vmaxvq_u16(self.0)
          } else {
            let arr: [u16; 8] = cast(self);

            // most boring implementation possible so optimizer doesn't overthink this
            let mut r = arr[0];
            r = r.max(arr[1]);
            r = r.max(arr[2]);
            r = r.max(arr[3]);
            r = r.max(arr[4]);
            r = r.max(arr[5]);
            r = r.max(arr[6]);
            r.max(arr[7])
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_min_backend(self) -> u16 {
        pick! {
          if #[cfg(all(target_feature="ssse3", target_feature="sse4.1"))] {
            let hi64 = _mm_shuffle_epi32::<0b01_00_11_10>(self.0);
            let sum64 = _mm_min_epu16(self.0, hi64);
            let hi32 = _mm_shuffle_epi32::<0b11_10_00_01>(sum64);
            let sum32 = _mm_min_epu16(sum64, hi32);
            let lo16 = _mm_srli_epi32::<16>(sum32);
            let sum16 = _mm_min_epu16(sum32, lo16);
            _mm_extract_epi16::<0>(sum16) as u16
          } else if #[cfg(target_feature="simd128")] {
            let reduce_4 = self.min(cast(cast::<_, u64x2>(self).shuffle_consts::<1, 0>()));
            let reduce_2 = reduce_4.min(cast(cast::<_, u64x2>(reduce_4) >> 32));
            let reduce_1 = reduce_2.min(cast(cast::<_, u32x4>(reduce_2) >> 16));
            reduce_1.extract_const::<0>()
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            vminvq_u16(self.0)
          } else {
            let arr: [u16; 8] = cast(self);

            // most boring implementation possible so optimizer doesn't overthink this
            let mut r = arr[0];
            r = r.min(arr[1]);
            r = r.min(arr[2]);
            r = r.min(arr[3]);
            r = r.min(arr[4]);
            r = r.min(arr[5]);
            r = r.min(arr[6]);
            r.min(arr[7])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shl_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bw", target_feature="avx512vl"))] {
            cast(_mm_sllv_epi16(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            // The intrinsic has different semantics so we need to mask ourselves.
            Self(vshlq_u16(self.0, vreinterpretq_s16_u16(rhs.0))) & rhs.simd_lt(16)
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
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shl_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_sll_epi16(self.0, cast([rhs as u64, 0])))
          } else if #[cfg(target_feature="simd128")] {
            // The intrinsic performs wrapping shift so we need to mask the result.
            if rhs >= 16 { Self::ZERO } else { Self(u16x8_shl(self.0, rhs)) }
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // The intrinsic has different semantics so we need to saturate `rhs`.
            Self(vshlq_u16(self.0, vmovq_n_s16(rhs.min(16) as i16)))
          } else {
            Self::from_array([
              self.0.arr[0].unbounded_shl(rhs),
              self.0.arr[1].unbounded_shl(rhs),
              self.0.arr[2].unbounded_shl(rhs),
              self.0.arr[3].unbounded_shl(rhs),
              self.0.arr[4].unbounded_shl(rhs),
              self.0.arr[5].unbounded_shl(rhs),
              self.0.arr[6].unbounded_shl(rhs),
              self.0.arr[7].unbounded_shl(rhs),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shr_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bw", target_feature="avx512vl"))] {
            cast(_mm_srlv_epi16(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            // Negate `rhs` because there is no direct shift-right intrinsic, and
            // mask to hide `rhs` overflow.
            Self(vshlq_u16(self.0, vnegq_s16(vreinterpretq_s16_u16(rhs.0)))) & rhs.simd_lt(16)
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
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shr_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_srl_epi16(self.0, cast([rhs as u64, 0])))
          } else if #[cfg(target_feature="simd128")] {
            if rhs < 16 { Self(u16x8_shr(self.0, rhs)) } else { Self::ZERO }
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            // Negate `rhs` because there is no direct shift-right intrinsic, and
            // restrict it to prevent overflow.
            Self(vshlq_u16(self.0, vmovq_n_s16(-rhs.min(16).cast_signed() as i16)))
          } else {
            Self::from_array([
                self.0.arr[0].unbounded_shr(rhs),
                self.0.arr[1].unbounded_shr(rhs),
                self.0.arr[2].unbounded_shr(rhs),
                self.0.arr[3].unbounded_shr(rhs),
                self.0.arr[4].unbounded_shr(rhs),
                self.0.arr[5].unbounded_shr(rhs),
                self.0.arr[6].unbounded_shr(rhs),
                self.0.arr[7].unbounded_shr(rhs),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_add_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_adds_epu16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_add_sat(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vqaddq_u16(self.0, rhs.0))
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
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_sub_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_subs_epu16(self.0, rhs.0))
          } else if #[cfg(target_feature="simd128")] {
            Self(u16x8_sub_sat(self.0, rhs.0))
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            Self(vqsubq_u16(self.0, rhs.0))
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
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_mul_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            let [low, high] = cast::<u32x8, [u32x4; 2]>(self.widening_mul(rhs));

            Self(vqmovn_high_u32(vqmovn_u32(low.0), high.0))
          } else if #[cfg(target_feature="simd128")] {
            // Narrowing saturates, but reads products from 2^31 up as negative.
            // `abs` makes them positive and leaves them above 65535. It can't do
            // that for 2^31 itself, but no two lanes have that product, because a
            // lane is divisible by 2^15 at most.
            let products = cast::<u32x8, i32x8>(self.widening_mul(rhs)).abs();
            let [low, high] = cast::<i32x8, [i32x4; 2]>(products);

            Self(u16x8_narrow_i32x4(low.0, high.0))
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
    pub(crate) fn widening_mul_backend(self, rhs: Self) -> u32x8 {
        pick! {
          if #[cfg(target_feature="avx2")] {
            let a = _mm256_cvtepu16_epi32(self.0);
            let b = _mm256_cvtepu16_epi32(rhs.0);
            u32x8(_mm256_mullo_epi32(a,b))
          } else if #[cfg(target_feature="sse2")] {
            let low = _mm_mullo_epi16(self.0, rhs.0);
            let high = _mm_mulhi_epu16(self.0, rhs.0);
            u32x8(crate::u32x8_backend::Inner {
              lo: u32x4(_mm_unpacklo_epi16(low, high)),
              hi: u32x4(_mm_unpackhi_epi16(low, high))
            })
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))] {
            let lhs_low = vget_low_u16(self.0);
            let rhs_low = vget_low_u16(rhs.0);

            let lhs_high = vget_high_u16(self.0);
            let rhs_high = vget_high_u16(rhs.0);

            let low = vmull_u16(lhs_low, rhs_low);
            let high = vmull_u16(lhs_high, rhs_high);

            u32x8(crate::u32x8_backend::Inner { lo: u32x4(low), hi: u32x4(high) })
          } else if #[cfg(target_feature="simd128")] {
            cast([
              u32x4(u32x4_extmul_low_u16x8(self.0, rhs.0)),
              u32x4(u32x4_extmul_high_u16x8(self.0, rhs.0)),
            ])
          } else {
            let a = self.as_array();
            let b = rhs.as_array();
            u32x8::from_array([
              u32::from(a[0]) * u32::from(b[0]),
              u32::from(a[1]) * u32::from(b[1]),
              u32::from(a[2]) * u32::from(b[2]),
              u32::from(a[3]) * u32::from(b[3]),
              u32::from(a[4]) * u32::from(b[4]),
              u32::from(a[5]) * u32::from(b[5]),
              u32::from(a[6]) * u32::from(b[6]),
              u32::from(a[7]) * u32::from(b[7]),
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn mul_keep_low_high_backend(self, rhs: Self) -> (Self, Self) {
        pick! {
          if #[cfg(target_feature="sse2")] {
            (self * rhs, self.mul_keep_high(rhs))
          } else if #[cfg(any(target_feature="simd128", all(target_feature="neon", target_arch="aarch64")))] {
            Self::split_low_high(self.widening_mul(rhs))
          } else {
            // TODO(perf): This implementation looks quite bad. Is there a better
            // one?

            let self_array = self.to_array();
            let rhs_array = rhs.to_array();

            let widening_mul = [
              (self_array[0] as u32).wrapping_mul(rhs_array[0] as u32),
              (self_array[1] as u32).wrapping_mul(rhs_array[1] as u32),
              (self_array[2] as u32).wrapping_mul(rhs_array[2] as u32),
              (self_array[3] as u32).wrapping_mul(rhs_array[3] as u32),
              (self_array[4] as u32).wrapping_mul(rhs_array[4] as u32),
              (self_array[5] as u32).wrapping_mul(rhs_array[5] as u32),
              (self_array[6] as u32).wrapping_mul(rhs_array[6] as u32),
              (self_array[7] as u32).wrapping_mul(rhs_array[7] as u32),
            ];

            (
              Self::from_array([
                widening_mul[0] as u16,
                widening_mul[1] as u16,
                widening_mul[2] as u16,
                widening_mul[3] as u16,
                widening_mul[4] as u16,
                widening_mul[5] as u16,
                widening_mul[6] as u16,
                widening_mul[7] as u16,
              ]),
              Self::from_array([
                (widening_mul[0] >> 16) as u16,
                (widening_mul[1] >> 16) as u16,
                (widening_mul[2] >> 16) as u16,
                (widening_mul[3] >> 16) as u16,
                (widening_mul[4] >> 16) as u16,
                (widening_mul[5] >> 16) as u16,
                (widening_mul[6] >> 16) as u16,
                (widening_mul[7] >> 16) as u16,
              ]),
            )
          }
        }
    }

    #[inline]
    pub(crate) fn mul_keep_high_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            Self(_mm_mulhi_epu16(self.0, rhs.0))
          } else if #[cfg(any(target_feature="simd128", all(target_feature="neon", target_arch="aarch64")))] {
            self.mul_keep_low_high(rhs).1
          } else {
            u16x8::from_array([
              ((u32::from(rhs.as_array()[0]) * u32::from(self.as_array()[0])) >> 16) as u16,
              ((u32::from(rhs.as_array()[1]) * u32::from(self.as_array()[1])) >> 16) as u16,
              ((u32::from(rhs.as_array()[2]) * u32::from(self.as_array()[2])) >> 16) as u16,
              ((u32::from(rhs.as_array()[3]) * u32::from(self.as_array()[3])) >> 16) as u16,
              ((u32::from(rhs.as_array()[4]) * u32::from(self.as_array()[4])) >> 16) as u16,
              ((u32::from(rhs.as_array()[5]) * u32::from(self.as_array()[5])) >> 16) as u16,
              ((u32::from(rhs.as_array()[6]) * u32::from(self.as_array()[6])) >> 16) as u16,
              ((u32::from(rhs.as_array()[7]) * u32::from(self.as_array()[7])) >> 16) as u16,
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
impl u16x8 {
    #[inline]
    pub(crate) fn saturating_add_signed_backend(self, rhs: i16x8) -> Self {
        pick! {
            if #[cfg(all(target_feature = "neon", target_arch = "aarch64"))] {
                Self(vsqaddq_u16(self.0, rhs.0))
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
impl u16x8 {
    // Wrap indices modulo eight so shuffle_consts_2 can pass its concatenated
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
    >(
        self,
    ) -> Self {
        if const {
            matches!(
                [I0 % 8, I1 % 8, I2 % 8, I3 % 8, I4 % 8, I5 % 8, I6 % 8, I7 % 8],
                [0, 1, 2, 3, 4, 5, 6, 7]
            )
        } {
            return self;
        }

        #[cfg(not(target_feature = "simd128"))]
        let lanes = const {
            [
                (I0 % 8) as u16, (I1 % 8) as u16, (I2 % 8) as u16, (I3 % 8) as u16,
                (I4 % 8) as u16, (I5 % 8) as u16, (I6 % 8) as u16, (I7 % 8) as u16,
            ]
        };

        #[cfg(all(
            target_feature = "neon",
            target_arch = "aarch64",
            target_endian = "little",
        ))]
        let byte_indices = const {
            let lanes = [I0, I1, I2, I3, I4, I5, I6, I7];
            let mut bytes = [0; 16];
            let mut lane = 0;
            while lane < 8 {
                bytes[2 * lane] = (2 * (lanes[lane] % 8)) as u8;
                bytes[2 * lane + 1] = bytes[2 * lane] + 1;
                lane += 1;
            }
            u8x16::from_array(bytes)
        };

        pick! {
          if #[cfg(all(
            target_feature = "neon",
            target_arch = "aarch64",
            target_endian = "little",
          ))] {
            // Older compilers need these cases to avoid table lookups.
            let value = self.0;
            let pairs = vreinterpretq_u32_u16(value);
            Self(match lanes {
              // Broadcasts.
              [0, 0, 0, 0, 0, 0, 0, 0] => vdupq_laneq_u16::<0>(value),
              [1, 1, 1, 1, 1, 1, 1, 1] => vdupq_laneq_u16::<1>(value),
              [2, 2, 2, 2, 2, 2, 2, 2] => vdupq_laneq_u16::<2>(value),
              [3, 3, 3, 3, 3, 3, 3, 3] => vdupq_laneq_u16::<3>(value),
              [4, 4, 4, 4, 4, 4, 4, 4] => vdupq_laneq_u16::<4>(value),
              [5, 5, 5, 5, 5, 5, 5, 5] => vdupq_laneq_u16::<5>(value),
              [6, 6, 6, 6, 6, 6, 6, 6] => vdupq_laneq_u16::<6>(value),
              [7, 7, 7, 7, 7, 7, 7, 7] => vdupq_laneq_u16::<7>(value),
              // Rotations.
              [1, 2, 3, 4, 5, 6, 7, 0] => vextq_u16::<1>(value, value),
              [2, 3, 4, 5, 6, 7, 0, 1] => vextq_u16::<2>(value, value),
              [3, 4, 5, 6, 7, 0, 1, 2] => vextq_u16::<3>(value, value),
              [4, 5, 6, 7, 0, 1, 2, 3] => vextq_u16::<4>(value, value),
              [5, 6, 7, 0, 1, 2, 3, 4] => vextq_u16::<5>(value, value),
              [6, 7, 0, 1, 2, 3, 4, 5] => vextq_u16::<6>(value, value),
              [7, 0, 1, 2, 3, 4, 5, 6] => vextq_u16::<7>(value, value),
              // Zips, unzips, transposes, and reverses.
              [0, 0, 1, 1, 2, 2, 3, 3] => vzip1q_u16(value, value),
              [4, 4, 5, 5, 6, 6, 7, 7] => vzip2q_u16(value, value),
              [0, 2, 4, 6, 0, 2, 4, 6] => vuzp1q_u16(value, value),
              [1, 3, 5, 7, 1, 3, 5, 7] => vuzp2q_u16(value, value),
              [0, 0, 2, 2, 4, 4, 6, 6] => vtrn1q_u16(value, value),
              [1, 1, 3, 3, 5, 5, 7, 7] => vtrn2q_u16(value, value),
              [3, 2, 1, 0, 7, 6, 5, 4] => vrev64q_u16(value),
              [1, 0, 3, 2, 5, 4, 7, 6] => vrev32q_u16(value),
              // Broadcast, reverse, zip, unzip, or transpose whole 32-bit pairs.
              [2, 3, 2, 3, 2, 3, 2, 3] => vreinterpretq_u16_u32(vdupq_laneq_u32::<1>(pairs)),
              [4, 5, 4, 5, 4, 5, 4, 5] => vreinterpretq_u16_u32(vdupq_laneq_u32::<2>(pairs)),
              [6, 7, 6, 7, 6, 7, 6, 7] => vreinterpretq_u16_u32(vdupq_laneq_u32::<3>(pairs)),
              [0, 1, 0, 1, 0, 1, 0, 1] => vreinterpretq_u16_u32(vdupq_laneq_u32::<0>(pairs)),
              [2, 3, 0, 1, 6, 7, 4, 5] => vreinterpretq_u16_u32(vrev64q_u32(pairs)),
              [0, 1, 0, 1, 2, 3, 2, 3] => vreinterpretq_u16_u32(vzip1q_u32(pairs, pairs)),
              [4, 5, 4, 5, 6, 7, 6, 7] => vreinterpretq_u16_u32(vzip2q_u32(pairs, pairs)),
              [0, 1, 4, 5, 0, 1, 4, 5] => vreinterpretq_u16_u32(vuzp1q_u32(pairs, pairs)),
              [2, 3, 6, 7, 2, 3, 6, 7] => vreinterpretq_u16_u32(vuzp2q_u32(pairs, pairs)),
              [0, 1, 0, 1, 4, 5, 4, 5] => vreinterpretq_u16_u32(vtrn1q_u32(pairs, pairs)),
              [2, 3, 2, 3, 6, 7, 6, 7] => vreinterpretq_u16_u32(vtrn2q_u32(pairs, pairs)),
              _ => vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(value), byte_indices.0)),
            })
          } else if #[cfg(target_feature = "simd128")] {
            Self(u16x8_shuffle::<I0, I1, I2, I3, I4, I5, I6, I7>(self.0, self.0))
          } else {
            self.shuffle(Self::from_array(lanes))
          }
        }
    }

    /// Selects eight lanes from the concatenation of `a` and `b`.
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
    >(
        a: Self,
        b: Self,
    ) -> Self {
        const {
            assert!(I0 < 16);
            assert!(I1 < 16);
            assert!(I2 < 16);
            assert!(I3 < 16);
            assert!(I4 < 16);
            assert!(I5 < 16);
            assert!(I6 < 16);
            assert!(I7 < 16);
        }

        pick! {
          if #[cfg(target_feature = "simd128")] {
            Self(u16x8_shuffle::<I0, I1, I2, I3, I4, I5, I6, I7>(a.0, b.0))
          } else {
            if const {
                I0 / 8 == I1 / 8 && I0 / 8 == I2 / 8 && I0 / 8 == I3 / 8 &&
                I0 / 8 == I4 / 8 && I0 / 8 == I5 / 8 && I0 / 8 == I6 / 8 && I0 / 8 == I7 / 8
            } {
                let input = if const { I0 < 8 } { a } else { b };
                return input.shuffle_consts_backend::<I0, I1, I2, I3, I4, I5, I6, I7>();
            }

            pick! {
              if #[cfg(any(
                target_feature = "ssse3",
                all(target_feature = "neon", target_arch = "aarch64"),
              ))] {
                let (a, b) = if const { I0 < 8 } { (a, b) } else { (b, a) };
                Self::shuffle_consts_with_two_sources::<I0, I1, I2, I3, I4, I5, I6, I7>(a, b)
              } else {
                // Without a byte lookup instruction, `shuffle` can stay a function call.
                // LLVM turns constant lane indices into moves and unpacks.
                let lanes: [u16; 16] = cast([a, b]);
                Self::from_array([
                  lanes[I0], lanes[I1], lanes[I2], lanes[I3],
                  lanes[I4], lanes[I5], lanes[I6], lanes[I7],
                ])
              }
            }
          }
        }
    }

    // The first output lane comes from `a`. Keep the lane pattern const so the
    // NEON match folds even when this is called from another crate.
    #[cfg(all(
        any(test, not(target_feature = "avx2")),
        any(target_feature = "ssse3", all(target_feature = "neon", target_arch = "aarch64")),
    ))]
    #[inline]
    fn shuffle_consts_with_two_sources<
        const I0: usize,
        const I1: usize,
        const I2: usize,
        const I3: usize,
        const I4: usize,
        const I5: usize,
        const I6: usize,
        const I7: usize,
    >(
        a: Self,
        b: Self,
    ) -> Self {
        let lanes = const {
            let indices = [I0, I1, I2, I3, I4, I5, I6, I7];
            let mut lanes = [0; 8];
            let mut i = 0;
            while i < 8 {
                let index = indices[i];
                let base = if index / 8 == I0 / 8 { 0 } else { 8 };
                lanes[i] = (base + index % 8) as u16;
                i += 1;
            }
            lanes
        };
        pick! {
          if #[cfg(all(
            target_feature = "neon",
            target_arch = "aarch64",
            target_endian = "little",
          ))] {
            // Older compilers need these cases to avoid table lookups.
            Self(match lanes {
              // Rotations.
              [1, 2, 3, 4, 5, 6, 7, 8] => vextq_u16::<1>(a.0, b.0),
              [2, 3, 4, 5, 6, 7, 8, 9] => vextq_u16::<2>(a.0, b.0),
              [3, 4, 5, 6, 7, 8, 9, 10] => vextq_u16::<3>(a.0, b.0),
              [4, 5, 6, 7, 8, 9, 10, 11] => vextq_u16::<4>(a.0, b.0),
              [5, 6, 7, 8, 9, 10, 11, 12] => vextq_u16::<5>(a.0, b.0),
              [6, 7, 8, 9, 10, 11, 12, 13] => vextq_u16::<6>(a.0, b.0),
              [7, 8, 9, 10, 11, 12, 13, 14] => vextq_u16::<7>(a.0, b.0),
              // Zips, unzips, and transposes.
              [0, 8, 1, 9, 2, 10, 3, 11] => vzip1q_u16(a.0, b.0),
              [4, 12, 5, 13, 6, 14, 7, 15] => vzip2q_u16(a.0, b.0),
              [0, 2, 4, 6, 8, 10, 12, 14] => vuzp1q_u16(a.0, b.0),
              [1, 3, 5, 7, 9, 11, 13, 15] => vuzp2q_u16(a.0, b.0),
              [0, 8, 2, 10, 4, 12, 6, 14] => vtrn1q_u16(a.0, b.0),
              [1, 9, 3, 11, 5, 13, 7, 15] => vtrn2q_u16(a.0, b.0),
              _ => [a, b].shuffle(Self::from_array(lanes)).0,
            })
          } else {
            [a, b].shuffle(Self::from_array(lanes))
          }
        }
    }

    /// Selects eight lanes from the concatenation of four inputs.
    #[cfg(any(test, not(target_feature = "avx2")))]
    #[inline]
    pub(crate) fn shuffle_consts_4<
        const I0: usize,
        const I1: usize,
        const I2: usize,
        const I3: usize,
        const I4: usize,
        const I5: usize,
        const I6: usize,
        const I7: usize,
    >(
        inputs: [Self; 4],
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
        }
        #[cfg(not(target_feature = "simd128"))]
        let other_sources = const {
            let indices = [I0, I1, I2, I3, I4, I5, I6, I7];
            let mut sources = 0u8;
            let mut i = 0;
            while i < 8 {
                sources |= 1 << (indices[i] / 8);
                i += 1;
            }
            sources & !(1 << (I0 / 8))
        };
        #[cfg(not(target_feature = "simd128"))]
        if other_sources == 0 {
            return inputs[I0 / 8].shuffle_consts_backend::<I0, I1, I2, I3, I4, I5, I6, I7>();
        }

        pick! {
          if #[cfg(any(
            target_feature = "ssse3",
            all(target_feature = "neon", target_arch = "aarch64"),
          ))] {
            if other_sources.is_power_of_two() {
                // Put the source of the first output lane first, as in shuffle_consts_2.
                let a = inputs[I0 / 8];
                let b = inputs[other_sources.trailing_zeros() as usize];
                return Self::shuffle_consts_with_two_sources::<I0, I1, I2, I3, I4, I5, I6, I7>(a, b);
            }

            inputs.shuffle(const {
              Self::from_array([
                I0 as u16, I1 as u16, I2 as u16, I3 as u16,
                I4 as u16, I5 as u16, I6 as u16, I7 as u16,
              ])
            })
          } else {
            // Constant lane indexing lets LLVM lower this to moves or shuffles.
            let lanes: [u16; 32] = cast(inputs);
            Self::from_array([
              lanes[I0], lanes[I1], lanes[I2], lanes[I3],
              lanes[I4], lanes[I5], lanes[I6], lanes[I7],
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn from_u8x16_low_backend(u: u8x16) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            cast(u.interleave_low(u8x16::ZERO))
          } else {
            let u_arr: [u8; 16] = cast(u);
            cast([
              u_arr[0] as u16,
              u_arr[1] as u16,
              u_arr[2] as u16,
              u_arr[3] as u16,
              u_arr[4] as u16,
              u_arr[5] as u16,
              u_arr[6] as u16,
              u_arr[7] as u16,
            ])
          }
        }
    }

    #[inline]
    pub(crate) fn from_u8x16_high_backend(u: u8x16) -> Self {
        pick! {
          if #[cfg(target_feature="sse2")] {
            cast(u.interleave_high(u8x16::ZERO))
          } else {
            let u_arr: [u8; 16] = cast(u);
            cast([
              u_arr[8] as u16,
              u_arr[9] as u16,
              u_arr[10] as u16,
              u_arr[11] as u16,
              u_arr[12] as u16,
              u_arr[13] as u16,
              u_arr[14] as u16,
              u_arr[15] as u16,
            ])
          }
        }
    }

    /// A helper for shuffle functions that turns indices of 16-bit lanes into
    /// byte indices that can be used with 8-bit shuffle intrinsics.
    ///
    /// This turns each 16-bit lane `i` into two 8-bit lanes `[2*i, 2*i + 1]`.
    ///
    /// This assumes `self` has already been reduced to the table's lane count,
    /// which may be at most 128 lanes so that `2 * i` still fits in a byte.
    #[allow(dead_code)]
    #[inline]
    fn to_byte_indices(self) -> u8x16 {
        // The byte offset of the lane, broadcast to every byte of the lane.
        let base = self.unbounded_shl_scalar(1);
        let base = base | base.unbounded_shl_scalar(8);

        // Then the offset of each byte within its lane. These bits are free because
        // every byte of `base` is a multiple of two. `from_ne_bytes` keeps this
        // correct on big endian, where the bytes of a lane are the other way around.
        const WITHIN_LANE: u16x8 = u16x8::splat(u16::from_ne_bytes([0, 1]));

        cast::<u16x8, u8x16>(base | WITHIN_LANE)
    }
}
}

#[cfg(any(
    target_feature = "simd128",
    all(target_feature = "neon", target_arch = "aarch64"),
))]
safe_target_feature! {
impl u16x8 {
    /// Splits 32-bit lanes into their low and high halves.
    #[inline]
    pub(crate) fn split_low_high(lanes: u32x8) -> (Self, Self) {
        let [a, b]: [Self; 2] = cast(lanes);

        pick! {
          if #[cfg(target_feature="simd128")] {
            (
              Self(u16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(a.0, b.0)),
              Self(u16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(a.0, b.0)),
            )
          } else {
            (Self(vuzp1q_u16(a.0, b.0)), Self(vuzp2q_u16(a.0, b.0)))
          }
        }
    }
}
}

impl u16x8 {
    /// The bit of each lane in a bitmask.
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
    ]);
}

#[cfg(test)]
mod tests {
    use crate::u16x8;

    #[test]
    fn test_shuffle_consts_2() {
        let lanes = core::array::from_fn::<_, 16, _>(|i| (i as u16 + 1) * 0x123);
        let (chunks, _) = lanes.as_chunks::<8>();
        let a = u16x8::from_array(chunks[0]);
        let b = u16x8::from_array(chunks[1]);

        macro_rules! permutations {
            ($([$($index:literal),+]),+ $(,)?) => {$(
                assert_eq!(
                    u16x8::shuffle_consts_2::<$($index),+>(a, b).to_array(),
                    [$(lanes[$index]),+],
                    "indices {:?}", [$($index),+],
                );
            )+};
        }
        permutations!(
            // Single source a or b.
            [3, 1, 0, 2, 6, 4, 7, 5],
            [11, 9, 8, 10, 14, 12, 15, 13],
            // All of b in order.
            [8, 9, 10, 11, 12, 13, 14, 15],
            // Both sources, without a special case.
            [2, 8, 15, 5, 5, 11, 0, 9],
            [13, 7, 0, 13, 1, 15, 4, 1],
            // Rotations, with the first lane from a and from b.
            [1, 2, 3, 4, 5, 6, 7, 8],
            [2, 3, 4, 5, 6, 7, 8, 9],
            [3, 4, 5, 6, 7, 8, 9, 10],
            [4, 5, 6, 7, 8, 9, 10, 11],
            [5, 6, 7, 8, 9, 10, 11, 12],
            [6, 7, 8, 9, 10, 11, 12, 13],
            [7, 8, 9, 10, 11, 12, 13, 14],
            [11, 12, 13, 14, 15, 0, 1, 2],
            // Zips, unzips, and transposes.
            [0, 8, 1, 9, 2, 10, 3, 11],
            [4, 12, 5, 13, 6, 14, 7, 15],
            [0, 2, 4, 6, 8, 10, 12, 14],
            [1, 3, 5, 7, 9, 11, 13, 15],
            [0, 8, 2, 10, 4, 12, 6, 14],
            [1, 9, 3, 11, 5, 13, 7, 15],
        );
    }

    #[test]
    fn test_shuffle_consts_4() {
        let lanes = core::array::from_fn::<_, 32, _>(|i| (i as u16 + 1) * 0x123);
        let (chunks, _) = lanes.as_chunks::<8>();
        let inputs = core::array::from_fn(|i| u16x8::from_array(chunks[i]));

        macro_rules! permutations {
            ($([$($index:literal),+]),+ $(,)?) => {$(
                assert_eq!(
                    u16x8::shuffle_consts_4::<$($index),+>(inputs).to_array(),
                    [$(lanes[$index]),+],
                    "indices {:?}", [$($index),+],
                );
            )+};
        }
        permutations!(
            // Rotate within the last input.
            [27, 28, 29, 30, 31, 24, 25, 26],
            // Rotate from the first input into the third.
            [3, 4, 5, 6, 7, 16, 17, 18],
            // Zip the third input with the first.
            [16, 0, 17, 1, 18, 2, 19, 3],
            // Mix all four inputs.
            [2, 16, 31, 5, 11, 27, 0, 17],
        );
    }
}
