use crate::backend_imports::*;

pick! {
  if #[cfg(target_feature="avx512bw")] {
    pub(crate) type Inner = __m512i;
  } else {
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    pub(crate) struct Inner {
      pub lo: u16x16,
      pub hi: u16x16,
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
impl u16x32 {
    #[inline]
    pub(crate) fn simd_eq_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_maskz_mov_epi16(
              _mm512_cmp_epu16_mask::<{_MM_CMPINT_EQ}>(self.0, rhs.0),
              _mm512_set1_epi16(-1),
            ))
          } else {
            Self(Inner {
              lo: self.0.lo.simd_eq(rhs.0.lo),
              hi: self.0.hi.simd_eq(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn simd_ne_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_maskz_mov_epi16(
              _mm512_cmp_epu16_mask::<{_MM_CMPINT_NE}>(self.0, rhs.0),
              _mm512_set1_epi16(-1),
            ))
          } else {
            Self(Inner {
              lo: self.0.lo.simd_ne(rhs.0.lo),
              hi: self.0.hi.simd_ne(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn simd_lt_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_maskz_mov_epi16(
              _mm512_cmp_epu16_mask::<{_MM_CMPINT_LT}>(self.0, rhs.0),
              _mm512_set1_epi16(-1),
            ))
          } else {
            Self(Inner {
              lo: rhs.0.lo.simd_gt(self.0.lo),
              hi: rhs.0.hi.simd_gt(self.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn simd_gt_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_maskz_mov_epi16(
              _mm512_cmp_epu16_mask::<{_MM_CMPINT_NLE}>(self.0, rhs.0),
              _mm512_set1_epi16(-1),
            ))
          } else {
            Self(Inner {
              lo: self.0.lo.simd_gt(rhs.0.lo),
              hi: self.0.hi.simd_gt(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn simd_le_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_maskz_mov_epi16(
              _mm512_cmp_epu16_mask::<{_MM_CMPINT_LE}>(self.0, rhs.0),
              _mm512_set1_epi16(-1),
            ))
          } else {
            Self(Inner {
              lo: self.0.lo.simd_le(rhs.0.lo),
              hi: self.0.hi.simd_le(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn simd_ge_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_maskz_mov_epi16(
              _mm512_cmp_epu16_mask::<{_MM_CMPINT_NLT}>(self.0, rhs.0),
              _mm512_set1_epi16(-1),
            ))
          } else {
            Self(Inner {
              lo: self.0.lo.simd_ge(rhs.0.lo),
              hi: self.0.hi.simd_ge(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn select_backend(self, if_true: Self, if_false: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_mask_blend_epi8(_mm512_movepi8_mask(self.0), if_false.0,if_true.0))
          } else {
            Self(Inner {
              lo: self.0.lo.select(if_true.0.lo, if_false.0.lo),
              hi: self.0.hi.select(if_true.0.hi, if_false.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn to_bitmask_backend(self) -> u32 {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            // use f16 move_mask since it is the same size as i16
            _mm512_movepi16_mask(self.0) as u32
          } else if #[cfg(target_feature="avx2")] {
            // narrowing keeps the sign of each lane, but works on 128-bit halves,
            // so its result has the middle two quarters swapped
            let bytes = _mm256_packs_epi16(self.0.lo.0, self.0.hi.0);
            _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(bytes)) as u32
          } else if #[cfg(all(target_feature="neon",target_arch="aarch64"))]{
            let halves: [i16x16; 2] = cast(self);
            cast::<_, u8x32>(halves.map(i8x16::from_i16x16_truncate)).to_bitmask()
          } else if #[cfg(target_feature="simd128")] {
            // narrowing keeps the sign of each lane
            let (lo, hi) = (self.0.lo.0, self.0.hi.0);
            let lo = i8x16_narrow_i16x8(lo.lo.0, lo.hi.0);
            let hi = i8x16_narrow_i16x8(hi.lo.0, hi.hi.0);
            i8x16_bitmask(lo) as u32 | (i8x16_bitmask(hi) as u32) << 16
          } else {
            self.0.lo.to_bitmask() | (self.0.hi.to_bitmask() << 16)
          }
        }
    }

    #[inline]
    pub(crate) fn from_bitmask_backend(bitmask: u32) -> Self {
        pick! {
          if #[cfg(target_feature = "avx512bw")] {
            Self(_mm512_movm_epi16(bitmask))
          } else {
            cast([u16x16::from_bitmask(bitmask), u16x16::from_bitmask(bitmask >> 16)])
          }
        }
    }

    #[inline]
    pub(crate) fn any_backend(self) -> bool {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            _mm512_movepi16_mask(self.0) != 0
          } else {
            (self.0.lo | self.0.hi).any()
          }
        }
    }

    #[inline]
    pub(crate) fn all_backend(self) -> bool {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            _mm512_movepi16_mask(self.0) == 0xFFFFFFFF
          } else {
            (self.0.lo & self.0.hi).all()
          }
        }
    }

    #[inline]
    pub(crate) fn interleave_low_backend(self, other: Self) -> Self {
        // `_mm512_unpacklo_epi16` cannot be used because it acts within each
        // 128-bit lane, which is a different operation.
        let [self_a, _] = cast::<u16x32, [u16x16; 2]>(self);
        let [other_a, _] = cast::<u16x32, [u16x16; 2]>(other);
        cast([
            self_a.interleave_low(other_a),
            self_a.interleave_high(other_a),
        ])
    }

    #[inline]
    pub(crate) fn interleave_high_backend(self, other: Self) -> Self {
        // `_mm512_unpackhi_epi16` cannot be used because it acts within each
        // 128-bit lane, which is a different operation.
        let [_, self_b] = cast::<u16x32, [u16x16; 2]>(self);
        let [_, other_b] = cast::<u16x32, [u16x16; 2]>(other);
        cast([
            self_b.interleave_low(other_b),
            self_b.interleave_high(other_b),
        ])
    }

    #[inline]
    pub(crate) fn shuffle_backend(self, indices: u16x32) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512bw"))] {
            Self(_mm512_permutexvar_epi16(indices.0, self.0))
          } else {
            let self_halfs = cast::<u16x32, [u16x16; 2]>(self);
            let [indices_a, indices_b] = cast::<u16x32, [u16x16; 2]>(indices);

            cast([self_halfs.shuffle(indices_a), self_halfs.shuffle(indices_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_backend(self, indices: u16x32) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512bw"))] {
            self.shuffle(indices) & indices.simd_lt(32)
          } else {
            let self_halfs = cast::<u16x32, [u16x16; 2]>(self);
            let [indices_a, indices_b] = cast::<u16x32, [u16x16; 2]>(indices);

            cast([self_halfs.shuffle_zeroing(indices_a), self_halfs.shuffle_zeroing(indices_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_backend(self, indices: u16x32) -> Self {
        pick! {
          if #[cfg(all(target_feature = "avx512bw"))] {
            // `avx512` shuffle intrinsics are wrapping
            self.shuffle(indices)
          } else {
            let self_halfs = cast::<u16x32, [u16x16; 2]>(self);
            let [indices_a, indices_b] = cast::<u16x32, [u16x16; 2]>(indices);

            cast([self_halfs.shuffle_wrapping(indices_a), self_halfs.shuffle_wrapping(indices_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_2_backend(inputs: [Self; 2], indices: u16x32) -> u16x32 {
        pick! {
          if #[cfg(all(target_feature = "avx512bw"))] {
            u16x32(_mm512_permutex2var_epi16(inputs[0].0, indices.0, inputs[1].0))
          } else {
            inputs[0].shuffle_zeroing(indices) | inputs[1].shuffle_zeroing(indices - 32)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_2_backend(inputs: [Self; 2], indices: u16x32) -> u16x32 {
        pick! {
          if #[cfg(target_feature = "avx512bw")] {
            inputs.shuffle(indices) & indices.simd_lt(64)
          } else {
            inputs.shuffle(indices)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_2_backend(inputs: [Self; 2], indices: u16x32) -> u16x32 {
        pick! {
          if #[cfg(all(target_feature = "avx512bw"))] {
            // `avx512` shuffle intrinsics are wrapping
            inputs.shuffle(indices)
          } else {
            inputs.shuffle(indices & 63)
          }
        }
    }

    #[inline]
    pub(crate) fn shuffle_3_backend(inputs: [Self; 3], indices: u16x32) -> u16x32 {
        [inputs[0], inputs[1]].shuffle_zeroing(indices) | inputs[2].shuffle_zeroing(indices - 64)
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_3_backend(inputs: [Self; 3], indices: u16x32) -> u16x32 {
        inputs.shuffle(indices)
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_3_backend(inputs: [Self; 3], indices: u16x32) -> u16x32 {
        inputs.shuffle(indices % 96)
    }

    #[inline]
    pub(crate) fn shuffle_4_backend(inputs: [Self; 4], indices: u16x32) -> u16x32 {
        [inputs[0], inputs[1]].shuffle_zeroing(indices)
            | [inputs[2], inputs[3]].shuffle_zeroing(indices - 64)
    }

    #[inline]
    pub(crate) fn shuffle_zeroing_4_backend(inputs: [Self; 4], indices: u16x32) -> u16x32 {
        inputs.shuffle(indices)
    }

    #[inline]
    pub(crate) fn shuffle_wrapping_4_backend(inputs: [Self; 4], indices: u16x32) -> u16x32 {
        inputs.shuffle(indices & 127)
    }

    #[inline]
    pub(crate) fn transpose_backend(data: [Self; 32]) -> [Self; 32] {
        // 4x4 squares of `u16x8` are faster than 2x2 squares of `u16x16` on most
        // targets, since `u16x16::transpose` isn't always inlined
        transpose_squares!(data, u16x8, [0 1 2 3])
    }

    #[inline]
    pub(crate) fn replace_const_backend<const INDEX: usize>(self, value: u16) -> Self {
        /// Because of limitations in const generics, this must have separate
        /// branches per index. This macro is used to avoid duplication.
        macro_rules! use_indices {
      (
        0..32 = [$($INDEX:literal),*],
        0..16 = [$($LOW_INDEX:literal),*],
        16..32 = [$($HIGH_INDEX:literal),*]
      ) => {
        pick! {
          if #[cfg(target_feature = "avx512bw")] {
            Self(_mm512_mask_set1_epi16(
                self.0,
                const { 1 << INDEX },
                value.cast_signed(),
            ))
          } else {
            let [self_a, self_b] = cast::<u16x32, [u16x16; 2]>(self);

            if const { INDEX < 16 } {
              let result_a = match INDEX {
                $($LOW_INDEX => self_a.replace_const::<$LOW_INDEX>(value),)*
                16.. => unreachable!(),
              };

              cast([result_a, self_b])
            } else {
              let result_b = match INDEX {
                $($HIGH_INDEX => self_b.replace_const::<{ $HIGH_INDEX - 16 }>(value),)*
                ..16 | 32.. => unreachable!(),
              };

              cast([self_a, result_b])
            }
          }
        }
      };
    }
        use_indices! {
          0..32 = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            25, 26, 27, 28, 29, 30, 31
          ],
          0..16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
          16..32 = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
        }
    }

    #[inline]
    pub(crate) fn extract_const_backend<const INDEX: usize>(self) -> u16 {
        /// Because of limitations in const generics, this must have separate
        /// branches per index. This macro is used to avoid duplication.
        macro_rules! use_indices {
      (
        0..32 = [$($INDEX:literal),*],
        0..16 = [$($LOW_INDEX:literal),*],
        16..32 = [$($HIGH_INDEX:literal),*]
      ) => {
        pick! {
          if #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))] {
            match INDEX {
              $($INDEX => {
                let quarter = u16x8(_mm512_extracti32x4_epi32::<{ $INDEX / 8 }>(self.0));
                quarter.extract_const::<{ $INDEX % 8 }>()
              })*
              32.. => unreachable!()
            }
          } else {
            let [self_a, self_b] = cast::<u16x32, [u16x16; 2]>(self);

            if const { INDEX < 16 } {
              match INDEX {
                $($LOW_INDEX => self_a.extract_const::<$LOW_INDEX>(),)*
                16.. => unreachable!(),
              }
            } else {
              match INDEX {
                $($HIGH_INDEX => self_b.extract_const::<{ $HIGH_INDEX - 16 }>(),)*
                ..16 | 32.. => unreachable!(),
              }
            }
          }
        }
      };
    }
        use_indices! {
          0..32 = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            25, 26, 27, 28, 29, 30, 31
          ],
          0..16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
          16..32 = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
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
impl u16x32 {
    #[inline]
    pub(crate) fn neg_backend(self) -> Self {
        pick! {
            if #[cfg(target_feature = "avx512bw")] {
                Self::default() - self
            } else {
                Self(Inner {
                    lo: -self.0.lo,
                    hi: -self.0.hi,
                })
            }
        }
    }

    #[inline]
    pub(crate) fn not_backend(self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_xor_si512(self.0, _mm512_set1_epi16(-1)))
          } else {
            Self(Inner {
              lo: !self.0.lo,
              hi: !self.0.hi,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn add_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_add_epi16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo + rhs.0.lo,
              hi: self.0.hi + rhs.0.hi,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn sub_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_sub_epi16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo - rhs.0.lo,
              hi: self.0.hi - rhs.0.hi,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn mul_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_mullo_epi16(self.0, rhs.0))
          } else {
            Self(Inner { lo: self.0.lo * rhs.0.lo, hi: self.0.hi * rhs.0.hi })
          }
        }
    }

    #[inline]
    pub(crate) fn bitand_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_and_si512(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo & rhs.0.lo,
              hi: self.0.hi & rhs.0.hi,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn bitor_backend(self, rhs: Self) -> Self {
        pick! {
        if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_or_si512(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo | rhs.0.lo,
              hi: self.0.hi | rhs.0.hi,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn bitxor_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_xor_si512(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo ^ rhs.0.lo,
              hi: self.0.hi ^ rhs.0.hi,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_add_backend(self) -> u16 {
        let array: [u16x16; 2] = cast(self);
        (array[0] + array[1]).reduce_add()
    }

    #[inline]
    pub(crate) fn reduce_mul_backend(self) -> u16 {
        let array: [u16x16; 2] = cast(self);
        (array[0] * array[1]).reduce_mul()
    }

    #[inline]
    pub(crate) fn count_ones_backend(self) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bitalg", target_feature="avx512bw"))] {
            Self(_mm512_popcnt_epi16(self.0))
          } else if #[cfg(target_feature="avx512bw")] {
            // Add the counts of both bytes of each element
            let bytes = cast::<u16x32, u8x64>(self).count_ones();
            Self(_mm512_maddubs_epi16(bytes.0, _mm512_set1_epi8(1)))
          } else {
            Self(Inner {
              lo: self.0.lo.count_ones(),
              hi: self.0.hi.count_ones(),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn bitselect_backend(self, if_one: Self, if_zero: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_or_si512(
                _mm512_and_si512(if_one.0, self.0),
                _mm512_andnot_si512(self.0, if_zero.0),
            ))
          } else {
            Self(Inner {
              lo: self.0.lo.bitselect(if_one.0.lo, if_zero.0.lo),
              hi: self.0.hi.bitselect(if_one.0.hi, if_zero.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn shl_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            // Mask `rhs` to 15 to match `wrapping_shl`.
            let rhs = _mm512_and_si512(rhs.0, _mm512_set1_epi16(15));
            Self(_mm512_sllv_epi16(self.0, rhs))
          } else {
            let [self_a, self_b]: [u16x16; 2] = cast(self);
            let [rhs_a, rhs_b]: [u16x16; 2] = cast(rhs);

            cast([self_a << rhs_a, self_b << rhs_b])
          }
        }
    }

    #[inline]
    pub(crate) fn shl_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            // Use `rhs % 16` to perform wrapping shift and not unbounded shift.
            let shift = rhs as u16 & 15;
            Self(_mm512_sllv_epi16(self.0, _mm512_set1_epi16(shift as i16)))
          } else {
            Self(Inner {
              lo: self.0.lo << rhs,
              hi: self.0.hi << rhs,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn shr_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            // Mask `rhs` to 15 to match `wrapping_shr`.
            let rhs = _mm512_and_si512(rhs.0, _mm512_set1_epi16(15));
            Self(_mm512_srlv_epi16(self.0, rhs))
          } else {
            let [self_a, self_b]: [u16x16; 2] = cast(self);
            let [rhs_a, rhs_b]: [u16x16; 2] = cast(rhs);

            cast([self_a >> rhs_a, self_b >> rhs_b])
          }
        }
    }

    #[inline]
    pub(crate) fn shr_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            // Use `rhs % 16` to perform wrapping shift and not unbounded shift.
            let shift = rhs as u16 & 15;
            Self(_mm512_srlv_epi16(self.0, _mm512_set1_epi16(shift as i16)))
          } else {
            Self(Inner {
              lo: self.0.lo >> rhs,
              hi: self.0.hi >> rhs,
            })
          }
        }
    }

    #[inline]
    pub(crate) fn max_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_max_epu16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo.max(rhs.0.lo),
              hi: self.0.hi.max(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn min_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_min_epu16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo.min(rhs.0.lo),
              hi: self.0.hi.min(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_max_backend(self) -> u16 {
        let array: [u16x16; 2] = cast(self);
        array[0].max(array[1]).reduce_max()
    }

    #[inline]
    pub(crate) fn reduce_min_backend(self) -> u16 {
        let array: [u16x16; 2] = cast(self);
        array[0].min(array[1]).reduce_min()
    }

    #[inline]
    pub(crate) fn unbounded_shl_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_sllv_epi16(self.0, rhs.0))
          } else {
            let [self_a, self_b] = cast::<u16x32, [u16x16; 2]>(self);
            let [rhs_a, rhs_b] = cast::<u16x32, [u16x16; 2]>(rhs);

            cast([self_a.unbounded_shl(rhs_a), self_b.unbounded_shl(rhs_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shl_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            // `u32 as u16` truncates the higher half so we need to manually
            // saturate.
            Self(_mm512_sllv_epi16(self.0, _mm512_set1_epi16(rhs.min(u16::MAX as u32) as u16 as i16)))
          } else {
            Self(Inner {
              lo: self.0.lo.unbounded_shl_scalar(rhs),
              hi: self.0.hi.unbounded_shl_scalar(rhs),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shr_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_srlv_epi16(self.0, rhs.0))
          } else {
            let [self_a, self_b] = cast::<u16x32, [u16x16; 2]>(self);
            let [rhs_a, rhs_b] = cast::<u16x32, [u16x16; 2]>(rhs);

            cast([self_a.unbounded_shr(rhs_a), self_b.unbounded_shr(rhs_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shr_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            // `u32 as u16` truncates the higher half so we need to manually
            // saturate.
            Self(_mm512_srlv_epi16(self.0, _mm512_set1_epi16(rhs.min(u16::MAX as u32) as u16 as i16)))
          } else {
            Self(Inner {
              lo: self.0.lo.unbounded_shr_scalar(rhs),
              hi: self.0.hi.unbounded_shr_scalar(rhs),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_add_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_adds_epu16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo.saturating_add(rhs.0.lo),
              hi: self.0.hi.saturating_add(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_sub_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_subs_epu16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo.saturating_sub(rhs.0.lo),
              hi: self.0.hi.saturating_sub(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_mul_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            let (low, high) = self.mul_keep_low_high(rhs);
            low | high.simd_ne(Self::ZERO)
          } else {
            let [self_a, self_b] = cast::<u16x32, [u16x16; 2]>(self);
            let [rhs_a, rhs_b] = cast::<u16x32, [u16x16; 2]>(rhs);

            cast([self_a.saturating_mul(rhs_a), self_b.saturating_mul(rhs_b)])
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
    pub(crate) fn mul_keep_low_high_backend(self, rhs: Self) -> (Self, Self) {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            (self * rhs, self.mul_keep_high(rhs))
          } else {
            let [self_a, self_b] = cast::<u16x32, [u16x16; 2]>(self);
            let [rhs_a, rhs_b] = cast::<u16x32, [u16x16; 2]>(rhs);

            let result_a = self_a.mul_keep_low_high(rhs_a);
            let result_b = self_b.mul_keep_low_high(rhs_b);
            (
              cast([result_a.0, result_b.0]),
              cast([result_a.1, result_b.1]),
            )
          }
        }
    }

    #[inline]
    pub(crate) fn mul_keep_high_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx512bw")] {
            Self(_mm512_mulhi_epu16(self.0, rhs.0))
          } else {
            let [self_a, self_b] = cast::<u16x32, [u16x16; 2]>(self);
            let [rhs_a, rhs_b] = cast::<u16x32, [u16x16; 2]>(rhs);

            cast([self_a.mul_keep_high(rhs_a), self_b.mul_keep_high(rhs_b)])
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
impl u16x32 {
    #[inline]
    pub(crate) fn saturating_add_signed_backend(self, rhs: i16x32) -> Self {
        pick! {
            if #[cfg(target_feature="avx512bw")] {
                let (result, overflow) = self.overflowing_add_signed(rhs);
                overflow.select(rhs.is_positive().cast_unsigned(), result)
            } else {
                Self(Inner {
                    lo: self.0.lo.saturating_add_signed(rhs.0.lo),
                    hi: self.0.hi.saturating_add_signed(rhs.0.hi),
                })
            }
        }
    }
}
}

safe_target_feature! {
// Internal helpers and backend of inconsistent functions.
impl u16x32 {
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
        const I16: usize,
        const I17: usize,
        const I18: usize,
        const I19: usize,
        const I20: usize,
        const I21: usize,
        const I22: usize,
        const I23: usize,
        const I24: usize,
        const I25: usize,
        const I26: usize,
        const I27: usize,
        const I28: usize,
        const I29: usize,
        const I30: usize,
        const I31: usize,
    >(
        self,
    ) -> Self {
        if const {
            matches!(
                [
                    I0, I1, I2, I3, I4, I5, I6, I7,
                    I8, I9, I10, I11, I12, I13, I14, I15,
                    I16, I17, I18, I19, I20, I21, I22, I23,
                    I24, I25, I26, I27, I28, I29, I30, I31,
                ],
                [
                    0, 1, 2, 3, 4, 5, 6, 7,
                    8, 9, 10, 11, 12, 13, 14, 15,
                    16, 17, 18, 19, 20, 21, 22, 23,
                    24, 25, 26, 27, 28, 29, 30, 31,
                ]
            )
        } {
            return self;
        }

        pick! {
          if #[cfg(target_feature = "avx512bw")] {
            self.shuffle(const {
              Self::from_array([
                I0 as u16, I1 as u16, I2 as u16, I3 as u16, I4 as u16, I5 as u16, I6 as u16, I7 as u16,
                I8 as u16, I9 as u16, I10 as u16, I11 as u16, I12 as u16, I13 as u16, I14 as u16, I15 as u16,
                I16 as u16, I17 as u16, I18 as u16, I19 as u16, I20 as u16, I21 as u16, I22 as u16, I23 as u16,
                I24 as u16, I25 as u16, I26 as u16, I27 as u16, I28 as u16, I29 as u16, I30 as u16, I31 as u16,
              ])
            })
          } else {
            Self(Inner {
              lo: u16x16::shuffle_consts_2::<
                  I0, I1, I2, I3, I4, I5, I6, I7,
                  I8, I9, I10, I11, I12, I13, I14, I15,
              >(self.0.lo, self.0.hi),
              hi: u16x16::shuffle_consts_2::<
                  I16, I17, I18, I19, I20, I21, I22, I23,
                  I24, I25, I26, I27, I28, I29, I30, I31,
              >(self.0.lo, self.0.hi),
            })
          }
        }
    }
}
}
