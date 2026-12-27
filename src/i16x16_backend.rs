use crate::backend_imports::*;

pick! {
  if #[cfg(target_feature="avx2")] {
    pub(crate) type Inner = __m256i;
  } else {
    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    pub(crate) struct Inner {
      pub lo: i16x8,
      pub hi: i16x8,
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
impl i16x16 {
    #[inline]
    pub(crate) fn simd_lt_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            !Self(_mm256_xor_si256(_mm256_cmpgt_epi16(self.0, rhs.0), _mm256_cmpeq_epi16(self.0,rhs.0)))
          } else {
            Self(Inner {
              lo: self.0.lo.simd_lt(rhs.0.lo),
              hi: self.0.hi.simd_lt(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn simd_gt_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_cmpgt_epi16(self.0, rhs.0))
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
          if #[cfg(target_feature="avx2")] {
            !self.simd_gt(rhs)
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
          if #[cfg(target_feature="avx2")] {
            !self.simd_lt(rhs)
          } else {
            Self(Inner {
              lo: self.0.lo.simd_ge(rhs.0.lo),
              hi: self.0.hi.simd_ge(rhs.0.hi),
            })
          }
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
impl i16x16 {
    #[inline]
    pub(crate) fn shr_backend(self, rhs: u16x16) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bw", target_feature="avx512vl"))] {
            // Mask `rhs` to 15 to match `wrapping_shr`.
            let rhs = _mm256_and_si256(rhs.0, _mm256_set1_epi16(15));
            cast(_mm256_srav_epi16(self.0, rhs))
          } else {
            let [self_a, self_b]: [i16x8; 2] = cast(self);
            let [rhs_a, rhs_b]: [u16x8; 2] = cast(rhs);

            cast([self_a >> rhs_a, self_b >> rhs_b])
          }
        }
    }

    #[inline]
    pub(crate) fn shr_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            // Use `rhs % 16` to perform wrapping shift and not unbounded shift.
            let shift = cast([rhs as u64 & 15, 0]);
            Self(_mm256_sra_epi16(self.0, shift))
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
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_max_epi16(self.0, rhs.0))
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
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_min_epi16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo.min(rhs.0.lo),
              hi: self.0.hi.min(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn reduce_max_backend(self) -> i16 {
        let arr: [i16x8; 2] = cast(self);

        arr[0].max(arr[1]).reduce_max()
    }

    #[inline]
    pub(crate) fn reduce_min_backend(self) -> i16 {
        let arr: [i16x8; 2] = cast(self);

        arr[0].min(arr[1]).reduce_min()
    }

    #[inline]
    pub(crate) fn unbounded_shr_backend(self, rhs: u16x16) -> Self {
        pick! {
          if #[cfg(all(target_feature="avx512bw", target_feature="avx512vl"))] {
            cast(_mm256_srav_epi16(self.0, rhs.0))
          } else {
            let [self_a, self_b] = cast::<i16x16, [i16x8; 2]>(self);
            let [rhs_a, rhs_b] = cast::<u16x16, [u16x8; 2]>(rhs);

            cast([self_a.unbounded_shr(rhs_a), self_b.unbounded_shr(rhs_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn unbounded_shr_scalar_backend(self, rhs: u32) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_sra_epi16(self.0, cast([rhs as u64, 0])))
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
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_adds_epi16(self.0, rhs.0))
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
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_subs_epi16(self.0, rhs.0))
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
          if #[cfg(target_feature="avx2")] {
            // Interleaving the halves of the products gives the 32-bit products,
            // and packing them keeps their order within each 128-bit lane.
            let low = self * rhs;
            let high = self.mul_keep_high(rhs);

            Self(_mm256_packs_epi32(
              _mm256_unpacklo_epi16(low.0, high.0),
              _mm256_unpackhi_epi16(low.0, high.0),
            ))
          } else {
            let [self_a, self_b] = cast::<i16x16, [i16x8; 2]>(self);
            let [rhs_a, rhs_b] = cast::<i16x16, [i16x8; 2]>(rhs);

            cast([self_a.saturating_mul(rhs_a), self_b.saturating_mul(rhs_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn overflowing_mul_backend(self, rhs: Self) -> (Self, Self) {
        let (low, high) = self.mul_keep_low_high(rhs);
        let low = cast::<u16x16, i16x16>(low);

        let overflow = high.simd_ne(low.is_negative());
        (low, overflow)
    }

    #[inline]
    pub(crate) fn widening_mul_backend(self, rhs: Self) -> i32x16 {
        pick! {
          if #[cfg(all(target_feature="avx2", not(target_feature="avx512f")))] {
            // With AVX-512, extending the inputs is faster than interleaving.
            let low = self * rhs;
            let high = self.mul_keep_high(rhs);

            cast([low.interleave_low(high), low.interleave_high(high)])
          } else {
            let [self_a, self_b] = cast::<i16x16, [i16x8; 2]>(self);
            let [rhs_a, rhs_b] = cast::<i16x16, [i16x8; 2]>(rhs);

            cast([self_a.widening_mul(rhs_a), self_b.widening_mul(rhs_b)])
          }
        }
    }

    #[inline]
    pub(crate) fn mul_keep_low_high_backend(self, rhs: Self) -> (u16x16, i16x16) {
        pick! {
          if #[cfg(target_feature="avx2")] {
            (cast(self * rhs), self.mul_keep_high(rhs))
          } else {
            let [self_a, self_b] = cast::<i16x16, [i16x8; 2]>(self);
            let [rhs_a, rhs_b] = cast::<i16x16, [i16x8; 2]>(rhs);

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
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_mulhi_epi16(self.0, rhs.0))
          } else {
            let [self_a, self_b] = cast::<i16x16, [i16x8; 2]>(self);
            let [rhs_a, rhs_b] = cast::<i16x16, [i16x8; 2]>(rhs);

            cast([self_a.mul_keep_high(rhs_a), self_b.mul_keep_high(rhs_b)])
          }
        }
    }
}
}

safe_target_feature! {
// Backend of SIMD signed integer functions.
//
// It is important that only backends of public functions from
// `src/simd_signed.rs` are placed in this `impl` block (no unrelated items such
// as helper functions), because on the `generics` branch which cannot be merged
// until Rust `v1.102.0`, this `impl` block turns into a trait implementation of
// a `SimdSignedBackend` trait, meaning unrelated items result in a compile
// error. There should be a utilities `impl` block at the bottom of the file.
impl i16x16 {
    #[inline]
    pub(crate) fn abs_backend(self) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_abs_epi16(self.0))
          } else {
            Self(Inner {
              lo: self.0.lo.abs(),
              hi: self.0.hi.abs(),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn is_positive_backend(self) -> Self {
        pick! {
          if #[cfg(all(target_feature="neon", target_arch="aarch64"))] {
            // `neon` has dedicated greater-than-zero intrinsics.
            Self(Inner {
              lo: self.0.lo.is_positive(),
              hi: self.0.hi.is_positive(),
            })
          } else {
            self.simd_gt(Self::ZERO)
          }
        }
    }

    #[inline]
    pub(crate) fn is_negative_backend(self) -> Self {
        pick! {
          if #[cfg(target_feature = "avx2")] {
            Self(_mm256_srai_epi16::<15>(self.0))
          } else {
            Self(Inner {
              lo: self.0.lo.is_negative(),
              hi: self.0.hi.is_negative(),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn saturating_neg_backend(self) -> Self {
        pick! {
            if #[cfg(target_feature="avx2")] {
                Self(_mm256_subs_epi16(_mm256_setzero_si256(), self.0))
            } else {
                Self(Inner {
                  lo: self.0.lo.saturating_neg(),
                  hi: self.0.hi.saturating_neg(),
                })
            }
        }
    }

    #[inline]
    pub(crate) fn saturating_abs_backend(self) -> Self {
        pick! {
            if #[cfg(target_feature = "avx2")] {
                // If `self == MIN`, flip all bits to change the result from
                // `MIN` to `MAX`
                self.abs() ^ self.simd_eq(Self::MIN)
            } else {
                Self(Inner {
                    lo: self.0.lo.saturating_abs(),
                    hi: self.0.hi.saturating_abs(),
                })
            }
        }
    }

    #[inline]
    pub(crate) fn saturating_add_unsigned_backend(self, rhs: u16x16) -> Self {
        pick! {
            if #[cfg(target_feature = "avx2")] {
                let (result, overflow) = self.overflowing_add_unsigned(rhs);
                overflow.select(Self::MAX, result)
            } else {
                Self(Inner {
                    lo: self.0.lo.saturating_add_unsigned(rhs.0.lo),
                    hi: self.0.hi.saturating_add_unsigned(rhs.0.hi),
                })
            }
        }
    }
}
}

safe_target_feature! {
// Internal helpers and backend of inconsistent functions.
impl i16x16 {
    #[inline]
    pub(crate) fn from_i8x16_backend(v: i8x16) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            i16x16(_mm256_cvtepi8_epi16(v.0))
          } else if #[cfg(target_feature="sse4.1")] {
            Self(Inner {
              lo: i16x8(_mm_cvtepi8_epi16(v.0)),
              hi: i16x8(_mm_cvtepi8_epi16(_mm_unpackhi_epi64(v.0, v.0)))
            })
          } else if #[cfg(target_feature="sse2")] {
            Self(Inner {
              lo: i16x8(_mm_srai_epi16::<8>( _mm_unpacklo_epi8(v.0, v.0))),
              hi: i16x8(_mm_srai_epi16::<8>( _mm_unpackhi_epi8(v.0, v.0))),
            })
          } else {

            i16x16::from_array([
              v.as_array()[0] as i16,
              v.as_array()[1] as i16,
              v.as_array()[2] as i16,
              v.as_array()[3] as i16,
              v.as_array()[4] as i16,
              v.as_array()[5] as i16,
              v.as_array()[6] as i16,
              v.as_array()[7] as i16,
              v.as_array()[8] as i16,
              v.as_array()[9] as i16,
              v.as_array()[10] as i16,
              v.as_array()[11] as i16,
              v.as_array()[12] as i16,
              v.as_array()[13] as i16,
              v.as_array()[14] as i16,
              v.as_array()[15] as i16,
              ])
          }
        }
    }

    #[inline]
    pub(crate) fn dot_backend(self, rhs: Self) -> i32x8 {
        pick! {
          if #[cfg(target_feature="avx2")] {
            i32x8( _mm256_madd_epi16(self.0, rhs.0))
          } else {
            i32x8(crate::i32x8_backend::Inner {
              lo: self.0.lo.dot(rhs.0.lo),
              hi: self.0.hi.dot(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn mul_scale_round_backend(self, rhs: Self) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_mulhrs_epi16(self.0, rhs.0))
          } else {
            Self(Inner {
              lo: self.0.lo.mul_scale_round(rhs.0.lo),
              hi: self.0.hi.mul_scale_round(rhs.0.hi),
            })
          }
        }
    }

    #[inline]
    pub(crate) fn mul_scale_round_n_backend(self, rhs: i16) -> Self {
        pick! {
          if #[cfg(target_feature="avx2")] {
            Self(_mm256_mulhrs_epi16(self.0, _mm256_set1_epi16(rhs)))
          } else {
            Self(Inner {
              lo: self.0.lo.mul_scale_round_n(rhs),
              hi: self.0.hi.mul_scale_round_n(rhs),
            })
          }
        }
    }
}
}
