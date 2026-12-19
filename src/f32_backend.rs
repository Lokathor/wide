use crate::{f32x4, f32x8, f64x4, f64x8};

macro_rules! n_where_f64_is_supported {
    ($f32xN:ident, $f64xN:ident) => {
        impl $f32xN {
            #[inline]
            #[allow(dead_code)]
            pub(crate) fn software_mul_add(a: Self, b: Self, c: Self) -> Self {
                // Ported from the `fearless-simd` crate:
                // https://github.com/linebender/fearless_simd/blob/main/fearless_simd/src/math.rs

                let a = a.to_f64();
                let b = b.to_f64();
                let c = c.to_f64();

                // Every finite f32 product is exactly representable as f64. Every exact finite
                // product-plus-add is a multiple of 2^-298 with magnitude below 2^256, so none of
                // these operations underflow or overflow in f64. Usually the f64 sum can be
                // narrowed directly. For a normal f32 result, the only possible double-rounding
                // error is when that sum is exactly halfway between two adjacent f32 values. This
                // also recognizes the f32 finite/infinity overflow threshold.
                let product = a * b;
                let mut sum = product + c;

                const MIDPOINT_FRACTION_MASK: i64 = 0x1fff_ffff;
                const MIDPOINT_FRACTION: i64 = 0x1000_0000;
                let midpoint = (sum.to_bits().cast_signed() & MIDPOINT_FRACTION_MASK)
                    .simd_eq(MIDPOINT_FRACTION);
                // Subnormal f32 values have fewer than 24 significant bits, so their midpoint
                // position within the f64 significand varies with the result's exponent. Use a
                // provisional narrowing to identify every result whose rounding interval touches
                // the subnormal range, including zero and the smallest normal value. Those rare
                // lanes take the general round-to-odd path below.
                let mut provisional = sum.to_f32();
                let abs_provisional_bits = provisional.to_bits().cast_signed() & 0x7fff_ffff;
                let at_most_min_normal = abs_provisional_bits.simd_lt(0x0080_0001);
                let subnormal = at_most_min_normal.to_i64();
                let round_to_odd = midpoint | subnormal;
                let any_round_to_odd = round_to_odd.any();

                // Optimization notes:
                // On uniform numeric values over the entire range, this branch only fires once per 685k calls,
                // and on uniform numeric values in [-1, 1) it fires once in 17k calls (empirically).
                // So it is worth putting under an `if` despite the branch misprediction penalty.
                // Outlining this into a #[cold] function regresses performance on both fast and slow paths.
                // TODO: try using std::hint::cold_path() once MSRV is >= 1.95 and see if that does anything
                if any_round_to_odd {
                    // Knuth's unconditional TwoSum establishes
                    // `sum + error == product + c` exactly. If a candidate addition was
                    // inexact and its rounded f64 significand is even, shift it by one ULP toward
                    // the error. This produces the round-to-odd intermediate from Theorem 3.
                    let r#virtual = sum - product;
                    let error = (product - (sum - r#virtual)) + (c - r#virtual);

                    let sum_bits = sum.to_bits().cast_signed();
                    let even = (sum_bits & 1).simd_eq(0);
                    // Negate the sign bit and set the low bit: -1 if signs differ, +1 otherwise.
                    let sign = ((sum_bits ^ error.to_bits().cast_signed()).cast_unsigned()
                        >> 63u32)
                        .cast_signed();
                    let direction = -sign | 1;
                    sum = (round_to_odd & even & !error.simd_eq(0.0).to_bits().cast_signed())
                        .select(
                            $f64xN::from_bits((sum_bits + direction).cast_unsigned()),
                            sum,
                        );

                    provisional = sum.to_f32();
                }

                provisional
            }
        }
    };
}
n_where_f64_is_supported!(f32x4, f64x4);
n_where_f64_is_supported!(f32x8, f64x8);

#[cfg(test)]
mod tests {
    use crate::{f32x4, f32x8, f64x4, f64x8, i32x4, i32x8, i64x4, i64x8};

    /// Tests internal `f32`<->`f64` and `i32`<->`i64` conversion helpers used
    /// to implement `software_mul_add`.
    ///
    /// If these functions become public later, this test can be removed.
    #[test]
    fn test_conversion_helpers() {
        // Cannot use `fuzz_iter` because that is defined in the integration
        // tests directory, and this must be a unit test because the functions
        // are internal.

        for x in (0..100usize).map(|i| {
            f32x4::from_array(core::array::from_fn(|lane| {
                i.wrapping_mul(9).wrapping_add(lane) as f32 * 1.56
            }))
        }) {
            assert_eq!(
                x.to_f64(),
                f64x4::from_array(x.to_array().map(|x| x as f64))
            );
        }
        for x in (0..100usize).map(|i| {
            f64x4::from_array(core::array::from_fn(|lane| {
                i.wrapping_mul(9).wrapping_add(lane) as f64 * 1.56
            }))
        }) {
            assert_eq!(
                x.to_f32(),
                f32x4::from_array(x.to_array().map(|x| x as f32))
            );
        }

        for x in (0..100usize).map(|i| {
            f32x8::from_array(core::array::from_fn(|lane| {
                i.wrapping_mul(9).wrapping_add(lane) as f32 * 1.56
            }))
        }) {
            assert_eq!(
                x.to_f64(),
                f64x8::from_array(x.to_array().map(|x| x as f64))
            );
        }
        for x in (0..100usize).map(|i| {
            f64x8::from_array(core::array::from_fn(|lane| {
                i.wrapping_mul(9).wrapping_add(lane) as f64 * 1.56
            }))
        }) {
            assert_eq!(
                x.to_f32(),
                f32x8::from_array(x.to_array().map(|x| x as f32))
            );
        }

        for x in (0..100usize)
            .map(|i| {
                i32x4::from_array(core::array::from_fn(|lane| {
                    i.wrapping_mul(9).wrapping_add(lane) as i32
                }))
            })
            .flat_map(|x| [x, -x])
        {
            assert_eq!(
                x.to_i64(),
                i64x4::from_array(x.to_array().map(|x| x as i64))
            );
        }
        for x in (0..100usize)
            .map(|i| {
                i64x4::from_array(core::array::from_fn(|lane| {
                    i.wrapping_mul(9).wrapping_add(lane) as i64
                }))
            })
            .flat_map(|x| [x, -x])
        {
            assert_eq!(
                x.to_i32(),
                i32x4::from_array(x.to_array().map(|x| x as i32))
            );
        }

        for x in (0..100usize)
            .map(|i| {
                i32x8::from_array(core::array::from_fn(|lane| {
                    i.wrapping_mul(9).wrapping_add(lane) as i32
                }))
            })
            .flat_map(|x| [x, -x])
        {
            assert_eq!(
                x.to_i64(),
                i64x8::from_array(x.to_array().map(|x| x as i64))
            );
        }
        for x in (0..100usize)
            .map(|i| {
                i64x8::from_array(core::array::from_fn(|lane| {
                    i.wrapping_mul(9).wrapping_add(lane) as i64
                }))
            })
            .flat_map(|x| [x, -x])
        {
            assert_eq!(
                x.to_i32(),
                i32x8::from_array(x.to_array().map(|x| x as i32))
            );
        }
    }
}
