use crate::{f64x2, f64x4, f64x8, i64x2, i64x4, i64x8};

macro_rules! n {
    ($f64xN:ident, $i64xN:ident) => {
        impl $f64xN {
            #[inline]
            #[allow(dead_code)]
            pub(crate) fn software_mul_add(a: Self, b: Self, c: Self) -> Self {
                // Ported from the `fearless-simd` crate:
                // https://github.com/linebender/fearless_simd/blob/main/fearless_simd/src/math.rs

                // Graillat and Muller's Algorithm 9 computes an FMA from a Dekker product
                // and their correctly rounded addition of a double-word and an FP number:
                // https://perso.lip6.fr/Stef.Graillat/papers/NM-2025.pdf
                // https://doi.org/10.1007/s00211-025-01487-2
                //
                // Their proof assumes an unbounded exponent range. Restrict the packed path
                // to a conservative range where no nonzero intermediate can underflow or
                // overflow, and use scalar FMA for complete IEEE binary64 range coverage.
                //
                // The vectorized path is taken for values between 2^-400 and 2^400,
                // values outside that range are routed to the scalar fallback.

                // 2^-400 and 2^400 have biased exponents 623 and 1423. Inclusive
                // comparisons are expressed using strict signed qword comparisons;
                // absolute-value binary64 bits are always nonnegative as i64 values.
                let lower = f64::from_bits(623_u64 << 52); // 2^-400
                let upper = f64::from_bits((1423_u64 << 52) + 1); // Next float above 2^400
                let a_abs = a.abs();
                let b_abs = b.abs();
                let c_abs = c.abs();
                let a_safe = a_abs.simd_ge(lower) & a_abs.simd_le(upper);
                let b_safe = b_abs.simd_ge(lower) & b_abs.simd_le(upper);
                let c_safe = (c_abs.simd_ge(lower) & c_abs.simd_le(upper)) | c_abs.simd_eq(0.0);
                // Scalarize both lanes if either one is outside the proven exponent-safe range.
                // This branch must precede the packed arithmetic so unsafe inactive lanes cannot
                // overflow or underflow inside the error-free transforms.
                if !(a_safe & b_safe & c_safe).all() {
                    return Self::from_array(core::array::from_fn(|i| {
                        a.to_array()[i].mul_add(b.to_array()[i], c.to_array()[i])
                    }));
                }

                // Split each normal multiplicand into nonoverlapping high and low parts.
                // Adding half of the discarded range before clearing 27 significand bits
                // gives the high part at most 26 significant bits and leaves the low part
                // at most 27. The addition operates on sign-magnitude binary64 encodings,
                // so it rounds the magnitude in the same direction for either sign. The
                // exponent guard above prevents the integer addition from wrapping.
                let split_rounding_bit = $i64xN::splat(1 << 26);
                let split_high_mask = $i64xN::splat(!((1 << 27) - 1));
                let a_high = Self::from_bits(
                    ((a.to_bits().cast_signed() + split_rounding_bit) & split_high_mask)
                        .cast_unsigned(),
                );
                let a_low = a - a_high;
                let b_high = Self::from_bits(
                    ((b.to_bits().cast_signed() + split_rounding_bit) & split_high_mask)
                        .cast_unsigned(),
                );
                let b_low = b - b_high;

                // Dekker product: product_high + product_low is exactly a * b.
                let product_high = a * b;
                let product_error_1 = a_high * b_high - product_high;
                let product_error_2 = product_error_1 + a_high * b_low;
                let product_error_3 = product_error_2 + a_low * b_high;
                let product_low = product_error_3 + a_low * b_low;

                // Magnitude-sort each addition so Fast2Sum can replace TwoSum.
                // This trades packed compares and blends for a shorter floating-point
                // dependency chain, as suggested by Graillat and Muller.
                let sum_high = product_high + c;
                let product_high_larger = c_abs.simd_lt(product_high.abs());
                let sum_large = product_high_larger.select(product_high, c);
                let sum_small = product_high_larger.select(c, product_high);
                let sum_low = sum_small - (sum_high - sum_large);

                // Only the rounded sum of product_low and sum_low is needed on the
                // overwhelmingly common path. Its exact residual matters only when
                // v_high has one of the two significand shapes that can require the
                // Graillat-Muller correction, so defer that second Fast2Sum until then.
                let v_high = product_low + sum_low;
                let v_high_bits = v_high.to_bits();
                let special_fraction = (v_high_bits & 0x0007_ffff_ffff_ffff).simd_eq(0);

                // Zero has the same fraction shape but cannot need correction.
                // Exclude both signs of zero to avoid unnecessary work for exact arithmetic.
                if (special_fraction & !v_high.simd_eq(0.0).to_bits()).any() {
                    // Fast2Sum(product_low, sum_low), after the same magnitude sort.
                    let product_low_larger = sum_low.abs().simd_lt(product_low.abs());
                    let v_large = product_low_larger.select(product_low, sum_low);
                    let v_small = product_low_larger.select(sum_low, product_low);
                    let v_low = v_small - (v_high - v_large);
                    // The default sum is correctly rounded except when v_low is nonzero and
                    // |v_high| is 2^k or 3 * 2^k. Under the exponent guard, every nonzero
                    // product or residual is a multiple of at least 2^-904, so v_low != 0
                    // implies that v_high is finite, normal, and nonzero. The two relevant
                    // significand shapes therefore differ only in their top fraction bit.
                    let special = special_fraction & !v_low.simd_eq(0.0).to_bits();
                    let different_sign = ((v_high_bits ^ v_low.to_bits()) >> 63u32).simd_eq(1);
                    let factor = Self::from_bits(different_sign)
                        .select(Self::splat(7.0 / 8.0), Self::splat(9.0 / 8.0));
                    sum_high + special.select(factor * v_high, v_high)
                } else {
                    sum_high + v_high
                }
            }
        }
    };
}
n!(f64x2, i64x2);
n!(f64x4, i64x4);
n!(f64x8, i64x8);
