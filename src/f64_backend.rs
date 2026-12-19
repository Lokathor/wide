#[cfg(not(feature = "std"))]
use bytemuck::cast;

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
                    #[cfg(feature = "std")]
                    return Self::from_array(core::array::from_fn(|i| {
                        a.to_array()[i].mul_add(b.to_array()[i], c.to_array()[i])
                    }));
                    #[cfg(not(feature = "std"))]
                    return Self::from_array(core::array::from_fn(|i| {
                        f64_software_mul_add(a.to_array()[i], b.to_array()[i], c.to_array()[i])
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

/// The vectorized algorithm from `fearless-simd` does not work in all cases,
/// and sometimes falls back to a scalar implementation.
///
/// Cannot use `f64::mul_add` because it is `std`-only. Cannot use `libm`
/// directly because we should not add mandatory dependencies.
#[cfg(not(feature = "std"))]
#[inline(never)]
fn f64_software_mul_add(x: f64, y: f64, z: f64) -> f64 {
    // Ported from the `libm` crate:
    // https://github.com/rust-lang/compiler-builtins/blob/main/libm/src/math/generic/fma.rs

    const F64_SIG_BITS: u32 = 52;
    const F64_EXP_BITS: u32 = u64::BITS - F64_SIG_BITS - 1;
    const F64_EXP_SAT: u32 = (1 << F64_EXP_BITS) - 1;
    const F64_EXP_BIAS: u32 = F64_EXP_SAT >> 1;
    const F64_SIG_MASK: u64 = (1 << F64_SIG_BITS) - 1;
    const F64_IMPLICIT_BIT: u64 = 1 << F64_SIG_BITS;
    const F64_MIN_POSITIVE_NORMAL: f64 = f64::from_bits(1 << F64_SIG_BITS);
    const F64_EXP_MAX: i32 = F64_EXP_BIAS as i32;
    const F64_EXP_MIN: i32 = -(F64_EXP_MAX - 1);

    #[inline]
    fn ex(x: f64) -> u32 {
        (x.to_bits() >> F64_SIG_BITS) as u32 & F64_EXP_SAT
    }

    #[inline]
    fn from_parts(negative: bool, exponent: u32, significand: u64) -> f64 {
        let sign = if negative { 1 } else { 0 };
        f64::from_bits(
            (sign << (u64::BITS - 1))
                | (((exponent & F64_EXP_SAT) as u64) << F64_SIG_BITS)
                | (significand & F64_SIG_MASK),
        )
    }

    #[inline]
    fn widen_mul(a: u64, b: u64) -> u128 {
        a as u128 * b as u128
    }

    fn scalbn(mut x: f64, mut n: i32) -> f64 {
        let zero = 0;

        // Bits including the implicit bit
        let sig_total_bits = F64_SIG_BITS + 1;

        // Maximum and minimum values when biased
        let exp_max = F64_EXP_MAX;
        let exp_min = F64_EXP_MIN;

        // 2 ^ Emax, maximum positive with null significand (0x1p1023 for f64)
        let f_exp_max = from_parts(false, F64_EXP_BIAS << 1, zero);

        // 2 ^ Emin, minimum positive normal with null significand (0x1p-1022 for f64)
        let f_exp_min = from_parts(false, 1, zero);

        // 2 ^ sig_total_bits, moltiplier to normalize subnormals (0x1p53 for f64)
        let f_pow_subnorm = from_parts(false, sig_total_bits + F64_EXP_BIAS, zero);

        /*
         * The goal is to multiply `x` by a scale factor that applies `n`. However, there are cases
         * where `2^n` is not representable by `f64` but the result should be, e.g. `x = 2^Emin` with
         * `n = -EMin + 2` (one out of range of 2^Emax). To get around this, reduce the magnitude of
         * the final scale operation by prescaling by the max/min power representable by `f64`.
         */

        if n > exp_max {
            // Worse case positive `n`: `x`  is the minimum subnormal value, the result is `f64::MAX`.
            // This can be reached by three scaling multiplications (two here and one final).
            debug_assert!(-exp_min + F64_SIG_BITS as i32 + exp_max <= exp_max * 3);

            x *= f_exp_max;
            n -= exp_max;
            if n > exp_max {
                x *= f_exp_max;
                n -= exp_max;
                if n > exp_max {
                    n = exp_max;
                }
            }
        } else if n < exp_min {
            // When scaling toward 0, the prescaling is limited to a value that does not allow `x` to
            // go subnormal. This avoids double rounding.
            if u64::BITS > 16 {
                // `mul` s.t. `!(x * mul).is_subnormal() ∀ x`
                let mul = f_exp_min * f_pow_subnorm;
                let add = -exp_min - sig_total_bits as i32;

                // Worse case negative `n`: `x`  is the maximum positive value, the result is `f64::MIN`.
                // This must be reachable by three scaling multiplications (two here and one final).
                debug_assert!(-exp_min + F64_SIG_BITS as i32 + exp_max <= add * 2 + -exp_min);

                x *= mul;
                n += add;

                if n < exp_min {
                    x *= mul;
                    n += add;

                    if n < exp_min {
                        n = exp_min;
                    }
                }
            } else {
                // `f16` is unique compared to other float types in that the difference between the
                // minimum exponent and the significand bits (`add = -exp_min - sig_total_bits`) is
                // small, only three. The above method depend on decrementing `n` by `add` two times;
                // for other float types this works out because `add` is a substantial fraction of
                // the exponent range. For `f16`, however, 3 is relatively small compared to the
                // exponent range (which is 39), so that requires ~10 prescale rounds rather than two.
                //
                // Work aroudn this by using a different algorithm that calculates the prescale
                // dynamically based on the maximum possible value. This adds more operations per round
                // since it needs to construct the scale, but works better in the general case.
                let add = -(n + sig_total_bits as i32).max(exp_min);
                let mul = from_parts(false, (F64_EXP_BIAS as i32 - add) as u32, zero);

                x *= mul;
                n += add;

                if n < exp_min {
                    let add = -(n + sig_total_bits as i32).max(exp_min);
                    let mul = from_parts(false, (F64_EXP_BIAS as i32 - add) as u32, zero);

                    x *= mul;
                    n += add;

                    if n < exp_min {
                        n = exp_min;
                    }
                }
            }
        }

        let scale = from_parts(false, (F64_EXP_BIAS as i32 + n) as u32, zero);
        x * scale
    }

    /// Representation of `f64` that has handled subnormals.
    #[derive(Clone, Copy, Debug)]
    struct Norm {
        /// Normalized significand with one guard bit, unsigned.
        m: u64,
        /// Exponent of the mantissa such that `m * 2^e = x`. Accounts for the shift in the mantissa
        /// and the guard bit; that is, 1.0 will normalize as `m = 1 << 53` and `e = -53`.
        e: i32,
        neg: bool,
    }

    impl Norm {
        /// Unbias the exponent and account for the mantissa's precision, including the guard bit.
        const EXP_UNBIAS: u32 = F64_EXP_BIAS + F64_SIG_BITS + 1;

        /// Values greater than this had a saturated exponent (infinity or NaN), OR were zero and we
        /// adjusted the exponent such that it exceeds this threashold.
        const ZERO_INF_NAN: u32 = F64_EXP_SAT - Self::EXP_UNBIAS;

        fn from_float(x: f64) -> Self {
            let mut ix = x.to_bits();
            let mut e = ex(x) as i32;
            let neg = x.is_sign_negative();
            if e == 0 {
                // Normalize subnormals by multiplication
                let scale_i = u64::BITS - 1;
                let scale_f = from_parts(false, scale_i + F64_EXP_BIAS, 0);
                let scaled = x * scale_f;
                ix = scaled.to_bits();
                e = ex(scaled) as i32;
                e = if e == 0 {
                    // If the exponent is still zero, the input was zero. Artifically set this value
                    // such that the final `e` will exceed `ZERO_INF_NAN`.
                    1 << F64_EXP_BITS
                } else {
                    // Otherwise, account for the scaling we just did.
                    e - scale_i as i32
                };
            }

            e -= Self::EXP_UNBIAS as i32;

            // Absolute  value, set the implicit bit, and shift to create a guard bit
            ix &= F64_SIG_MASK;
            ix |= F64_IMPLICIT_BIT;
            ix <<= 1;

            Self { m: ix, e, neg }
        }

        /// True if the value was zero, infinity, or NaN.
        fn is_zero_nan_inf(self) -> bool {
            self.e >= Self::ZERO_INF_NAN as i32
        }

        /// The only value we have
        fn is_zero(self) -> bool {
            // The only exponent that strictly exceeds this value is our sentinel value for zero.
            self.e > Self::ZERO_INF_NAN as i32
        }
    }

    let one = 1;
    let zero = 0;

    // Normalize such that the top of the mantissa is zero and we have a guard bit.
    let nx = Norm::from_float(x);
    let ny = Norm::from_float(y);
    let nz = Norm::from_float(z);

    if nx.is_zero_nan_inf() || ny.is_zero_nan_inf() {
        // Value will overflow, defer to non-fused operations.
        return x * y + z;
    }

    if nz.is_zero_nan_inf() {
        if nz.is_zero() {
            // Empty add component means we only need to multiply.
            return x * y;
        }
        // `z` is NaN or infinity, which sets the result.
        return z;
    }

    // multiply: r = x * y
    let zhi: u64;
    let zlo: u64;
    let (mut rlo, mut rhi) = {
        let r = widen_mul(nx.m, ny.m);

        #[cfg(target_endian = "little")]
        let [rlo, rhi] = cast::<u128, [u64; 2]>(r);
        #[cfg(target_endian = "big")]
        let [rhi, rlo] = cast::<u128, [u64; 2]>(r);

        (rlo, rhi)
    };

    // Exponent result of multiplication
    let mut e: i32 = nx.e + ny.e;
    // Needed shift to align `z` to the multiplication result
    let mut d: i32 = nz.e - e;
    let sbits = u64::BITS as i32;

    // Scale `z`. Shift `z <<= kz`, `r >>= kr`, so `kz+kr == d`, set `e = e+kr` (== ez-kz)
    if d > 0 {
        // The magnitude of `z` is larger than `x * y`
        if d < sbits {
            // Maximum shift of one `f64::BITS` means shifted `z` will fit into `2 * f64::BITS`. Shift
            // it into `(zhi, zlo)`. No exponent adjustment necessary.
            zlo = nz.m << d;
            zhi = nz.m >> (sbits - d);
        } else {
            // Shift larger than `sbits`, `z` only needs the top half `zhi`. Place it there (acts
            // as a shift by `sbits`).
            zlo = zero;
            zhi = nz.m;
            d -= sbits;

            // `z`'s exponent is large enough that it now needs to be taken into account.
            e = nz.e - sbits;

            if d == 0 {
                // Exactly `sbits`, nothing to do
            } else if d < sbits {
                // Remaining shift fits within `sbits`. Leave `z` in place, shift `x * y`
                rlo = (rhi << (sbits - d)) | (rlo >> d);
                // Set the sticky bit
                rlo |= u64::from((rlo << (sbits - d)) != zero);
                rhi = rhi >> d;
            } else {
                // `z`'s magnitude is enough that `x * y` is irrelevant. It was nonzero, so set
                // the sticky bit.
                rlo = one;
                rhi = zero;
            }
        }
    } else {
        // `z`'s magnitude once shifted fits entirely within `zlo`
        zhi = zero;
        d = -d;
        if d == 0 {
            // No shift needed
            zlo = nz.m;
        } else if d < sbits {
            // Shift s.t. `nz.m` fits into `zlo`
            let sticky = u64::from((nz.m << (sbits - d)) != zero);
            zlo = (nz.m >> d) | sticky;
        } else {
            // Would be entirely shifted out, only set the sticky bit
            zlo = one;
        }
    }

    /* addition */

    let mut neg = nx.neg ^ ny.neg;
    let samesign: bool = !neg ^ nz.neg;
    let mut rhi_nonzero = true;

    if samesign {
        // r += z
        rlo = rlo.wrapping_add(zlo);
        rhi += zhi + u64::from(rlo < zlo);
    } else {
        // r -= z
        let (res, borrow) = rlo.overflowing_sub(zlo);
        rlo = res;
        rhi = rhi.wrapping_sub(zhi.wrapping_add(u64::from(borrow)));
        if (rhi >> (u64::BITS - 1)) != zero {
            rlo = rlo.cast_signed().wrapping_neg().cast_unsigned();
            rhi = rhi.cast_signed().wrapping_neg().cast_unsigned() - u64::from(rlo != zero);
            neg = !neg;
        }
        rhi_nonzero = rhi != zero;
    }

    /* Construct result */

    // Shift result into `rhi`, left-aligned. Last bit is sticky
    if rhi_nonzero {
        // `d` > 0, need to shift both `rhi` and `rlo` into result
        e += sbits;
        d = rhi.leading_zeros() as i32 - 1;
        rhi = (rhi << d) | (rlo >> (sbits - d));
        // Update sticky
        rhi |= u64::from((rlo << d) != zero);
    } else if rlo != zero {
        // `rhi` is zero, `rlo` is the entire result and needs to be shifted
        d = rlo.leading_zeros() as i32 - 1;
        if d < 0 {
            // Shift and set sticky
            rhi = (rlo >> 1) | (rlo & one);
        } else {
            rhi = rlo << d;
        }
    } else {
        // exact +/- 0.0
        return x * y + z;
    }

    e -= d;

    // Use int->float conversion to populate the significand.
    // i is in [1 << (BITS - 2), (1 << (BITS - 1)) - 1]
    let mut i: i64 = rhi.cast_signed();

    if neg {
        i = -i;
    }

    // `|r|` is in `[0x1p62,0x1p63]` for `f64`
    let mut r: f64 = i as f64;

    /* Account for subnormal and rounding */

    // Unbiased exponent for the maximum value of `r`
    let max_pow = u64::BITS - 1 + F64_EXP_BIAS;

    if e < -(max_pow as i32 - 2) {
        // Result is subnormal before rounding
        if e == -(max_pow as i32 - 1) {
            let mut c = from_parts(false, max_pow, zero);
            if neg {
                c = -c;
            }

            if r == c {
                // Min normal after rounding,
                r = F64_MIN_POSITIVE_NORMAL.copysign(r);
                return r;
            }

            if (rhi << (F64_SIG_BITS + 1)) != zero {
                // Account for truncated bits. One bit will be lost in the `scalbn` call, add
                // another top bit to avoid double rounding if inexact.
                let iu: u64 = (rhi >> 1) | (rhi & one) | (one << (u64::BITS - 2));
                i = iu.cast_signed();

                if neg {
                    i = -i;
                }

                r = i as f64;

                // Remove the top bit
                r = 2.0 * r - c;
            }
        } else {
            // Only round once when scaled
            d = F64_EXP_BITS as i32 - 1;
            let sticky = u64::from(rhi << (u64::BITS as i32 - d) != zero);
            i = (((rhi >> d) | sticky) << d).cast_signed();

            if neg {
                i = -i;
            }

            r = i as f64;
        }
    }

    // Use our exponent to scale the final value.
    scalbn(r, e)
}
