use crate::{f32x4, f32x8, f64x4, f64x8};

macro_rules! n_where_f64_is_supported {
    ($f32xN:ident, $f64xN:ident) => {
        impl $f32xN {
            #[inline]
            #[allow(dead_code)]
            pub(crate) fn software_mul_add(a: Self, b: Self, c: Self) -> Self {
                // Ported from the `fearless-simd` crate:
                // https://github.com/linebender/fearless_simd/blob/main/fearless_simd/src/math.rs

                let (a_low, a_high) = a.widen();
                let (b_low, b_high) = b.widen();
                let (c_low, c_high) = c.widen();

                // Every finite f32 product is exactly representable as f64. Every exact finite
                // product-plus-add is a multiple of 2^-298 with magnitude below 2^256, so none of
                // these operations underflow or overflow in f64. Usually the f64 sum can be
                // narrowed directly. For a normal f32 result, the only possible double-rounding
                // error is when that sum is exactly halfway between two adjacent f32 values. This
                // also recognizes the f32 finite/infinity overflow threshold.
                let product_low = a_low * b_low;
                let product_high = a_high * b_high;
                let mut sum_low = product_low + c_low;
                let mut sum_high = product_high + c_high;

                const MIDPOINT_FRACTION_MASK: i64 = 0x1fff_ffff;
                const MIDPOINT_FRACTION: i64 = 0x1000_0000;
                let midpoint_low = (sum_low.bitcast::<i64x2<_>>() & MIDPOINT_FRACTION_MASK)
                    .simd_eq(MIDPOINT_FRACTION);
                let midpoint_high = (sum_high.bitcast::<i64x2<_>>() & MIDPOINT_FRACTION_MASK)
                    .simd_eq(MIDPOINT_FRACTION);
                // Subnormal f32 values have fewer than 24 significant bits, so their midpoint
                // position within the f64 significand varies with the result's exponent. Use a
                // provisional narrowing to identify every result whose rounding interval touches
                // the subnormal range, including zero and the smallest normal value. Those rare
                // lanes take the general round-to-odd path below.
                let mut provisional = sum_low.narrow(sum_high);
                let abs_provisional_bits = provisional.bitcast::<i32x4<_>>() & 0x7fff_ffff;
                let at_most_min_normal = abs_provisional_bits.simd_lt(0x0080_0001);
                let (subnormal_low, subnormal_high) = at_most_min_normal.widen();
                let round_to_odd_low = midpoint_low | subnormal_low;
                let round_to_odd_high = midpoint_high | subnormal_high;
                let any_round_to_odd = (round_to_odd_low | round_to_odd_high).any_true();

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
                    let virtual_low = sum_low - product_low;
                    let error_low = (product_low - (sum_low - virtual_low)) + (c_low - virtual_low);
                    let virtual_high = sum_high - product_high;
                    let error_high =
                        (product_high - (sum_high - virtual_high)) + (c_high - virtual_high);

                    let sum_low_bits = sum_low.bitcast::<i64x2<_>>();
                    let even_low = (sum_low_bits & 1).simd_eq(0);
                    // Negate the sign bit and set the low bit: -1 if signs differ, +1 otherwise.
                    let sign_low = ((sum_low_bits ^ error_low.bitcast::<i64x2<_>>())
                        .bitcast::<u64x2<_>>()
                        >> 63)
                        .bitcast::<i64x2<_>>();
                    let direction_low = (i64x2::<_>::splat(simd, 0) - sign_low) | 1;
                    sum_low = (round_to_odd_low & even_low & !error_low.simd_eq(0.0)).select(
                        (sum_low_bits + direction_low).bitcast::<f64x2<_>>(),
                        sum_low,
                    );

                    let sum_high_bits = sum_high.bitcast::<i64x2<_>>();
                    let even_high = (sum_high_bits & 1).simd_eq(0);
                    let sign_high = ((sum_high_bits ^ error_high.bitcast::<i64x2<_>>())
                        .bitcast::<u64x2<_>>()
                        >> 63)
                        .bitcast::<i64x2<_>>();
                    let direction_high = (i64x2::<_>::splat(simd, 0) - sign_high) | 1;
                    sum_high = (round_to_odd_high & even_high & !error_high.simd_eq(0.0)).select(
                        (sum_high_bits + direction_high).bitcast::<f64x2<_>>(),
                        sum_high,
                    );

                    provisional = sum_low.narrow(sum_high);
                }

                provisional
            }
        }
    };
}
n_where_f64_is_supported!(f32x4, f64x4);
n_where_f64_is_supported!(f32x8, f64x8);
