use core::iter::once;

use libm::Libm;
use wide::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, i32x4, i32x8, i32x16};

use crate::utils::{
    assert, assert_bit_eq, assert_eq, assert_float_eq, float_eq, for_simd_types, fuzz_iter,
};

#[test]
fn test_reduce_add() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            // Testing special exponents would require more complex logic, and
            // would be unlikely to catch any bugs in `reduce_add`.
            let value = value.map(|x| x % 1e3 + 0.1);

            let expected = value.into_iter().sum::<T>();
            let actual = Simd::from_array(value).reduce_add();

            let max_magnitude = value
                .into_iter()
                .chain(once(expected))
                .map(T::abs)
                .max_by(T::total_cmp)
                .unwrap_or(0.0);
            assert_float_eq!(
                actual,
                expected,
                max_abs_diff = max_magnitude * 1e-5 + 1e-5,
                dbg!(value)
            );
        }
    });
}

#[test]
fn test_reduce_mul() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            // Testing special exponents would require more complex logic, and
            // would be unlikely to catch any bugs in `reduce_mul`.
            let value = value.map(|x| x % 1e3 + 0.1);

            let expected = value.into_iter().product::<T>();
            let actual = Simd::from_array(value).reduce_mul();

            assert_float_eq!(
                actual,
                expected,
                max_abs_diff = expected.abs() * 1e-3 + 1e-5,
                dbg!(value)
            );
        }
    });
}

#[test]
fn test_abs() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::abs));
            let actual = Simd::from_array(value).abs();

            assert_bit_eq!(expected, actual, dbg!(value));
        }
    });
}

#[test]
fn test_signum() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::signum));
            let actual = Simd::from_array(value).signum();

            assert_float_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_floor() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::floor));
            let actual = Simd::from_array(value).floor();

            assert_float_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_ceil() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::ceil));
            let actual = Simd::from_array(value).ceil();

            // TODO(bug): `f64x2::ceil` returns `0.0` instead of `-0.0` for
            // inputs in the range `-1.0..0.0` when `std` is disabled.
            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value));
        }
    });
}

#[test]
fn test_fast_max() {
    for_simd_types!(|T: Float, N| {
        for [value, other] in fuzz_iter::<[Simd; 2]>() {
            let expected = value.max(other);
            let actual = value.fast_max(other);

            assert!(
                (actual.simd_eq(expected) | (actual.is_nan() & (value.is_nan() | other.is_nan())))
                    .all(),
                dbg!(actual, expected, value, other)
            );
        }
    });
}

#[test]
fn test_max() {
    for_simd_types!(|T: Float, N| {
        for [value, other] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| value[i].max(other[i])));
            let actual = Simd::from_array(value).max(Simd::from_array(other));

            // TODO(bug): On NEON, `min` and `max` handle NaNs incorrectly
            #[cfg(target_arch = "aarch64")]
            assert!(
                (actual.simd_eq(expected)
                    | (actual.is_nan()
                        & (Simd::from_array(value).is_nan() | Simd::from_array(other).is_nan())))
                .all(),
                dbg!(actual, expected, value, other)
            );

            #[cfg(not(target_arch = "aarch64"))]
            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value, other));
        }
    });
}

#[test]
fn test_fast_min() {
    for_simd_types!(|T: Float, N| {
        for [value, other] in fuzz_iter::<[Simd; 2]>() {
            let expected = value.min(other);
            let actual = value.fast_min(other);

            assert!(
                (actual.simd_eq(expected) | (actual.is_nan() & (value.is_nan() | other.is_nan())))
                    .all(),
                dbg!(actual, expected, value, other)
            );
        }
    });
}

#[test]
fn test_min() {
    for_simd_types!(|T: Float, N| {
        for [value, other] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| value[i].min(other[i])));
            let actual = Simd::from_array(value).min(Simd::from_array(other));

            // TODO(bug): On NEON, `min` and `max` handle NaNs incorrectly
            #[cfg(target_arch = "aarch64")]
            assert!(
                (actual.simd_eq(expected)
                    | (actual.is_nan()
                        & (Simd::from_array(value).is_nan() | Simd::from_array(other).is_nan())))
                .all(),
                dbg!(actual, expected, value, other)
            );

            #[cfg(not(target_arch = "aarch64"))]
            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value, other));
        }
    });
}

#[test]
fn test_clamp() {
    for_simd_types!(|T: Float, N| {
        for [value, min, max] in fuzz_iter::<[[T; N]; 3]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if value[i].is_nan() || min[i].is_nan() || max[i].is_nan() {
                    T::NAN
                } else if min[i] > max[i] {
                    min[i]
                } else {
                    value[i].clamp(min[i], max[i])
                }
            }));
            let actual =
                Simd::from_array(value).clamp(Simd::from_array(min), Simd::from_array(max));

            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value, min, max));
        }
    });
}

#[test]
fn test_fast_clamp() {
    for_simd_types!(|T: Float, N| {
        for [value, mut min, mut max] in fuzz_iter::<[[T; N]; 3]>() {
            for i in 0..N {
                if min[i].is_nan() {
                    min[i] = 0.0;
                }
                if max[i].is_nan() {
                    max[i] = 0.0;
                }
            }

            let expected = Simd::from_array(std::array::from_fn(|i| {
                if value[i].is_nan() {
                    T::NAN
                } else if min[i] > max[i] {
                    min[i]
                } else {
                    value[i].clamp(min[i], max[i])
                }
            }));
            let actual =
                Simd::from_array(value).fast_clamp(Simd::from_array(min), Simd::from_array(max));

            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value, min, max));
        }
    });
}

#[test]
fn test_reduce_max() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let actual = Simd::from_array(value).reduce_max();
            let expected = value.into_iter().reduce(T::max).unwrap();

            // TODO(bug): On NEON, `reduce_max` and `reduce_min` handle NaNs
            // incorrectly
            #[cfg(target_arch = "aarch64")]
            assert!(
                actual == expected
                    || value.into_iter().any(T::is_nan)
                        && (value.contains(&actual) || actual.is_nan()),
                dbg!(actual, expected, value)
            );

            #[cfg(not(target_arch = "aarch64"))]
            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value));
        }
    });
}

#[test]
fn test_fast_reduce_max() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let actual = Simd::from_array(value).fast_reduce_max();
            let expected = value.into_iter().reduce(T::max).unwrap();

            assert!(
                actual == expected
                    || value.into_iter().any(T::is_nan)
                        && (value.contains(&actual) || actual.is_nan()),
                dbg!(actual, expected, value)
            );
        }
    });
}

#[test]
fn test_reduce_min() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let actual = Simd::from_array(value).reduce_min();
            let expected = value.into_iter().reduce(T::min).unwrap();

            // TODO(bug): On NEON, `reduce_max` and `reduce_min` handle NaNs
            // incorrectly
            #[cfg(target_arch = "aarch64")]
            assert!(
                actual == expected
                    || value.into_iter().any(T::is_nan)
                        && (value.contains(&actual) || actual.is_nan()),
                dbg!(actual, expected, value)
            );

            #[cfg(not(target_arch = "aarch64"))]
            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value));
        }
    });
}

#[test]
fn test_fast_reduce_min() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let actual = Simd::from_array(value).fast_reduce_min();
            let expected = value.into_iter().reduce(T::min).unwrap();

            assert!(
                actual == expected
                    || value.into_iter().any(T::is_nan)
                        && (value.contains(&actual) || actual.is_nan()),
                dbg!(actual, expected, value)
            );
        }
    });
}

#[test]
fn test_midpoint() {
    for_simd_types!(|T: Float, N| {
        for [a, b] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| a[i].midpoint(b[i])));
            let actual = Simd::from_array(a).midpoint(Simd::from_array(b));

            assert_float_eq!(actual, expected, dbg!(a, b));
        }
    });
}

#[test]
fn test_is_nan() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected =
                Simd::from_array(value.map(|x| if x.is_nan() { T::from_bits(!0) } else { 0.0 }));
            let actual = Simd::from_array(value).is_nan();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_is_finite() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected =
                Simd::from_array(value.map(|x| if x.is_finite() { T::from_bits(!0) } else { 0.0 }));
            let actual = Simd::from_array(value).is_finite();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_is_infinite() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(|x| {
                if x.is_infinite() {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(value).is_infinite();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_is_subnormal() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(|x| {
                if x.is_subnormal() {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(value).is_subnormal();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_is_normal() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected =
                Simd::from_array(value.map(|x| if x.is_normal() { T::from_bits(!0) } else { 0.0 }));
            let actual = Simd::from_array(value).is_normal();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_round() {
    for_simd_types!(|T: Float, N| {
        let two_pow_mantissa = (1u64 << (T::MANTISSA_DIGITS - 1)) as T;
        let values = [
            0.5,
            T::next_down(0.5),
            -0.5,
            -T::next_down(0.5),
            1.5,
            2.5,
            -2.5,
            two_pow_mantissa.next_down(),
            two_pow_mantissa,
            two_pow_mantissa + 1.0,
            -two_pow_mantissa,
            T::MAX,
            T::MIN,
            T::INFINITY,
            T::NEG_INFINITY,
            T::NAN,
            -T::NAN,
            0.0,
            -0.0,
            T::MIN_POSITIVE,
            -T::MIN_POSITIVE,
            T::from_bits(1),
            -T::from_bits(1),
        ];
        let ring: Vec<T> = values
            .into_iter()
            .cycle()
            .take(values.len() + N - 1)
            .collect();
        let edge_cases = ring.windows(N).map(|w| w.try_into().unwrap());

        for value in edge_cases.chain(fuzz_iter::<[T; N]>()) {
            let expected = Simd::from_array(value.map(T::round));
            let actual = Simd::from_array(value).round();

            assert_float_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_round_ties_even() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::round_ties_even));
            let actual = Simd::from_array(value).round_ties_even();

            // TODO(bug): `round_ties_even` sometimes returns the wrong zero
            // sign on x86
            assert_float_eq!(actual, expected, 0.0 = -0.0, dbg!(value));
        }
    });
}

#[test]
fn test_fast_round_int() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<Simd>() {
            let expected = value.round_int();
            let actual = value.fast_round_int();

            assert!(
                (actual.simd_eq(expected)
                    | (value.is_nan()
                        | value.simd_le(Signed::MIN as T)
                        | value.simd_ge(Signed::MAX as T))
                    .to_bits()
                    .cast_signed())
                .all(),
                dbg!(actual, expected, value)
            );
        }
    });
}

#[test]
fn test_round_int() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            // TODO:  Currently `round` actually behaves like `round_ties_even`.
            // Decide the correct behavior then add documentation.
            let expected_1 = SimdSigned::from_array(
                value.map(|x| x.round().clamp(Signed::MIN as T, Signed::MAX as T) as Signed),
            );
            let expected_2 = SimdSigned::from_array(value.map(|x| {
                x.round_ties_even()
                    .clamp(Signed::MIN as T, Signed::MAX as T) as Signed
            }));
            let actual = Simd::from_array(value).round_int();

            assert!(
                (actual.simd_eq(expected_1) | actual.simd_eq(expected_2)).all(),
                dbg!(expected_1, expected_2, actual, value)
            );
        }
    });
}

#[test]
fn test_trunc() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::trunc));
            let actual = Simd::from_array(value).trunc();

            assert_float_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_fast_trunc_int() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<Simd>() {
            let expected = value.trunc_int();
            let actual = value.fast_trunc_int();

            assert!(
                (actual.simd_eq(expected)
                    | (value.is_nan()
                        | value.simd_le(Signed::MIN as T)
                        | value.simd_ge(Signed::MAX as T))
                    .to_bits()
                    .cast_signed())
                .all(),
                dbg!(actual, expected, value)
            );
        }
    });
}

#[test]
fn test_trunc_int() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = SimdSigned::from_array(
                value.map(|x| x.trunc().clamp(Signed::MIN as T, Signed::MAX as T) as Signed),
            );
            let actual = Simd::from_array(value).trunc_int();

            assert_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_fract() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::fract));
            let actual = Simd::from_array(value).fract();

            assert_float_eq!(actual, expected, dbg!(value));
        }
    });
}

// Currently, `libm` FMA implementations sometimes return the wrong result, so
// when `T::mul_add` uses `libm` as a fallback, the reference of this test is
// incorrect. Out of the CI targets, this only happens in WASM. Disabling the
// test is relatively safe, because the `wide` software FMA implementations do
// not have any target-specific code.
#[cfg(not(target_family = "wasm"))]
#[test]
fn test_mul_add_precise() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[[T; N]; 3]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| value[i].mul_add(a[i], b[i])));
            let actual =
                Simd::from_array(value).mul_add_precise(Simd::from_array(a), Simd::from_array(b));

            assert_float_eq!(actual, expected, dbg!(value, a, b));
        }
    });
}

#[test]
fn test_mul_add() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[[T; N]; 3]>() {
            let expected_unfused = std::array::from_fn::<T, N, _>(|i| value[i] * a[i] + b[i]);
            let expected_fused = std::array::from_fn::<T, N, _>(|i| value[i].mul_add(a[i], b[i]));
            let actual = Simd::from_array(value)
                .mul_add(Simd::from_array(a), Simd::from_array(b))
                .to_array();

            // On wasm, `f64::mul_add` calls the target's libm `fma`, which
            // returns `+0.0` where a correct fused multiply-add (like the
            // relaxed-simd one) returns `-0.0`: a negative product that
            // underflows, plus `+0.0`. So the sign of zero can't be compared
            // there; everywhere else it is compared exactly.
            let eq = |x: T, y: T| {
                if cfg!(target_family = "wasm") {
                    float_eq!(x, y, 0.0 = -0.0)
                } else {
                    float_eq!(x, y)
                }
            };
            assert!(
                (0..N).all(|i| eq(actual[i], expected_unfused[i]) || eq(actual[i], expected_fused[i])),
                dbg!(value, a, b, expected_unfused, expected_fused, actual)
            );

            #[cfg(any(
                all(
                    target_feature = "fma",
                    any(target_arch = "x86", target_arch = "x86_64"),
                ),
                all(target_feature = "neon", target_arch = "aarch64"),
            ))]
            assert_float_eq!(actual, expected_fused, dbg!(value, a, b));
        }
    });
}

#[test]
fn test_mul_neg_add_precise() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[Simd; 3]>() {
            let expected = value.mul_add_precise(-a, b);
            let actual = value.mul_neg_add_precise(a, b);

            assert_float_eq!(actual, expected, dbg!(value, a, b));
        }
    });
}

#[test]
fn test_mul_neg_add() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[Simd; 3]>() {
            assert_float_eq!(
                value.mul_neg_add(a, b),
                value.mul_add(-a, b),
                dbg!(value, a, b)
            );
        }
    });
}

#[test]
fn test_mul_sub_precise() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[Simd; 3]>() {
            let expected = value.mul_add_precise(a, -b);
            let actual = value.mul_sub_precise(a, b);

            assert_float_eq!(actual, expected, dbg!(value, a, b));
        }
    });
}

#[test]
fn test_mul_sub() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[Simd; 3]>() {
            assert_float_eq!(value.mul_sub(a, b), value.mul_add(a, -b), dbg!(value, a, b));
        }
    });
}

#[test]
fn test_mul_neg_sub_precise() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[Simd; 3]>() {
            let expected = value.mul_add_precise(-a, -b);
            let actual = value.mul_neg_sub_precise(a, b);

            assert_float_eq!(actual, expected, dbg!(value, a, b));
        }
    });
}

#[test]
fn test_mul_neg_sub() {
    for_simd_types!(|T: Float, N| {
        for [value, a, b] in fuzz_iter::<[Simd; 3]>() {
            // TODO(bug): On NEON, `mul_neg_sub` computes `-self.mul_add(a, b)`
            // rather than `self.mul_add(-a, -b)`, in order to save a negate
            // operation. This works almost perfectly, but sometimes returns the
            // wrong sign of `0.0`, which is technically incorrect.
            //
            // To fix this, another negate operation must be added, which may or
            // may not be worth it. It would be best to benchmark `mul_neg_sub`
            // in order to understand if the performance regression is
            // noticable.
            #[cfg(target_arch = "aarch64")]
            assert_float_eq!(
                value.mul_neg_sub(a, b),
                value.mul_add(-a, -b),
                0.0 = -0.0,
                dbg!(value, a, b)
            );

            #[cfg(not(target_arch = "aarch64"))]
            assert_float_eq!(
                value.mul_neg_sub(a, b),
                value.mul_add(-a, -b),
                dbg!(value, a, b)
            );
        }
    });
}

#[test]
fn test_div_euclid() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i].div_euclid(right[i])));
            let actual = Simd::from_array(left).div_euclid(Simd::from_array(right));

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_rem_euclid() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i].rem_euclid(right[i])));
            let actual = Simd::from_array(left).rem_euclid(Simd::from_array(right));

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_flipsign() {
    for_simd_types!(|T: Float, N| {
        for [value, sign] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if sign[i].is_sign_negative() {
                    -value[i]
                } else {
                    value[i]
                }
            }));
            let actual = Simd::from_array(value).flipsign(Simd::from_array(sign));

            assert_bit_eq!(actual, expected);
        }
    });
}

#[test]
fn test_copysign() {
    for_simd_types!(|T: Float, N| {
        for [value, sign] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if sign[i].is_sign_negative() {
                    -value[i].abs()
                } else {
                    value[i].abs()
                }
            }));
            let actual = Simd::from_array(value).copysign(Simd::from_array(sign));

            assert_bit_eq!(actual, expected);
        }
    });
}

// Note: The tests for `asin` and `acos` rely on `asin_acos`, so this test must
// not rely on neither.
#[test]
fn test_asin_acos() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = (
                Simd::from_array(value.map(Libm::<T>::asin)),
                Simd::from_array(value.map(Libm::<T>::acos)),
            );
            let actual = Simd::from_array(value).asin_acos();

            assert_float_eq!(actual, expected, max_ulp_diff = 2, dbg!(value));
        }
    });
}

#[test]
fn test_asin() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<Simd>() {
            let expected = value.asin_acos().0;
            let actual = value.asin();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_acos() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<Simd>() {
            let expected = value.asin_acos().1;
            let actual = value.acos();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_atan() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::atan));
            let actual = Simd::from_array(value).atan();

            assert_float_eq!(
                actual,
                expected,
                max_ulp_diff = match Unsigned::BITS {
                    32 => 3,
                    64 => 2,
                    _ => unimplemented!(),
                },
                dbg!(value)
            );
        }
    });
}

#[test]
fn test_atan2() {
    for_simd_types!(|T: Float, N| {
        for [value, other] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                Libm::<T>::atan2(value[i], other[i])
            }));
            let actual = Simd::from_array(value).atan2(Simd::from_array(other));

            assert_float_eq!(actual, expected, max_ulp_diff = 3, dbg!(value));
        }
    });
}

// Note: The tests for `sin` and `cos` rely on `sin_cos`, so this test must not
// rely on neither.
#[test]
fn test_sin_cos() {
    for_simd_types!(|T: Float, N| {
        let max_value = match Unsigned::BITS {
            32 => 1e4,
            64 => 1e8,
            _ => unimplemented!(),
        };

        for value in fuzz_iter::<[T; N]>() {
            // TODO(precision): `sin_cos` is inaccurate for large exponents. Not
            // sure if this is acceptable or not.
            let value = value.map(|mut value| {
                if value.is_finite() {
                    while value.abs() > max_value {
                        value /= max_value;
                    }
                }
                value
            });

            let expected = (value.map(Libm::<T>::sin), value.map(Libm::<T>::cos));
            let actual = Simd::from_array(value).sin_cos();

            for ((expected, actual), value) in [
                (expected.0, actual.0.to_array()),
                (expected.1, actual.1.to_array()),
            ]
            .into_iter()
            .flat_map(|(expected, actual)| expected.into_iter().zip(actual).zip(value))
            {
                assert_float_eq!(
                    actual,
                    expected,
                    max_ulp_diff = match Unsigned::BITS {
                        // TODO(precision): For large exponents, results of
                        // `f32xN::sin_cos` that are near zero get particularly
                        // imprecise. Not sure if this is acceptable or not.
                        32 =>
                            if expected.abs() > 0.0 && expected.abs() < 1e-4 {
                                100
                            } else if expected.abs() > 0.0 && expected.abs() < 1e-2 {
                                10
                            } else {
                                2
                            },
                        64 => 2,
                        _ => unimplemented!(),
                    },
                    dbg!(value)
                );
            }
        }

        // Test that even for large exponents, the result is in the range
        // `-1.0..=1.0`.
        for value in fuzz_iter::<Simd>() {
            let value = value & value.is_finite();

            // TODO(bug): For large exponents, `sin_cos` returns values outside
            // the range `-1.0..=1.0`. For example, `f32x4::sin_cos(42699336.0)`
            // returned `(-1.3708444, -0.3932228)`.
            let value = match Unsigned::BITS {
                32 => value % 1e6,
                64 => value % 1e12,
                _ => unimplemented!(),
            };

            let result = value.sin_cos();

            assert!(
                (result.0.abs().simd_le(Simd::ONE) & result.1.abs().simd_le(Simd::ONE)).all(),
                dbg!(value, result)
            );
        }
    });
}

#[test]
fn test_sin() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<Simd>() {
            let expected = value.sin_cos().0;
            let actual = value.sin();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_cos() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<Simd>() {
            let expected = value.sin_cos().1;
            let actual = value.cos();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_tan() {
    for_simd_types!(|T: Float, N| {
        let max_value = match Unsigned::BITS {
            32 => 1e4,
            64 => 1e8,
            _ => unimplemented!(),
        };

        for value in fuzz_iter::<[T; N]>() {
            // TODO(precision): `sin_cos`, and `tan` too as a result, is
            // inaccurate for large exponents. Not sure if this is acceptable or
            // not.
            let value = value.map(|mut value| {
                if value.is_finite() {
                    while value.abs() > max_value {
                        value /= max_value;
                    }
                }
                value
            });

            let expected = value.map(Libm::<T>::tan);
            let actual = Simd::from_array(value).tan().to_array();

            for ((expected, actual), value) in expected.into_iter().zip(actual).zip(value) {
                assert_float_eq!(
                    actual,
                    expected,
                    max_ulp_diff = match Unsigned::BITS {
                        // TODO(precision) For larger exponents, `f32xN::tan` is
                        // especially imprecise for values approaching either
                        // zero or infinity. Not sure if this is acceptable or
                        // not.
                        32 =>
                            if expected.abs() > 1e4
                                || (expected.abs() > 0.0 && expected.abs() < 1e-4)
                            {
                                100
                            } else {
                                4
                            },
                        64 => 3,
                        _ => unimplemented!(),
                    },
                    dbg!(value)
                );
            }
        }
    });
}

#[test]
fn test_to_degrees() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::to_degrees));
            let actual = Simd::from_array(value).to_degrees();

            assert_float_eq!(actual, expected, max_ulp_diff = 2, dbg!(value));
        }
    });
}

#[test]
fn test_to_radians() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::to_radians));
            let actual = Simd::from_array(value).to_radians();

            assert_float_eq!(actual, expected, max_ulp_diff = 2, dbg!(value));
        }
    });
}

#[test]
fn test_recip() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            // Test against a precise reciprocal, `1.0 / x`, rather than against
            // an approximate result, `x.recip()`.
            let expected = value.map(|x| 1.0 / x);
            let actual = Simd::from_array(value).recip().to_array();

            for ((actual, expected), value) in actual.into_iter().zip(expected).zip(value) {
                assert!(
                    actual.is_sign_negative() == expected.is_sign_negative()
                        && (float_eq!(
                            actual,
                            expected,
                            max_abs_diff = expected.abs() * 1e-3 + 1e-30
                        ) || (actual.is_infinite() && value.is_subnormal())),
                    dbg!(actual, expected, value)
                );
            }
        }
    });
}

#[test]
fn test_recip_sqrt() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            // Test against a precise reciprocal, `1.0 / x`, rather than against
            // an approximate result, `x.recip()`.
            let expected = value.map(|x| 1.0 / x.sqrt());
            let actual = Simd::from_array(value).recip_sqrt().to_array();

            for ((actual, expected), value) in actual.into_iter().zip(expected).zip(value) {
                assert!(
                    (actual.is_sign_negative() == expected.is_sign_negative() || expected.is_nan())
                        && (float_eq!(
                            actual,
                            expected,
                            max_abs_diff = expected.abs() * 1e-3 + 1e-30
                        ) || (actual.is_infinite() && value.is_subnormal())),
                    dbg!(actual, expected, value)
                );
            }
        }
    });
}

#[test]
fn test_sqrt() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = value.map(T::sqrt);
            let actual = Simd::from_array(value).sqrt().to_array();

            for ((expected, actual), value) in expected.into_iter().zip(actual).zip(value) {
                // TODO(bug): `software_sqrt` returns an imprecise result for
                // extremely low `f64` ranges. This should be fixed, because `sqrt`
                // is meant to be platform-deterministic and always return the
                // precise result.
                if Unsigned::BITS == 64
                    && !cfg!(any(
                        target_feature = "sse2",
                        target_arch = "aarch64",
                        target_feature = "simd128"
                    ))
                    && expected.abs() < 1e-100
                    && actual.abs() < 1e-100
                    && expected.is_sign_negative() == actual.is_sign_negative()
                {
                    continue;
                }

                assert_float_eq!(actual, expected, dbg!(value));
            }
        }
    });
}

#[test]
fn test_exp() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::exp));
            let actual = Simd::from_array(value).exp();

            assert_float_eq!(
                actual,
                expected,
                max_ulp_diff = match Unsigned::BITS {
                    32 => 1,
                    64 => 2,
                    _ => unimplemented!(),
                },
                dbg!(value)
            );
        }
    });
}

#[test]
fn test_exp2() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::exp2));
            let actual = Simd::from_array(value).exp2();

            match Unsigned::BITS {
                32 => assert_float_eq!(actual, expected, max_ulp_diff = 1, dbg!(value)),
                // TODO(precision): `f64xN::exp2` has a large ULP difference.
                // Not sure if this is acceptable or not.
                64 => assert_float_eq!(actual, expected, max_ulp_diff = 2000, dbg!(value)),
                _ => unimplemented!(),
            }
        }
    });
}

#[test]
fn test_ln() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = value.map(Libm::<T>::log);
            let actual = Simd::from_array(value).ln().to_array();

            for ((actual, expected), value) in actual.into_iter().zip(expected).zip(value) {
                // TODO(bug): Negative subnormals should result in NaN, but
                // currently result in `NEG_INFINITY`.
                if value.is_subnormal()
                    && value.is_sign_negative()
                    && actual == T::NEG_INFINITY
                    && expected.is_nan()
                {
                    continue;
                }

                // TODO(precision): Positive subnormals overflow to
                // `NEG_INFINITY` instead of returning the correct finite value.
                // Not sure if this is acceptable or not.
                if value.is_subnormal()
                    && value.is_sign_positive()
                    && actual == T::NEG_INFINITY
                    && expected.is_finite()
                {
                    continue;
                }

                assert_float_eq!(actual, expected, max_ulp_diff = 1, dbg!(value));
            }
        }
    });
}

#[test]
fn test_log2() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = value.map(Libm::<T>::log2);
            let actual = Simd::from_array(value).log2().to_array();

            for ((actual, expected), value) in actual.into_iter().zip(expected).zip(value) {
                // TODO(bug): Negative subnormals should result in NaN, but
                // currently result in `NEG_INFINITY`.
                if value.is_subnormal()
                    && value.is_sign_negative()
                    && actual == T::NEG_INFINITY
                    && expected.is_nan()
                {
                    continue;
                }

                // TODO(precision): Positive subnormals overflow to
                // `NEG_INFINITY` instead of returning the correct finite value.
                // Not sure if this is acceptable or not.
                if value.is_subnormal()
                    && value.is_sign_positive()
                    && actual == T::NEG_INFINITY
                    && expected.is_finite()
                {
                    continue;
                }

                assert_float_eq!(actual, expected, max_ulp_diff = 2, dbg!(value));
            }
        }
    });
}

#[test]
fn test_log10() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = value.map(Libm::<T>::log10);
            let actual = Simd::from_array(value).log10().to_array();

            for ((actual, expected), value) in actual.into_iter().zip(expected).zip(value) {
                // TODO(bug): Negative subnormals should result in NaN, but
                // currently result in `NEG_INFINITY`.
                if value.is_subnormal()
                    && value.is_sign_negative()
                    && actual == T::NEG_INFINITY
                    && expected.is_nan()
                {
                    continue;
                }

                // TODO(precision): Positive subnormals overflow to
                // `NEG_INFINITY` instead of returning the correct finite value.
                // Not sure if this is acceptable or not.
                if value.is_subnormal()
                    && value.is_sign_positive()
                    && actual == T::NEG_INFINITY
                    && expected.is_finite()
                {
                    continue;
                }

                assert_float_eq!(
                    actual,
                    expected,
                    max_ulp_diff = match Unsigned::BITS {
                        32 => 3,
                        64 => 2,
                        _ => unimplemented!(),
                    },
                    dbg!(value)
                );
            }
        }
    });
}

#[test]
fn test_powf_simd() {
    for_simd_types!(|T: Float, N| {
        for [x, n] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = std::array::from_fn::<T, N, _>(|i| Libm::<T>::pow(x[i], n[i]));
            let actual = Simd::from_array(x)
                .powf_simd(Simd::from_array(n))
                .to_array();

            for (((actual, expected), x), n) in actual.into_iter().zip(expected).zip(x).zip(n) {
                // TODO(bug): `powf` returns wrong values for many edge cases.
                //
                // TODO(precision): `powf` has low precision and overflows to
                // `INFINITY` too early. This may or may not be acceptable.
                //
                // The following if statements are messy and non-informative.
                // When fixing `powf`, it may be easier to remove these if
                // statements and to read the `cargo test powf` panics.
                //
                // Also See `https://en.cppreference.com/c/numeric/math/pow`.

                if expected.abs() >= T::MAX * 1e-3 && actual == T::INFINITY.copysign(expected) {
                    continue;
                }
                if (x.is_finite() && x < -0.0)
                    && (n.is_finite() && n.fract() == 0.0)
                    && expected.is_infinite()
                    && actual.is_nan()
                {
                    continue;
                }
                if x.is_subnormal()
                    && (n != 0.0 && float_eq!(n, 0.0, max_abs_diff = 0.1))
                    && float_eq!(expected, 1.0, max_abs_diff = 0.1)
                    && (actual == 0.0 || actual.is_infinite())
                {
                    continue;
                }
                if x.abs() > 1e4 && n < 0.0 && expected == 0.0 && actual == T::INFINITY {
                    continue;
                }
                if x != 0.0 && x.abs() < 1.0 && n > 1e3 && expected == 0.0 && actual.is_infinite() {
                    continue;
                }
                if x < -1.0 && n < -1e4 && expected == 0.0 && actual == T::INFINITY {
                    continue;
                }
                if x == 1.0 && (n.is_nan() || n.is_infinite()) && expected == 1.0 && actual.is_nan()
                {
                    continue;
                }
                if (x.is_subnormal() && x.is_sign_positive())
                    && (n > 0.0 && n < 1.0)
                    && expected > 0.0
                    && actual == 0.0
                {
                    continue;
                }
                if x.is_nan() && n == 0.0 && expected == 1.0 && actual.is_nan() {
                    continue;
                }
                if x == -1.0
                    && (n > 1e2 && n.rem_euclid(2.0) == 0.0)
                    && expected == 1.0
                    && actual == -1.0
                {
                    continue;
                }
                if x.abs() < 1e-10
                    && (-1.0..0.0).contains(&n)
                    && expected.is_finite()
                    && actual == T::INFINITY.copysign(x)
                {
                    continue;
                }
                if x > 1.0 && n < -1e10 && expected == 0.0 && actual == T::INFINITY {
                    continue;
                }
                if x.abs() == 1.0
                    && n.is_infinite()
                    && expected == 1.0
                    && (actual == 0.0 || actual.is_infinite())
                {
                    continue;
                }
                if x.is_finite() && (expected.is_infinite() || expected == 0.0) && actual.is_nan() {
                    continue;
                }
                if x.is_infinite() && n.is_finite() {
                    continue;
                }
                if (0.9..1.0).contains(&x) && n == T::INFINITY && expected == 0.0 && actual.is_nan()
                {
                    continue;
                }
                if x.is_infinite()
                    && n.is_infinite()
                    && (expected.is_infinite() || expected == 0.0)
                    && actual.is_nan()
                {
                    continue;
                }
                if x == -1.0 && n.is_infinite() && !expected.is_nan() && actual.is_nan() {
                    continue;
                }
                if x.abs() < 1.0 && n < -1e10 && expected == T::INFINITY && actual == 0.0 {
                    continue;
                }
                if x.abs() > 1.0 && n > 1e10 && expected == T::INFINITY && actual == 0.0 {
                    continue;
                }
                if expected == T::INFINITY && actual == T::NEG_INFINITY {
                    continue;
                }

                assert_float_eq!(
                    actual,
                    expected,
                    max_abs_diff = expected.abs() * 1e-5 + 1e-6,
                    dbg!(x, n)
                );
            }
        }
    });
}

#[test]
fn test_is_sign_positive() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(|x| {
                if x.is_sign_positive() {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(value).is_sign_positive();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_is_sign_negative() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(|x| {
                if x.is_sign_negative() {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(value).is_sign_negative();

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
}

#[test]
fn test_from_signed() {
    // `from_{signed}` is inconsistently missing from types.

    let signed = i32x4::from_array([1, 2, 3, 4]);
    let expected = f32x4::from_array([1.0, 2.0, 3.0, 4.0]);
    let actual = f32x4::from_i32x4(signed);
    assert_eq!(actual, expected);

    let signed = i32x8::from_array([1, 2, 3, 4, 5, 6, 7, 8]);
    let expected = f32x8::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let actual = f32x8::from_i32x8(signed);
    assert_eq!(actual, expected);

    let signed = i32x16::from_array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    let expected = f32x16::from_array([
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ]);
    let actual = f32x16::from_i32x16(signed);
    assert_eq!(actual, expected);
}

#[test]
fn test_from_small_signed() {
    // This only exists for `f64` types.

    let value = i32x4::from([1, 2, 3, 4]);
    let expected = f64x4::from([1.0, 2.0, 3.0, 4.0]);
    assert_eq!(f64x4::from(value), expected);
    assert_eq!(f64x4::from_i32x4(value), expected);

    let value = i32x8::from([1, 2, 3, 4, 5, 6, 7, 8]);
    let expected = f64x8::from([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(f64x8::from(value), expected);
    assert_eq!(f64x8::from_i32x8(value), expected);
}

#[test]
fn test_from_i32x4_lower2() {
    // `from_i32x4_lower2` only exists for `f64x2`.

    let value = i32x4::from_array([1, 2, 3, 4]);
    let expected = f64x2::from_array([1.0, 2.0]);
    let actual = f64x2::from_i32x4_lower2(value);
    assert_eq!(actual, expected);
}

#[test]
fn test_exp_m1() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::expm1));
            let actual = Simd::from_array(value).exp_m1();

            assert_float_eq!(
                actual,
                expected,
                max_ulp_diff = match Unsigned::BITS {
                    32 => 4,
                    64 => 6,
                    _ => unimplemented!(),
                },
                dbg!(value)
            );
        }

        let mut x = 0xdead_beef_u64;
        let tol = if std::mem::size_of::<T>() == 4 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        let max_input = if std::mem::size_of::<T>() == 4 {
            88.37
        } else {
            709.4
        };

        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = if std::mem::size_of::<T>() == 4 {
                f32::from_bits(x as u32) as f64
            } else {
                f64::from_bits(x)
            };

            let v = if u.is_finite() && u.abs() <= max_input {
                u
            } else {
                0.0
            };
            let t_v = v as T;
            let expected = Simd::from(Libm::<T>::expm1(t_v));
            let actual = Simd::from(t_v).exp_m1();

            let diff = (actual - expected).abs();
            let max_err = expected.abs().fast_max(Simd::from(1.0 as T)) * Simd::from(tol as T);

            assert!(
                diff.simd_le(max_err).all(),
                "exp_m1({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }

        // Verify fast-exit for deeply negative values: exp_m1(x) = -1.0 exactly
        let deep: T = if std::mem::size_of::<T>() == 4 {
            (-200.0) as T
        } else {
            (-800.0) as T
        };
        let input = Simd::splat(deep);
        let result = input.exp_m1().to_array();
        for &v in result.iter() {
            assert!(
                (v - (-1.0 as T)).abs() <= T::EPSILON * 1.0,
                "exp_m1({deep:e}) != -1.0, got {v:e}"
            );
        }
    });
}

#[test]
fn test_ln_1p() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::log1p));
            let actual = Simd::from_array(value).ln_1p();

            assert_float_eq!(actual, expected, max_ulp_diff = 3, dbg!(value));
        }

        let mut x = 0xcafe_babe_u64;
        let tol = if std::mem::size_of::<T>() == 4 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        let max_input = if std::mem::size_of::<T>() == 4 {
            f32::MAX as f64
        } else {
            f64::MAX
        };

        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = if std::mem::size_of::<T>() == 4 {
                f32::from_bits(x as u32) as f64
            } else {
                f64::from_bits(x)
            };

            let v = if u.is_finite() && u > -0.999 && u < max_input {
                u
            } else {
                0.0
            };
            let t_v = v as T;
            let expected = Simd::from(Libm::<T>::log1p(t_v));
            let actual = Simd::from(t_v).ln_1p();

            let diff = (actual - expected).abs();
            let max_err = expected.abs().fast_max(Simd::from(1.0 as T)) * Simd::from(tol as T);

            assert!(
                diff.simd_le(max_err).all(),
                "ln_1p({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }

        for &v in &[1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 0.01, 0.1, 1.0] {
            let t_v = v as T;
            let expected = Simd::from(Libm::<T>::log1p(t_v));
            let actual = Simd::from(t_v).ln_1p();
            let diff = (actual - expected).abs();
            let limit = if std::mem::size_of::<T>() == 4 {
                1e-6 as T
            } else {
                1e-12 as T
            };
            assert!(
                diff.simd_le(Simd::from(limit)).all(),
                "ln_1p({v:e}) off by {diff:?}"
            );
        }

        // Edge cases: ln_1p(-1) → -inf, ln_1p(x < -1) → NaN, ln_1p(-0.0) → -0.0
        let neg_one = Simd::splat(-1.0 as T);
        let result = neg_one.ln_1p().to_array();
        for &v in result.iter() {
            assert!(v == T::NEG_INFINITY, "ln_1p(-1) should be -inf, got {v:e}");
        }

        let neg_two = Simd::splat(-2.0 as T);
        let result = neg_two.ln_1p().to_array();
        for &v in result.iter() {
            assert!(v.is_nan(), "ln_1p(-2) should be NaN, got {v:e}");
        }

        let neg_zero = Simd::splat(-T::from_bits(0));
        let result = neg_zero.ln_1p().to_array();
        for &v in result.iter() {
            assert!(
                v.is_sign_negative() && v == T::from_bits(0),
                "ln_1p(-0.0) should be -0.0, got {v:e}"
            );
        }
    });
}

#[test]
fn test_sinh() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = value.map(Libm::<T>::sinh);
            let actual = Simd::from_array(value).sinh().to_array();

            assert_float_eq!(actual, expected, max_ulp_diff = 4, dbg!(value));
        }

        let mut x = 0xfeed_face_u64;
        let tol = if std::mem::size_of::<T>() == 4 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        let max_input = if std::mem::size_of::<T>() == 4 {
            88.37
        } else {
            710.0
        };

        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = if std::mem::size_of::<T>() == 4 {
                f32::from_bits(x as u32) as f64
            } else {
                f64::from_bits(x)
            };

            let v = if u.is_finite() && u.abs() <= max_input {
                u
            } else {
                0.0
            };
            let t_v = v as T;
            let expected = Simd::from(Libm::<T>::sinh(t_v));
            let actual = Simd::from(t_v).sinh();

            let diff = (actual - expected).abs();
            let max_err = expected.abs().fast_max(Simd::from(1.0 as T)) * Simd::from(tol as T);

            assert!(
                diff.simd_le(max_err).all(),
                "sinh({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }

        // Regression test for inputs where exp(|x|) overflows but sinh remains finite:
        // f32: [88.72284, 89.415985]; f64: [709.7828, 710.47586].
        let large_finite: [T; 6] = if std::mem::size_of::<T>() == 4 {
            [-89.415985, -89.0, -88.72284, 88.72284, 89.0, 89.415985].map(|v| v as T)
        } else {
            [-710.47586, -710.0, -709.7828, 709.7828, 710.0, 710.47586].map(|v| v as T)
        };
        for &v in &large_finite {
            let actual = Simd::from(v).sinh();
            let expected = Simd::from(T::sinh(v));
            let max_err = expected.abs() * Simd::from((tol * 4.0) as T);
            assert!(
                actual.is_finite().all() && (actual - expected).abs().simd_le(max_err).all(),
                "sinh({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }
        let true_ovf = if std::mem::size_of::<T>() == 4 {
            89.5 as T
        } else {
            710.5 as T
        };
        assert!(Simd::from(true_ovf).sinh().is_infinite().all());
        assert!(Simd::from(-true_ovf).sinh().is_infinite().all());
    });
}

#[test]
fn test_cosh() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = value.map(Libm::<T>::cosh);
            let actual = Simd::from_array(value).cosh().to_array();

            assert_float_eq!(actual, expected, max_ulp_diff = 3, dbg!(value));
        }

        let mut x = 0xbad_cafe_u64;
        let tol = if std::mem::size_of::<T>() == 4 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        let max_input = if std::mem::size_of::<T>() == 4 {
            88.37
        } else {
            710.0
        };

        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = if std::mem::size_of::<T>() == 4 {
                f32::from_bits(x as u32) as f64
            } else {
                f64::from_bits(x)
            };

            let v = if u.is_finite() && u.abs() <= max_input {
                u
            } else {
                0.0
            };
            let t_v = v as T;
            let expected = Simd::from(Libm::<T>::cosh(t_v));
            let actual = Simd::from(t_v).cosh();

            let diff = (actual - expected).abs();
            let max_err = expected.abs().fast_max(Simd::from(1.0 as T)) * Simd::from(tol as T);

            assert!(
                diff.simd_le(max_err).all(),
                "cosh({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }

        // Regression test for inputs where exp(|x|) overflows but cosh remains finite:
        // f32: [88.72284, 89.415985]; f64: [709.7828, 710.47586].
        let large_finite: [T; 6] = if std::mem::size_of::<T>() == 4 {
            [-89.415985, -89.0, -88.72284, 88.72284, 89.0, 89.415985].map(|v| v as T)
        } else {
            [-710.47586, -710.0, -709.7828, 709.7828, 710.0, 710.47586].map(|v| v as T)
        };
        for &v in &large_finite {
            let actual = Simd::from(v).cosh();
            let expected = Simd::from(T::cosh(v));
            let max_err = expected.abs() * Simd::from((tol * 4.0) as T);
            assert!(
                actual.is_finite().all() && (actual - expected).abs().simd_le(max_err).all(),
                "cosh({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }
        let true_ovf = if std::mem::size_of::<T>() == 4 {
            89.5 as T
        } else {
            710.5 as T
        };
        assert!(Simd::from(true_ovf).cosh().is_infinite().all());
        assert!(Simd::from(-true_ovf).cosh().is_infinite().all());
    });
}

#[test]
fn test_tanh() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::tanh));
            let actual = Simd::from_array(value).tanh();

            assert_float_eq!(actual, expected, max_abs_diff = Simd::EPSILON, dbg!(value));
        }

        let mut x = 0x1337_c0de_u64;
        let tol = if std::mem::size_of::<T>() == 4 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };

        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = if std::mem::size_of::<T>() == 4 {
                f32::from_bits(x as u32) as f64
            } else {
                f64::from_bits(x)
            };

            let v = if u.is_finite() { u } else { 0.0 };
            let t_v = v as T;
            let expected = Simd::from(Libm::<T>::tanh(t_v));
            let actual = Simd::from(t_v).tanh();

            let diff = (actual - expected).abs();
            let max_err = expected.abs().fast_max(Simd::from(1.0 as T)) * Simd::from(tol as T);

            assert!(
                diff.simd_le(max_err).all(),
                "tanh({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }
    });
}

#[test]
fn test_cbrt() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::cbrt));
            let actual = Simd::from_array(value).cbrt();
            // SLEEF polynomial + 1 Newton step on 1/cbrt + 1 polish on cbrt.
            // Accumulated roundoff in the scaling (r = e - 3k) and refinement
            // steps keeps this at 2 ULP worst-case rather than 1 ULP.
            let tol = expected.abs().fast_max(Simd::splat(1 as T)) * Simd::splat(T::EPSILON * 2.0);

            assert!(
                ((actual - expected).abs().simd_le(tol)
                    | actual.simd_eq(expected)
                    | actual.is_nan() & expected.is_nan())
                .all(),
                dbg!(expected, actual, value)
            );
        }

        let mut x = 0xcafe_babe_u64;
        let tol = if std::mem::size_of::<T>() == 4 {
            f32::EPSILON as f64 * 2.0
        } else {
            f64::EPSILON * 2.0
        };

        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = if std::mem::size_of::<T>() == 4 {
                f32::from_bits(x as u32) as f64
            } else {
                f64::from_bits(x)
            };

            let v = if u.is_finite() { u } else { 0.0 };
            let t_v = v as T;
            let expected = Simd::from(Libm::<T>::cbrt(t_v));
            let actual = Simd::from(t_v).cbrt();

            let diff = (actual - expected).abs();
            let max_err = expected.abs().fast_max(Simd::from(1.0 as T)) * Simd::from(tol as T);

            assert!(
                diff.simd_le(max_err).all(),
                "cbrt({v:e}) actual: {actual:?} expected: {expected:?}"
            );
        }
    });
}

#[test]
fn test_exp_overflow_boundary() {
    for_simd_types!(|T: Float, N| {
        let max_x: T = if std::mem::size_of::<T>() == 4 {
            88.723 as T
        } else {
            709.783 as T
        };
        let near_max = max_x * (0.999 as T);
        let over_max = max_x * (1.001 as T);

        for v in [max_x, near_max, over_max, -max_x] {
            let input = Simd::splat(v);
            let expected = Simd::splat(Libm::<T>::exp(v));
            let actual = input.exp();
            let tol = expected.abs().fast_max(Simd::splat(T::MIN_POSITIVE))
                * Simd::splat(T::EPSILON * 1.0);
            assert!(
                ((actual - expected).abs().simd_le(tol)
                    | actual.simd_eq(expected)
                    | actual.is_nan() & expected.is_nan())
                .all(),
                "exp({v:e}) expected: {expected:?} actual: {actual:?}"
            );
        }
    });
}

#[test]
fn test_exp_subnormal() {
    for_simd_types!(|T: Float, N| {
        let subnormal_input: T = if std::mem::size_of::<T>() == 4 {
            (-88.0) as T
        } else {
            (-710.0) as T
        };
        let deeper: T = if std::mem::size_of::<T>() == 4 {
            (-95.0) as T
        } else {
            (-730.0) as T
        };
        for v in [subnormal_input, deeper] {
            let input = Simd::splat(v);
            let expected = Simd::splat(Libm::<T>::exp(v));
            let actual = input.exp();
            let tol = expected.abs().fast_max(Simd::splat(T::MIN_POSITIVE))
                * Simd::splat(T::EPSILON * 1.0);
            assert!(
                (actual - expected).abs().simd_le(tol).all(),
                "exp({v:e}) = {actual:?} expected {expected:?}"
            );
        }
    });
}

#[test]
fn test_math_nan_propagation() {
    for_simd_types!(|T: Float, N| {
        let nan = T::NAN;
        let mut arr = [0.0 as T; N];
        arr[0] = nan;
        if N > 1 {
            arr[1] = 1.0 as T;
        }
        let input = Simd::from(arr);

        let result = input.exp().to_array();
        assert!(result[0].is_nan(), "exp: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "exp: lane 1 finite");
        }

        let result = input.exp_m1().to_array();
        assert!(result[0].is_nan(), "exp_m1: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "exp_m1: lane 1 finite");
        }

        let result = input.ln().to_array();
        assert!(result[0].is_nan(), "ln: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "ln: lane 1 finite");
        }

        let result = input.ln_1p().to_array();
        assert!(result[0].is_nan(), "ln_1p: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "ln_1p: lane 1 finite");
        }

        let result = input.sinh().to_array();
        assert!(result[0].is_nan(), "sinh: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "sinh: lane 1 finite");
        }

        let result = input.cosh().to_array();
        assert!(result[0].is_nan(), "cosh: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "cosh: lane 1 finite");
        }

        let result = input.tanh().to_array();
        assert!(result[0].is_nan(), "tanh: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "tanh: lane 1 finite");
        }

        let result = input.cbrt().to_array();
        assert!(result[0].is_nan(), "cbrt: lane 0 NaN");
        if N > 1 {
            assert!(!result[1].is_nan(), "cbrt: lane 1 finite");
        }
    });
}

#[test]
fn test_sign_preservation() {
    for_simd_types!(|T: Float, N| {
        let neg_zero = -T::from_bits(0);
        let input = Simd::splat(neg_zero);

        let result = input.exp_m1().to_array();
        for &v in result.iter() {
            assert!(
                v.is_sign_negative(),
                "exp_m1(-0.0) should be -0.0, got {v:e}"
            );
        }

        let result = input.tanh().to_array();
        for &v in result.iter() {
            assert!(v.is_sign_negative(), "tanh(-0.0) should be -0.0, got {v:e}");
        }

        let result = input.cbrt().to_array();
        for &v in result.iter() {
            assert!(v.is_sign_negative(), "cbrt(-0.0) should be -0.0, got {v:e}");
        }

        let result = input.ln_1p().to_array();
        for &v in result.iter() {
            assert!(
                v.is_sign_negative(),
                "ln_1p(-0.0) should be -0.0, got {v:e}"
            );
        }
    });
}
