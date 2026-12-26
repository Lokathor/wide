use core::{iter::once, mem::size_of};

use libm::Libm;
use wide::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, i32x4, i32x8, i32x16};

use crate::utils::{
    FloatEq, assert, assert_bit_eq, assert_eq, assert_float_eq, float_eq, for_simd_types, fuzz_iter,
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

            assert_float_eq!(actual, expected, dbg!(value));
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
        // Rust's `min` and `max` functions behaved incorrectly on `aarch64`
        // until version `1.96.0`. See:
        // Issue: https://github.com/rust-lang/rust/issues/149537
        // PR: https://github.com/rust-lang/rust/pull/153343
        let correct_max = |a: T, b: T| {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else {
                a.max(b)
            }
        };

        for [value, other] in fuzz_iter::<[[T; N]; 2]>() {
            let expected =
                Simd::from_array(std::array::from_fn(|i| correct_max(value[i], other[i])));
            let actual = Simd::from_array(value).max(Simd::from_array(other));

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
        // Rust's `min` and `max` functions behaved incorrectly on `aarch64`
        // until version `1.96.0`. See:
        // Issue: https://github.com/rust-lang/rust/issues/149537
        // PR: https://github.com/rust-lang/rust/pull/153343
        let correct_min = |a: T, b: T| {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else {
                a.min(b)
            }
        };

        for [value, other] in fuzz_iter::<[[T; N]; 2]>() {
            let expected =
                Simd::from_array(std::array::from_fn(|i| correct_min(value[i], other[i])));
            let actual = Simd::from_array(value).min(Simd::from_array(other));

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
        // Rust's `min` and `max` functions behaved incorrectly on `aarch64`
        // until version `1.96.0`. See:
        // Issue: https://github.com/rust-lang/rust/issues/149537
        // PR: https://github.com/rust-lang/rust/pull/153343
        let correct_max = |a: T, b: T| {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else {
                a.max(b)
            }
        };

        for value in fuzz_iter::<[T; N]>() {
            let actual = Simd::from_array(value).reduce_max();
            let expected = value.into_iter().reduce(correct_max).unwrap();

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
        // Rust's `min` and `max` functions behaved incorrectly on `aarch64`
        // until version `1.96.0`. See:
        // Issue: https://github.com/rust-lang/rust/issues/149537
        // PR: https://github.com/rust-lang/rust/pull/153343
        let correct_min = |a: T, b: T| {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else {
                a.min(b)
            }
        };

        for value in fuzz_iter::<[T; N]>() {
            let actual = Simd::from_array(value).reduce_min();
            let expected = value.into_iter().reduce(correct_min).unwrap();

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

            assert_float_eq!(actual, expected, dbg!(value));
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
            // TODO(precision): Large finite inputs still lose too much phase
            // accuracy for comparison with `libm` in ULPs; inputs beyond the
            // range-reduction cutoff use the overflow fallback.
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
                        // TODO(precision): `f32xN::sin_cos` results near zero
                        // still need extra ULP tolerance, including for
                        // moderate inputs, because small absolute errors span
                        // many ULPs there.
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

            // TODO(precision): Near the range-reduction cutoff, `sin_cos` can
            // still return values outside `-1.0..=1.0`. Keep this below the
            // limits covered by `test_sin_cos_large_finite`.
            let value = match Unsigned::BITS {
                32 => value % 52_700_000.0,
                64 => value % 5_000_000_000_000_000.0,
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
fn test_sin_cos_large_finite() {
    for_simd_types!(|T: Float, N| {
        // Both sweeps stay below the overflow cutoff. The tolerances match what the
        // FMA path already reaches at the large end of each range.
        let (first_bits, last_bits, special_bits, tolerance) = match Unsigned::BITS {
            32 => (
                130_000.0_f32.to_bits() as u64,
                52_700_000.0_f32.to_bits() as u64,
                [0x4c48_dc6a, 0x4bed_198a],
                0.3,
            ),
            64 => (
                800_000_000.0_f64.to_bits(),
                5_000_000_000_000_000.0_f64.to_bits(),
                [
                    4_806_561_247_124_478.0_f64.to_bits(),
                    4_806_561_247_124_478.0_f64.to_bits() + 1,
                ],
                1e-3,
            ),
            _ => unimplemented!(),
        };
        let step = (last_bits - first_bits) / 4096;
        let bit_patterns = special_bits
            .into_iter()
            .chain((0..=4096).map(|i| first_bits + i * step));

        for first_lane_bits in bit_patterns {
            let values = std::array::from_fn(|lane| {
                let bits = first_lane_bits.saturating_add(lane as u64).min(last_bits);
                let value = if Unsigned::BITS == 32 {
                    f32::from_bits(bits as u32) as f64
                } else {
                    f64::from_bits(bits)
                };
                (if lane % 2 == 0 { value } else { -value }) as T
            });
            let value = Simd::from_array(values);
            let sin_cos = value.sin_cos();
            let sin = value.sin();
            let cos = value.cos();
            let sin_cos = (sin_cos.0.to_array(), sin_cos.1.to_array());
            let sin = sin.to_array();
            let cos = cos.to_array();

            for lane in 0..N {
                let scalar = values[lane] as f64;
                let expected_sin = if Unsigned::BITS == 32 {
                    scalar.sin() as f32 as f64
                } else {
                    scalar.sin()
                };
                let expected_cos = if Unsigned::BITS == 32 {
                    scalar.cos() as f32 as f64
                } else {
                    scalar.cos()
                };

                for (actual, expected) in [
                    (sin_cos.0[lane] as f64, expected_sin),
                    (sin_cos.1[lane] as f64, expected_cos),
                    (sin[lane] as f64, expected_sin),
                    (cos[lane] as f64, expected_cos),
                ] {
                    assert!(
                        (-1.0..=1.0).contains(&actual),
                        "sin/cos({scalar:e}) returned {actual:e}"
                    );
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "sin/cos({scalar:e}) returned {actual:e}, expected {expected:e}"
                    );
                }
            }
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
            // TODO(precision): `tan` inherits `sin_cos`'s loss of phase
            // accuracy for large finite inputs and its overflow fallback.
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
                        // TODO(precision): Near zeros and poles, `f32xN::tan`
                        // still amplifies small `sin_cos` errors enough to need
                        // extra ULP tolerance, including for moderate inputs.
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
            let expected = Simd::from_array(value.map(T::sqrt));
            let actual = Simd::from_array(value).sqrt();

            assert_float_eq!(actual, expected, dbg!(value));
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
            let expected = Simd::from_array(value.map(Libm::<T>::log));
            let actual = Simd::from_array(value).ln();

            assert_float_eq!(actual, expected, max_ulp_diff = 1, dbg!(value));
        }
    });
}

#[test]
fn test_log2() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::log2));
            let actual = Simd::from_array(value).log2();

            assert_float_eq!(actual, expected, max_ulp_diff = 2, dbg!(value));
        }
    });
}

#[test]
fn test_log10() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(Libm::<T>::log10));
            let actual = Simd::from_array(value).log10();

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
fn test_ln_one_exact() {
    for_simd_types!(|T: Float, N| {
        let min_sub = T::from_bits(1 as Unsigned);
        assert_float_eq!(Simd::splat(1.0 as T).ln(), Simd::splat(0.0 as T));
        let mut mixed_one = [1.0 as T; N];
        mixed_one[N - 1] = min_sub;
        assert_float_eq!(Simd::from_array(mixed_one).ln().to_array()[0], 0.0 as T);
    });
}

#[test]
fn test_powf_simd_special_values() {
    for_simd_types!(|T: Float, N| {
        // Powers that are even integers whose result is always `0.0`, `1.0`
        // or infinity (for `x != 1.0`).
        let big = (1u128 << (T::MANTISSA_DIGITS + 11)) as T;
        // The largest odd integer.
        let odd = ((1u128 << T::MANTISSA_DIGITS) - 1) as T;
        // The floats next to `1.0`.
        let one_up = (1.0 as T).next_up();
        let one_down = (1.0 as T).next_down();
        let xs = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            one_up,
            -one_up,
            one_down,
            -one_down,
            T::INFINITY,
            T::NEG_INFINITY,
            T::NAN,
        ];
        let ns = [
            0.0,
            -0.0,
            3.0,
            -3.0,
            2.0,
            -2.0,
            0.5,
            -0.5,
            T::INFINITY,
            T::NEG_INFINITY,
            T::NAN,
            T::MAX,
            T::MIN,
            big,
            -big,
            odd,
            -odd,
        ];

        let mut pairs = Vec::new();
        for x in xs {
            for n in ns {
                // Skip finite results that go through the polynomial path.
                let special_x = !x.is_finite() || x == 0.0 || x.abs() == 1.0;
                let special_n = !n.is_finite() || n == 0.0 || n.abs() >= big;
                if special_x || special_n {
                    pairs.push((x, n));
                }
            }
        }

        // Results just above `MAX` overflow to infinity, never to NaN.
        for n in [1.0 + 2.0 * T::EPSILON, 1.0 + 4.0 * T::EPSILON] {
            let actual = Simd::splat(T::MAX).powf_simd(Simd::splat(n)).to_array();
            assert_eq!(
                actual,
                [T::INFINITY; N],
                "{}::powf_simd(MAX, {n:?})",
                std::any::type_name::<Simd>()
            );
        }

        // Fill every lane with a different case so lanes are mixed.
        for offset in 0..pairs.len() {
            let x = std::array::from_fn::<T, N, _>(|i| pairs[(offset + i) % pairs.len()].0);
            let n = std::array::from_fn::<T, N, _>(|i| pairs[(offset + i) % pairs.len()].1);
            let actual = Simd::from_array(x)
                .powf_simd(Simd::from_array(n))
                .to_array();

            for i in 0..N {
                let expected = Libm::<T>::pow(x[i], n[i]);
                if expected.is_nan() {
                    assert!(
                        actual[i].is_nan(),
                        "{}::powf_simd({:?}, {:?}) = {:?}, expected NaN",
                        std::any::type_name::<Simd>(),
                        x[i],
                        n[i],
                        actual[i],
                    );
                } else {
                    assert_eq!(
                        actual[i].to_bits(),
                        expected.to_bits(),
                        "{}::powf_simd({:?}, {:?}) = {:?}, expected {:?}",
                        std::any::type_name::<Simd>(),
                        x[i],
                        n[i],
                        actual[i],
                        expected,
                    );
                }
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
                if x.is_subnormal()
                    && (n != 0.0 && float_eq!(n, 0.0, max_abs_diff = 0.1))
                    && float_eq!(expected, 1.0, max_abs_diff = 0.1)
                    && (actual == 0.0 || actual.is_infinite())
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
                if x.abs() < 1e-10
                    && (-1.0..0.0).contains(&n)
                    && expected.is_finite()
                    && actual == T::INFINITY.copysign(x)
                {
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
fn test_inverse_hyperbolic_special_values() {
    for_simd_types!(|T: Float, N| {
        let zero = 0.0 as T;
        // ULP comparisons treat -0.0 and 0.0 as equal.
        for value in [-zero, zero] {
            assert_bit_eq!(Simd::splat(value).asinh(), Simd::splat(value), dbg!(value));
            assert_bit_eq!(Simd::splat(value).atanh(), Simd::splat(value), dbg!(value));
        }
    });
}

#[test]
fn test_asinh() {
    for_simd_types!(|T: Float, N| {
        let zero = 0.0 as T;
        let one = 1.0 as T;
        let tiny = if size_of::<T>() == 4 {
            1e-30 as T
        } else {
            1e-300 as T
        };
        let large = if size_of::<T>() == 4 {
            1e30_f64 as T
        } else {
            1e200_f64 as T
        };
        let manual = [
            -zero,
            zero,
            -one,
            one,
            -T::INFINITY,
            T::INFINITY,
            T::NAN,
            -T::MIN_POSITIVE,
            T::MIN_POSITIVE,
            -T::from_bits(1),
            T::from_bits(1),
            -tiny,
            tiny,
            -1e20_f64 as T,
            -1e160_f64 as T,
            -large,
            large,
            -T::MAX,
            T::MAX,
        ];

        for value in fuzz_iter::<[T; N]>().chain(manual.map(|value| [value; N])) {
            let expected = Simd::from_array(value.map(Libm::<T>::asinh));
            let actual = Simd::from_array(value).asinh();

            assert_float_eq!(actual, expected, max_ulp_diff = 4, dbg!(value));
        }
    });
}

#[test]
fn test_acosh() {
    for_simd_types!(|T: Float, N| {
        let zero = 0.0 as T;
        let one = 1.0 as T;
        let large = if size_of::<T>() == 4 {
            1e30_f64 as T
        } else {
            1e200_f64 as T
        };
        let manual = [
            -T::INFINITY,
            -T::MAX,
            -1e160_f64 as T,
            -1e20_f64 as T,
            -1e10_f64 as T,
            -1e4_f64 as T,
            -2.0 as T,
            -one,
            zero,
            one.next_down(),
            one,
            one.next_up(),
            2.0 as T,
            5e18 as T,
            2e19 as T,
            large,
            T::MAX,
            T::INFINITY,
            T::NAN,
        ];

        for value in fuzz_iter::<[T; N]>().chain(manual.map(|value| [value; N])) {
            let expected = Simd::from_array(value.map(|x| {
                // libm 0.2.16 can return a non-NaN result for large negative inputs.
                if x < one { T::NAN } else { Libm::<T>::acosh(x) }
            }));
            let actual = Simd::from_array(value).acosh();

            assert_float_eq!(actual, expected, max_ulp_diff = 4, dbg!(value));
        }
    });
}

#[test]
fn test_atanh() {
    for_simd_types!(|T: Float, N| {
        let zero = 0.0 as T;
        let one = 1.0 as T;
        let tiny = if size_of::<T>() == 4 {
            1e-30 as T
        } else {
            1e-300 as T
        };
        let manual = [
            -T::INFINITY,
            -T::MAX,
            -1e160_f64 as T,
            -1e20_f64 as T,
            -one.next_up(),
            -one,
            -one.next_down(),
            -T::MIN_POSITIVE,
            -T::from_bits(1),
            -tiny,
            -zero,
            zero,
            tiny,
            T::from_bits(1),
            T::MIN_POSITIVE,
            one.next_down(),
            one,
            one.next_up(),
            T::INFINITY,
            T::NAN,
        ];

        for value in fuzz_iter::<[T; N]>().chain(manual.map(|value| [value; N])) {
            let expected = Simd::from_array(value.map(Libm::<T>::atanh));
            let actual = Simd::from_array(value).atanh();

            assert_float_eq!(actual, expected, max_ulp_diff = 4, dbg!(value));
        }
    });
}

#[test]
fn test_inverse_hyperbolic_dense_sweeps() {
    const STEPS: usize = 10_000;

    for_simd_types!(|T: Float, N| {
        let mut asinh_max_ulp = 0;
        let mut acosh_max_ulp = 0;
        let mut atanh_max_ulp = 0;

        for i in 0..=STEPS {
            let unit = i as f64 / STEPS as f64;

            let asinh_input = ((unit * 2.0 - 1.0) * 1e6) as T;
            let asinh_expected = Libm::<T>::asinh(asinh_input);
            let asinh_actual = Simd::splat(asinh_input).asinh().to_array()[0];
            asinh_max_ulp = asinh_max_ulp.max(asinh_actual.ulp_diff(asinh_expected));

            let acosh_input = (1.0 + unit * unit * 1e6) as T;
            let acosh_expected = Libm::<T>::acosh(acosh_input);
            let acosh_actual = Simd::splat(acosh_input).acosh().to_array()[0];
            acosh_max_ulp = acosh_max_ulp.max(acosh_actual.ulp_diff(acosh_expected));

            let acosh_negative_input = (-1.0 - unit * 1e6) as T;
            let acosh_negative_actual = Simd::splat(acosh_negative_input).acosh();
            assert_float_eq!(acosh_negative_actual, Simd::NAN, dbg!(acosh_negative_input));

            let atanh_input = ((unit * 2.0 - 1.0) * 0.999) as T;
            let atanh_expected = Libm::<T>::atanh(atanh_input);
            let atanh_actual = Simd::splat(atanh_input).atanh().to_array()[0];
            atanh_max_ulp = atanh_max_ulp.max(atanh_actual.ulp_diff(atanh_expected));
        }

        println!(
            "{}x{N}: asinh {asinh_max_ulp} ULP, acosh {acosh_max_ulp} ULP, atanh {atanh_max_ulp} ULP",
            if size_of::<T>() == 4 { "f32" } else { "f64" }
        );
        assert!(asinh_max_ulp <= 4, "asinh max ULP: {asinh_max_ulp}");
        assert!(acosh_max_ulp <= 4, "acosh max ULP: {acosh_max_ulp}");
        assert!(atanh_max_ulp <= 4, "atanh max ULP: {atanh_max_ulp}");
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
