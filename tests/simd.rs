use core::ops::{BitOr, Neg, Not};
use std::{convert::identity, iter::once};

use bytemuck::cast;
use wide::{
    AlignTo, ShuffleExt, f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, i8x16, i8x32, i16x8, i16x16,
    i16x32, i32x4, i32x8, i32x16, i64x2, i64x4, i64x8, u8x16, u8x32, u8x64, u16x8, u16x16, u16x32,
    u32x4, u32x8, u32x16, u64x2, u64x4, u64x8,
};

use crate::utils::{assert, assert_bit_eq, assert_eq, assert_float_eq, for_simd_types, fuzz_iter};

#[test]
fn test_size() {
    assert_eq!(size_of::<f32x4>(), 16);
    assert_eq!(size_of::<f32x8>(), 32);
    assert_eq!(size_of::<f32x16>(), 64);
    assert_eq!(size_of::<f64x2>(), 16);
    assert_eq!(size_of::<f64x4>(), 32);
    assert_eq!(size_of::<f64x8>(), 64);
    assert_eq!(size_of::<i8x16>(), 16);
    assert_eq!(size_of::<i8x32>(), 32);
    assert_eq!(size_of::<i16x8>(), 16);
    assert_eq!(size_of::<i16x16>(), 32);
    assert_eq!(size_of::<i16x32>(), 64);
    assert_eq!(size_of::<i32x4>(), 16);
    assert_eq!(size_of::<i32x8>(), 32);
    assert_eq!(size_of::<i32x16>(), 64);
    assert_eq!(size_of::<i64x2>(), 16);
    assert_eq!(size_of::<i64x4>(), 32);
    assert_eq!(size_of::<i64x8>(), 64);
    assert_eq!(size_of::<u8x16>(), 16);
    assert_eq!(size_of::<u8x32>(), 32);
    assert_eq!(size_of::<u16x8>(), 16);
    assert_eq!(size_of::<u16x16>(), 32);
    assert_eq!(size_of::<u16x32>(), 64);
    assert_eq!(size_of::<u32x4>(), 16);
    assert_eq!(size_of::<u32x8>(), 32);
    assert_eq!(size_of::<u32x16>(), 64);
    assert_eq!(size_of::<u64x2>(), 16);
    assert_eq!(size_of::<u64x4>(), 32);
    assert_eq!(size_of::<u64x8>(), 64);
}

#[test]
fn test_alignment() {
    for_simd_types!(|T, N| {
        assert_eq!(align_of::<Simd>(), size_of::<Simd>());
    });
}

#[test]
fn test_debug() {
    for_simd_types!(|T, N| {
        let value = Simd::from_array(std::array::from_fn(|i| i as T));

        assert_eq!(
            format!("{value:?}"),
            format!("{:?}", value.to_array())
                .replace("[", "(")
                .replace("]", ")")
        );
    });
    for_simd_types!(|T: Float, N| {
        let value = Simd::from_array(std::array::from_fn(|i| i as T));

        assert_eq!(
            format!("{value:.3?}"),
            format!("{:.3?}", value.to_array())
                .replace("[", "(")
                .replace("]", ")")
        );
    });
}

#[test]
fn test_neg() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::neg));
            let actual = -Simd::from_array(value);

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::wrapping_neg));
            let actual = -Simd::from_array(value);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_not() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(|x| T::from_bits(!x.to_bits())));
            let actual = !Simd::from_array(value);

            assert_bit_eq!(actual, expected, dbg!(value));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for value in fuzz_iter::<[T; N]>() {
            let expected = Simd::from_array(value.map(T::not));
            let actual = !Simd::from_array(value);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_add() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] + right[i]));
            let actual = Simd::from_array(left) + Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected =
                Simd::from_array(std::array::from_fn(|i| left[i].wrapping_add(right[i])));
            let actual = Simd::from_array(left) + Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_add_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] + right));
            let actual = Simd::from_array(left) + right;

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i].wrapping_add(right)));
            let actual = Simd::from_array(left) + right;

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_scalar_add() {
    for_simd_types!(|T: Float, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left + right[i]));
            let actual = left + Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 5 as T;
            let expected = Simd::from_array(std::array::from_fn(|i| left.wrapping_add(right[i])));
            let actual = left + Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_sub() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] - right[i]));
            let actual = Simd::from_array(left) - Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected =
                Simd::from_array(std::array::from_fn(|i| left[i].wrapping_sub(right[i])));
            let actual = Simd::from_array(left) - Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_sub_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] - right));
            let actual = Simd::from_array(left) - right;

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i].wrapping_sub(right)));
            let actual = Simd::from_array(left) - right;

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_scalar_sub() {
    for_simd_types!(|T: Float, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left - right[i]));
            let actual = left - Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 5 as T;
            let expected = Simd::from_array(std::array::from_fn(|i| left.wrapping_sub(right[i])));
            let actual = left - Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_mul() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] * right[i]));
            let actual = Simd::from_array(left) * Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected =
                Simd::from_array(std::array::from_fn(|i| left[i].wrapping_mul(right[i])));
            let actual = Simd::from_array(left) * Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_mul_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] * right));
            let actual = Simd::from_array(left) * right;

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 3;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i].wrapping_mul(right)));
            let actual = Simd::from_array(left) * right;

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_scalar_mul() {
    for_simd_types!(|T: Float, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left * right[i]));
            let actual = left * Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 3 as T;
            let expected = Simd::from_array(std::array::from_fn(|i| left.wrapping_mul(right[i])));
            let actual = left * Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_div() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] / right[i]));
            let actual = Simd::from_array(left) / Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, mut right] in fuzz_iter::<[[T; N]; 2]>() {
            for right in &mut right {
                if *right == 0 {
                    *right = 3;
                }
            }

            let expected =
                Simd::from_array(std::array::from_fn(|i| left[i].wrapping_div(right[i])));
            let actual = Simd::from_array(left) / Simd::from_array(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_div_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] / right));
            let actual = Simd::from_array(left) / right;

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for (left, mut right) in fuzz_iter::<([T; N], T)>() {
            if right == 0 {
                right = 3;
            }

            let expected = Simd::from_array(std::array::from_fn(|i| left[i].wrapping_div(right)));
            let actual = Simd::from_array(left) / right;

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_scalar_div() {
    for_simd_types!(|T: Float, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left / right[i]));
            let actual = left / Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for (left, mut right) in fuzz_iter::<(T, [T; N])>() {
            for right in &mut right {
                if *right == 0 {
                    *right = 3;
                }
            }

            let expected = Simd::from_array(std::array::from_fn(|i| left.wrapping_div(right[i])));
            let actual = left / Simd::from_array(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_rem() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] % right[i]));
            let actual = Simd::from_array(left) % Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, mut right] in fuzz_iter::<[[T; N]; 2]>() {
            for right in &mut right {
                if *right == 0 {
                    *right = 3;
                }
            }

            let expected =
                Simd::from_array(std::array::from_fn(|i| left[i].wrapping_rem(right[i])));
            let actual = Simd::from_array(left) % Simd::from_array(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_rem_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] % right));
            let actual = Simd::from_array(left) % right;

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for (left, mut right) in fuzz_iter::<([T; N], T)>() {
            if right == 0 {
                right = 3;
            }

            let expected = Simd::from_array(std::array::from_fn(|i| left[i].wrapping_rem(right)));
            let actual = Simd::from_array(left) % right;

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_scalar_rem() {
    for_simd_types!(|T: Float, N| {
        for right in fuzz_iter::<[T; N]>() {
            let left = 5.3;
            let expected = Simd::from_array(std::array::from_fn(|i| left % right[i]));
            let actual = left % Simd::from_array(right);

            assert_float_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for (left, mut right) in fuzz_iter::<(T, [T; N])>() {
            for right in &mut right {
                if *right == 0 {
                    *right = 3;
                }
            }

            let expected = Simd::from_array(std::array::from_fn(|i| left.wrapping_rem(right[i])));
            let actual = left % Simd::from_array(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_shl() {
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                #[allow(clippy::unnecessary_cast)]
                left[i].wrapping_shl(right[i] as u32)
            }));
            let actual = Simd::from_array(left) << Simd::from_array(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_shl_scalar() {
    for_simd_types!(|T: Integer, N| {
        for (left, right) in fuzz_iter::<([T; N], i32)>() {
            let expected =
                Simd::from_array(std::array::from_fn(|i| left[i].wrapping_shl(right as u32)));

            for actual in [
                Simd::from_array(left) << right as i8,
                Simd::from_array(left) << right as u8,
                Simd::from_array(left) << right as i16,
                Simd::from_array(left) << right as u16,
                Simd::from_array(left) << right,
                Simd::from_array(left) << right as u32,
                Simd::from_array(left) << right as i64,
                Simd::from_array(left) << right as u64,
                Simd::from_array(left) << right as i128,
                Simd::from_array(left) << right as u128,
                // `simd << isize` and `simd << usize` are missing.
            ] {
                assert_eq!(actual, expected, dbg!(left, right));
            }
        }
    });
}

// `scalar << simd` is missing.

#[test]
fn test_shr() {
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                #[allow(clippy::unnecessary_cast)]
                left[i].wrapping_shr(right[i] as u32)
            }));
            let actual = Simd::from_array(left) >> Simd::from_array(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_shr_scalar() {
    for_simd_types!(|T: Integer, N| {
        for (left, right) in fuzz_iter::<([T; N], i32)>() {
            let expected =
                Simd::from_array(std::array::from_fn(|i| left[i].wrapping_shr(right as u32)));

            for actual in [
                Simd::from_array(left) >> right as i8,
                Simd::from_array(left) >> right as u8,
                Simd::from_array(left) >> right as i16,
                Simd::from_array(left) >> right as u16,
                Simd::from_array(left) >> right,
                Simd::from_array(left) >> right as u32,
                Simd::from_array(left) >> right as i64,
                Simd::from_array(left) >> right as u64,
                Simd::from_array(left) >> right as i128,
                Simd::from_array(left) >> right as u128,
                // `simd >> isize` and `simd >> usize` are missing.
            ] {
                assert_eq!(actual, expected, dbg!(left, right));
            }
        }
    });
}

// `scalar >> simd` is missing.

#[test]
fn test_bitand() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                T::from_bits(left[i].to_bits() & right[i].to_bits())
            }));
            let actual = Simd::from_array(left) & Simd::from_array(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] & right[i]));
            let actual = Simd::from_array(left) & Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

// `simd & scalar` is missing.

// `scalar & simd` is missing.

#[test]
fn test_bitor() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                T::from_bits(left[i].to_bits() | right[i].to_bits())
            }));
            let actual = Simd::from_array(left) | Simd::from_array(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] | right[i]));
            let actual = Simd::from_array(left) | Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

// `simd | scalar` is missing.

// `scalar | simd` is missing.

#[test]
fn test_bitxor() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                T::from_bits(left[i].to_bits() ^ right[i].to_bits())
            }));
            let actual = Simd::from_array(left) ^ Simd::from_array(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| left[i] ^ right[i]));
            let actual = Simd::from_array(left) ^ Simd::from_array(right);

            assert_eq!(actual, expected);
        }
    });
}

// `simd ^ scalar` is missing.

// `scalar ^ simd` is missing.

#[test]
fn test_simd_eq() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] == right[i] {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_eq(Simd::from_array(right));

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] == right[i] { !0 } else { 0 }
            }));
            let actual = Simd::from_array(left).simd_eq(Simd::from_array(right));

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_eq_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.0;
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] == right {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_eq(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] == right { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_eq(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_ne() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] != right[i] {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_ne(Simd::from_array(right));

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] != right[i] { !0 } else { 0 }
            }));
            let actual = Simd::from_array(left).simd_ne(Simd::from_array(right));

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_ne_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.0;
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] != right {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_ne(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] != right { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_ne(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_lt() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] < right[i] {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_lt(Simd::from_array(right));

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] < right[i] { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_lt(Simd::from_array(right));

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_lt_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.0;
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] < right {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_lt(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] < right { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_lt(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_gt() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] > right[i] {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_gt(Simd::from_array(right));

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] > right[i] { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_gt(Simd::from_array(right));

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_gt_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.0;
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] > right {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_gt(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] > right { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_gt(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_le() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] <= right[i] {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_le(Simd::from_array(right));

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] <= right[i] { !0 } else { 0 }
            }));
            let actual = Simd::from_array(left).simd_le(Simd::from_array(right));

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_le_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.0;
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] <= right {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_le(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] <= right { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_le(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_ge() {
    for_simd_types!(|T: Float, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] >= right[i] {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_ge(Simd::from_array(right));

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [left, right] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] >= right[i] { !0 } else { 0 }
            }));
            let actual = Simd::from_array(left).simd_ge(Simd::from_array(right));

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_simd_ge_scalar() {
    for_simd_types!(|T: Float, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5.0;
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if left[i] >= right {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_array(left).simd_ge(right);

            assert_bit_eq!(actual, expected, dbg!(left, right));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for left in fuzz_iter::<[T; N]>() {
            let right = 5;
            let expected =
                Simd::from_array(std::array::from_fn(
                    |i| {
                        if left[i] >= right { !0 } else { 0 }
                    },
                ));
            let actual = Simd::from_array(left).simd_ge(right);

            assert_eq!(actual, expected, dbg!(left, right));
        }
    });
}

#[test]
fn test_bitselect() {
    for_simd_types!(|T: Float, N| {
        for [value, if_true, if_false] in fuzz_iter::<[[T; N]; 3]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                T::from_bits(
                    if_true[i].to_bits() & value[i].to_bits()
                        | if_false[i].to_bits() & !value[i].to_bits(),
                )
            }));
            let actual = Simd::from_array(value)
                .bitselect(Simd::from_array(if_true), Simd::from_array(if_false));

            assert_bit_eq!(actual, expected, dbg!(value, if_true, if_false));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for [value, if_true, if_false] in fuzz_iter::<[[T; N]; 3]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if_true[i] & value[i] | if_false[i] & !value[i]
            }));
            let actual = Simd::from_array(value)
                .bitselect(Simd::from_array(if_true), Simd::from_array(if_false));

            assert_eq!(actual, expected, dbg!(value, if_true, if_false));
        }
    });
}

#[test]
fn test_select() {
    for_simd_types!(|T: Float, N| {
        for (mask, [if_true, if_false]) in fuzz_iter::<([bool; N], [[T; N]; 2])>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if mask[i] { if_true[i] } else { if_false[i] }
            }));
            let actual = Simd::from_array(mask.map(|b| if b { T::from_bits(!0) } else { 0.0 }))
                .select(Simd::from_array(if_true), Simd::from_array(if_false));

            assert_bit_eq!(actual, expected, dbg!(mask, if_true, if_false));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for (mask, [if_true, if_false]) in fuzz_iter::<([bool; N], [[T; N]; 2])>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if mask[i] { if_true[i] } else { if_false[i] }
            }));
            let actual = Simd::from_array(mask.map(|b| if b { !0 } else { 0 }))
                .select(Simd::from_array(if_true), Simd::from_array(if_false));

            assert_eq!(actual, expected, dbg!(mask, if_true, if_false));
        }
    });
}

#[test]
fn test_to_bitmask() {
    for_simd_types!(|T: Float, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = (0..N)
                .map(|i| if mask[i] { 1 << i } else { 0 })
                .fold(0, u64::bitor);
            let actual = Simd::from_array(mask.map(|b| if b { T::from_bits(!0) } else { 0.0 }))
                .to_bitmask() as u64;

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = (0..N)
                .map(|i| if mask[i] { 1 << i } else { 0 })
                .fold(0, u64::bitor);
            #[allow(clippy::unnecessary_cast)]
            let actual = Simd::from_array(mask.map(|b| if b { !0 } else { 0 })).to_bitmask() as u64;

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
}

#[test]
fn test_from_bitmask() {
    for_simd_types!(|T: Float, N| {
        for bitmask in fuzz_iter::<u64>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if bitmask & (1 << i) != 0 {
                    T::from_bits(!0)
                } else {
                    0.0
                }
            }));
            let actual = Simd::from_bitmask(bitmask as _);

            assert_bit_eq!(actual, expected, dbg!(bitmask));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for bitmask in fuzz_iter::<u64>() {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                if bitmask & (1 << i) != 0 { !0 } else { 0 }
            }));
            let actual = Simd::from_bitmask(bitmask as _);

            assert_eq!(actual, expected, dbg!(bitmask));
        }
    });
}

#[test]
fn test_any() {
    for_simd_types!(|T: Float, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = mask.into_iter().any(core::convert::identity);
            let actual =
                Simd::from_array(mask.map(|b| if b { T::from_bits(!0) } else { 0.0 })).any();

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = mask.into_iter().any(core::convert::identity);
            let actual = Simd::from_array(mask.map(|b| if b { !0 } else { 0 })).any();

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
}

#[test]
fn test_all() {
    for_simd_types!(|T: Float, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = mask.into_iter().all(core::convert::identity);
            let actual =
                Simd::from_array(mask.map(|b| if b { T::from_bits(!0) } else { 0.0 })).all();

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = mask.into_iter().all(core::convert::identity);
            let actual = Simd::from_array(mask.map(|b| if b { !0 } else { 0 })).all();

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
}

#[test]
fn test_none() {
    for_simd_types!(|T: Float, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = !mask.into_iter().any(core::convert::identity);
            let actual =
                Simd::from_array(mask.map(|b| if b { T::from_bits(!0) } else { 0.0 })).none();

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
    for_simd_types!(|T: Integer, N| {
        for mask in fuzz_iter::<[bool; N]>() {
            let expected = !mask.into_iter().any(core::convert::identity);
            let actual = Simd::from_array(mask.map(|b| if b { !0 } else { 0 })).none();

            assert_eq!(actual, expected, dbg!(mask));
        }
    });
}

#[test]
fn test_replace_const() {
    // Due to limitations in const generics, this cannot be done with
    // `for_simd_types`.

    macro_rules! test_indices {
    ($T:ident, $N:literal, $Simd:ident, [$($INDEX:literal),*]) => {
      for (simd, value) in fuzz_iter::<($Simd, $T)>() {$(
        let expected = {
          let mut result = simd;
          result.as_mut_array()[$INDEX] = value;
          result
        };
        let actual = simd.replace_const::<$INDEX>(value);

        assert_eq!(
          expected,
          actual,
          "\n     T: {T}\n     N: {N}\n INDEX: {INDEX}\n  simd: {simd}\n value: {value}",
          T = stringify!($T),
          N = $N,
          INDEX = $INDEX,
        );
      )*}
    };
  }

    macro_rules! test_type {
        ($T:ident, 2, $Simd:ident) => {
            test_indices!($T, 2, $Simd, [0, 1]);
        };
        ($T:ident, 4, $Simd:ident) => {
            test_indices!($T, 4, $Simd, [0, 1, 2, 3]);
        };
        ($T:ident, 8, $Simd:ident) => {
            test_indices!($T, 8, $Simd, [0, 1, 2, 3, 4, 5, 6, 7]);
        };
        ($T:ident, 16, $Simd:ident) => {
            test_indices!(
                $T,
                16,
                $Simd,
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            );
        };
        ($T:ident, 32, $Simd:ident) => {
            test_indices!(
                $T,
                32,
                $Simd,
                [
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31
                ]
            );
        };
        ($T:ident, 64, $Simd:ident) => {
            test_indices!(
                $T,
                64,
                $Simd,
                [
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
                    42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                    62, 63
                ]
            );
        };
    }
    test_type!(u8, 16, u8x16);
    test_type!(u8, 32, u8x32);
    test_type!(u8, 64, u8x64);
    test_type!(u16, 8, u16x8);
    test_type!(u16, 16, u16x16);
    test_type!(u16, 32, u16x32);
    test_type!(u32, 4, u32x4);
    test_type!(u32, 8, u32x8);
    test_type!(u32, 16, u32x16);
    test_type!(u64, 2, u64x2);
    test_type!(u64, 4, u64x4);
    test_type!(u64, 8, u64x8);
}

#[test]
fn test_extract_const() {
    // Due to limitations in const generics, this cannot be done with
    // `for_simd_types`.

    macro_rules! test_indices {
    ($T:ident, $N:literal, $Simd:ident, [$($INDEX:literal),*]) => {
      for simd in fuzz_iter::<$Simd>() {$(
        let expected = simd.to_array()[$INDEX];
        let actual = simd.extract_const::<$INDEX>();

        assert_eq!(
          expected,
          actual,
          "\n     T: {T}\n     N: {N}\n INDEX: {INDEX}\n  simd: {simd}",
          T = stringify!($T),
          N = $N,
          INDEX = $INDEX,
        );
      )*}
    };
  }

    macro_rules! test_type {
        ($T:ident, 2, $Simd:ident) => {
            test_indices!($T, 2, $Simd, [0, 1]);
        };
        ($T:ident, 4, $Simd:ident) => {
            test_indices!($T, 4, $Simd, [0, 1, 2, 3]);
        };
        ($T:ident, 8, $Simd:ident) => {
            test_indices!($T, 8, $Simd, [0, 1, 2, 3, 4, 5, 6, 7]);
        };
        ($T:ident, 16, $Simd:ident) => {
            test_indices!(
                $T,
                16,
                $Simd,
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            );
        };
        ($T:ident, 32, $Simd:ident) => {
            test_indices!(
                $T,
                32,
                $Simd,
                [
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31
                ]
            );
        };
        ($T:ident, 64, $Simd:ident) => {
            test_indices!(
                $T,
                64,
                $Simd,
                [
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
                    42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                    62, 63
                ]
            );
        };
    }
    test_type!(u8, 16, u8x16);
    test_type!(u8, 32, u8x32);
    test_type!(u8, 64, u8x64);
    test_type!(u16, 8, u16x8);
    test_type!(u16, 16, u16x16);
    test_type!(u16, 32, u16x32);
    test_type!(u32, 4, u32x4);
    test_type!(u32, 8, u32x8);
    test_type!(u32, 16, u32x16);
    test_type!(u64, 2, u64x2);
    test_type!(u64, 4, u64x4);
    test_type!(u64, 8, u64x8);
}

#[test]
fn test_shuffle() {
    for_simd_types!(|T, N| {
        // The values themselves do not matter here, as long as each lane is
        // different
        let simd = Simd::from_array(std::array::from_fn(|i| (i * 3 + 4) as T));

        for indices in shuffle_indices(1).map(|indices| indices.map(|index| index as Unsigned)) {
            let indices = SimdUnsigned::from_array(indices);
            let zeroing = simd.shuffle_zeroing(indices);
            let wrapping = simd.shuffle_wrapping(indices);
            let actual = simd.shuffle(indices);

            let is_8bit = size_of::<T>() == 1;
            let is_8bitx16 = is_8bit && N == 16;

            if is_8bitx16 {
                // `i/u8x16` make the most guarantees

                let high_bit_set = cast::<SimdSigned, Simd>(indices.cast_signed().is_negative());

                assert!(
                    high_bit_set
                        .select(
                            actual.simd_eq(zeroing),
                            actual.simd_eq(zeroing) | actual.simd_eq(wrapping),
                        )
                        .all()
                );
            } else if is_8bit {
                // All other 8-bit types also make additional guarantees

                assert!((actual.simd_eq(zeroing) | actual.simd_eq(wrapping)).all());
            } else {
                let overflow = cast::<SimdUnsigned, Simd>(indices.simd_ge(N as Unsigned));

                assert!((actual.simd_eq(zeroing) | overflow).all());
            }
        }
    });
}

#[test]
fn test_shuffle_const_n2() {
    let array = [21, 32];
    let simd = u64x2::from_array(array);

    // All permutations must be tested and there does not seem to be a nicer to do
    // this
    macro_rules! permutations {
        ($([$I0:literal, $I1:literal]),* $(,)?) => {$(
            assert_eq!(
                simd.shuffle_consts::<$I0, $I1>(),
                u64x2::from_array([array[$I0], array[$I1]])
            );
        )*};
        ($([$I0:literal]),* $(,)?) => {
            permutations!($(
                [$I0, 0],
                [$I0, 1],
            )*);
        };
    }
    permutations!([0], [1]);
}

#[test]
fn test_shuffle_const_n4() {
    let array = [21, 32, 43, 54];
    let simd = u32x4::from_array(array);

    // All permutations must be tested and there does not seem to be a nicer to do
    // this
    macro_rules! permutations {
    ($([$I0:literal, $I1:literal, $I2:literal, $I3:literal]),* $(,)?) => {$(
      assert_eq!(
        simd.shuffle_consts::<$I0, $I1, $I2, $I3>(),
        u32x4::from_array([array[$I0], array[$I1], array[$I2], array[$I3]])
      );
    )*};
    ($([$I0:literal, $I1:literal, $I2:literal]),* $(,)?) => {
      permutations!($(
        [$I0, $I1, $I2, 0],
        [$I0, $I1, $I2, 1],
        [$I0, $I1, $I2, 2],
        [$I0, $I1, $I2, 3],
      )*);
    };
    ($([$I0:literal, $I1:literal]),* $(,)?) => {
      permutations!($(
        [$I0, $I1, 0],
        [$I0, $I1, 1],
        [$I0, $I1, 2],
        [$I0, $I1, 3],
      )*);
    };
    ($([$I0:literal]),* $(,)?) => {
      permutations!($(
        [$I0, 0],
        [$I0, 1],
        [$I0, 2],
        [$I0, 3],
      )*);
    };
  }
    permutations!([0], [1], [2], [3]);
}

#[test]
fn test_shuffle_const_n4_64bit() {
    let array = [21, 32, 43, 54];
    let simd = u64x4::from_array(array);

    // All permutations must be tested and there does not seem to be a nicer to do
    // this
    macro_rules! permutations {
    ($([$I0:literal, $I1:literal, $I2:literal, $I3:literal]),* $(,)?) => {$(
      assert_eq!(
        simd.shuffle_consts::<$I0, $I1, $I2, $I3>(),
        u64x4::from_array([array[$I0], array[$I1], array[$I2], array[$I3]])
      );
    )*};
    ($([$I0:literal, $I1:literal, $I2:literal]),* $(,)?) => {
      permutations!($(
        [$I0, $I1, $I2, 0],
        [$I0, $I1, $I2, 1],
        [$I0, $I1, $I2, 2],
        [$I0, $I1, $I2, 3],
      )*);
    };
    ($([$I0:literal, $I1:literal]),* $(,)?) => {
      permutations!($(
        [$I0, $I1, 0],
        [$I0, $I1, 1],
        [$I0, $I1, 2],
        [$I0, $I1, 3],
      )*);
    };
    ($([$I0:literal]),* $(,)?) => {
      permutations!($(
        [$I0, 0],
        [$I0, 1],
        [$I0, 2],
        [$I0, 3],
      )*);
    };
  }
    permutations!([0], [1], [2], [3]);

    let signed = i64x4::from_array([-11, 22, -33, 44]);
    assert_eq!(
        signed.shuffle_consts::<3, 0, 2, 1>(),
        i64x4::from_array([44, -11, -33, 22])
    );
    assert_eq!(
        signed.shuffle_consts::<2, 2, 0, 0>(),
        i64x4::from_array([-33, -33, -11, -11])
    );

    let float_bits = [
        (-0.0f64).to_bits(),
        0x7ff8_0000_0000_1234,
        1.5f64.to_bits(),
        0,
    ];
    let floats = f64x4::from_bits(u64x4::from_array(float_bits));
    assert_eq!(
        floats.shuffle_consts::<1, 0, 1, 2>().to_bits().to_array(),
        [float_bits[1], float_bits[0], float_bits[1], float_bits[2]]
    );
}

#[test]
fn test_shuffle_const_n8() {
    let array = [21, 32, 43, 54, 65, 76, 1 << 31, u32::MAX];
    let simd = u32x8::from_array(array);

    macro_rules! permutations {
        ($([$($index:literal),+]),+ $(,)?) => {$(
            assert_eq!(
                simd.shuffle_consts::<$($index),+>().to_array(),
                [$(array[$index]),+],
                "indices {:?}", [$($index),+],
            );
            // Floats don't share the integer code on every target.
            assert_eq!(
                f32x8::from_bits(simd).shuffle_consts::<$($index),+>().to_bits().to_array(),
                [$(array[$index]),+],
                "float indices {:?}", [$($index),+],
            );
        )+};
    }
    permutations!(
        // Identity.
        [0, 1, 2, 3, 4, 5, 6, 7],
        // AVX2 vpshufd: apply the same shuffle to both halves.
        [3, 0, 3, 1, 7, 4, 7, 5],
        [1, 0, 3, 2, 5, 4, 7, 6],
        // AVX2 vpermq: move whole 64-bit pairs.
        [6, 7, 2, 3, 4, 5, 0, 1],
        [4, 5, 6, 7, 0, 1, 2, 3],
        [0, 1, 0, 1, 0, 1, 0, 1],
        // Almost a vpshufd or a vpermq, but one lane differs.
        [3, 0, 3, 1, 7, 4, 7, 6],
        [6, 7, 2, 3, 4, 5, 0, 0],
        // Broadcasts.
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2, 2, 2, 2],
        [3, 3, 3, 3, 3, 3, 3, 3],
        [4, 4, 4, 4, 4, 4, 4, 4],
        [5, 5, 5, 5, 5, 5, 5, 5],
        [6, 6, 6, 6, 6, 6, 6, 6],
        [7, 7, 7, 7, 7, 7, 7, 7],
        // Rotations.
        [1, 2, 3, 4, 5, 6, 7, 0],
        [2, 3, 4, 5, 6, 7, 0, 1],
        [3, 4, 5, 6, 7, 0, 1, 2],
        [5, 6, 7, 0, 1, 2, 3, 4],
        [6, 7, 0, 1, 2, 3, 4, 5],
        [7, 0, 1, 2, 3, 4, 5, 6],
        // Reverse, interleave, deinterleave and transpose.
        [7, 6, 5, 4, 3, 2, 1, 0],
        [0, 4, 1, 5, 2, 6, 3, 7],
        [0, 2, 4, 6, 1, 3, 5, 7],
        [0, 4, 2, 6, 1, 5, 3, 7],
        // Each half from a single different half.
        [7, 5, 6, 4, 2, 0, 3, 1],
        // Fixed pseudo-random selections.
        [6, 3, 0, 6, 1, 7, 4, 1],
        [5, 5, 2, 3, 7, 1, 0, 6],
        [2, 4, 2, 7, 0, 6, 1, 4],
        [7, 4, 5, 1, 6, 1, 3, 0],
        [1, 2, 2, 0, 5, 7, 7, 4],
        [3, 6, 3, 4, 0, 3, 5, 2],
        [4, 2, 3, 5, 4, 4, 6, 7],
        [6, 0, 7, 3, 4, 2, 6, 5],
    );

    let signed = i32x8::from_array([-11, 22, -33, 44, -55, 66, i32::MIN, 88]);
    assert_eq!(
        signed.shuffle_consts::<6, 3, 1, 4, 0, 6, 5, 2>(),
        i32x8::from_array([i32::MIN, 44, 22, -55, -11, i32::MIN, 66, -33])
    );

    let float_bits = [
        (-0.0f32).to_bits(),
        0x7fc0_1234,
        1.5f32.to_bits(),
        0,
        2.0f32.to_bits(),
        (-3.0f32).to_bits(),
        f32::INFINITY.to_bits(),
        0xffc0_5678,
    ];
    let floats = f32x8::from_bits(u32x8::from_array(float_bits));
    assert_eq!(
        floats
            .shuffle_consts::<7, 0, 1, 3, 6, 1, 0, 5>()
            .to_bits()
            .to_array(),
        [7, 0, 1, 3, 6, 1, 0, 5].map(|i: usize| float_bits[i])
    );
}

#[test]
fn test_shuffle_const_n8_16bit() {
    let array = [
        0x0123,
        0x2345,
        0x4567,
        0x6789,
        0x89ab,
        0xabcd,
        0xcdef,
        u16::MAX,
    ];
    let simd = u16x8::from_array(array);

    macro_rules! permutations {
        ($([$($index:literal),+]),+ $(,)?) => {$(
            assert_eq!(
                simd.shuffle_consts::<$($index),+>().to_array(),
                [$(array[$index]),+],
                "indices {:?}", [$($index),+],
            );
        )+};
    }
    permutations!(
        // Identity.
        [0, 1, 2, 3, 4, 5, 6, 7],
        // General pair move (NEON table lookup).
        [6, 7, 2, 3, 6, 7, 0, 1],
        // NEON pair broadcasts, reverse, zips, unzips, and transposes.
        [2, 3, 2, 3, 2, 3, 2, 3],
        [4, 5, 4, 5, 4, 5, 4, 5],
        [6, 7, 6, 7, 6, 7, 6, 7],
        [0, 1, 0, 1, 0, 1, 0, 1],
        [2, 3, 0, 1, 6, 7, 4, 5],
        [0, 1, 0, 1, 2, 3, 2, 3],
        [4, 5, 4, 5, 6, 7, 6, 7],
        [0, 1, 4, 5, 0, 1, 4, 5],
        [2, 3, 6, 7, 2, 3, 6, 7],
        [0, 1, 0, 1, 4, 5, 4, 5],
        [2, 3, 2, 3, 6, 7, 6, 7],
        // Broadcasts.
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2, 2, 2, 2],
        [3, 3, 3, 3, 3, 3, 3, 3],
        [4, 4, 4, 4, 4, 4, 4, 4],
        [5, 5, 5, 5, 5, 5, 5, 5],
        [6, 6, 6, 6, 6, 6, 6, 6],
        [7, 7, 7, 7, 7, 7, 7, 7],
        // Rotations, including those that move whole pairs.
        [1, 2, 3, 4, 5, 6, 7, 0],
        [2, 3, 4, 5, 6, 7, 0, 1],
        [3, 4, 5, 6, 7, 0, 1, 2],
        [4, 5, 6, 7, 0, 1, 2, 3],
        [5, 6, 7, 0, 1, 2, 3, 4],
        [6, 7, 0, 1, 2, 3, 4, 5],
        [7, 0, 1, 2, 3, 4, 5, 6],
        // Zips, unzips, and transposes.
        [0, 0, 1, 1, 2, 2, 3, 3],
        [4, 4, 5, 5, 6, 6, 7, 7],
        [0, 2, 4, 6, 0, 2, 4, 6],
        [1, 3, 5, 7, 1, 3, 5, 7],
        [0, 0, 2, 2, 4, 4, 6, 6],
        [1, 1, 3, 3, 5, 5, 7, 7],
        // Reverse within 64-bit and 32-bit groups.
        [3, 2, 1, 0, 7, 6, 5, 4],
        [1, 0, 3, 2, 5, 4, 7, 6],
        // Shuffle only the low or only the high half.
        [3, 0, 3, 1, 4, 5, 6, 7],
        [0, 1, 2, 3, 7, 4, 7, 5],
        // General selection.
        [6, 3, 0, 6, 1, 7, 4, 1],
    );

    let signed = i16x8::from_array([-11, 22, -33, 44, -55, 66, i16::MIN, 88]);
    assert_eq!(
        signed.shuffle_consts::<6, 3, 1, 4, 0, 6, 5, 2>(),
        i16x8::from_array([i16::MIN, 44, 22, -55, -11, i16::MIN, 66, -33])
    );
}

#[test]
fn test_shuffle_const_n16_8bit() {
    let array = [
        0x01,
        0x12,
        0x23,
        0x34,
        0x45,
        0x56,
        0x67,
        0x78,
        0x89,
        0x9a,
        0xab,
        0xbc,
        0xcd,
        0xde,
        0xef,
        u8::MAX,
    ];
    let simd = u8x16::from_array(array);

    macro_rules! permutations {
        ($([$($index:literal),+]),+ $(,)?) => {$(
            assert_eq!(
                simd.shuffle_consts::<$($index),+>().to_array(),
                [$(array[$index]),+],
                "indices {:?}", [$($index),+],
            );
        )+};
    }
    permutations!(
        // Identity.
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        // Broadcasts.
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
        [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
        [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6],
        [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
        [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9],
        [
            10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10
        ],
        [
            11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11
        ],
        [
            12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12
        ],
        [
            13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13
        ],
        [
            14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14
        ],
        [
            15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15
        ],
        // Rotations.
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0],
        [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1],
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2],
        [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3],
        [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4],
        [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5],
        [7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6],
        [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
        [9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8],
        [10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        [14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        // Zips, unzips, and transposes.
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
        [8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15],
        [0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14],
        [1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15],
        [0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14],
        [1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15],
        // Reverse within 64-bit, 32-bit, and 16-bit groups.
        [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8],
        [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12],
        [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14],
        // Full reverse and general selection.
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [13, 7, 0, 13, 1, 15, 4, 1, 8, 3, 14, 2, 12, 6, 5, 10],
    );

    let signed = i8x16::from_array([
        -11,
        22,
        -33,
        44,
        -55,
        66,
        i8::MIN,
        88,
        99,
        -100,
        101,
        -102,
        103,
        -104,
        105,
        i8::MAX,
    ]);
    assert_eq!(
        signed.shuffle_consts::<6, 3, 15, 4, 0, 6, 5, 2, 13, 8, 9, 7, 1, 10, 12, 11>(),
        i8x16::from_array([
            i8::MIN,
            44,
            i8::MAX,
            -55,
            -11,
            i8::MIN,
            66,
            -33,
            -104,
            99,
            -100,
            88,
            22,
            101,
            103,
            -102,
        ])
    );
}

#[test]
fn test_shuffle_const_n16_16bit() {
    let array = [
        0x0102,
        0x1234,
        0x2345,
        0x3456,
        0x4567,
        0x5678,
        0x6789,
        0x789a,
        0x89ab,
        0x9abc,
        0xabcd,
        0xbcde,
        0xcdef,
        0xdef0,
        0xef01,
        u16::MAX,
    ];
    let simd = u16x16::from_array(array);

    macro_rules! permutations {
        ($([$($index:literal),+]),+ $(,)?) => {$(
            assert_eq!(
                simd.shuffle_consts::<$($index),+>().to_array(),
                [$(array[$index]),+],
                "indices {:?}", [$($index),+],
            );
        )+};
    }
    permutations!(
        // Identity.
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        // Swap halves.
        [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
        // Broadcast from the low half.
        [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        // Broadcast from the high half.
        [
            11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11
        ],
        // Select both outputs from the low half.
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
        // Select both outputs from the high half.
        [8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15],
        // Permute each half independently.
        [3, 2, 1, 0, 7, 6, 5, 4, 10, 11, 12, 13, 14, 15, 8, 9],
        // Repeat and omit lanes within each half.
        [3, 6, 1, 3, 7, 5, 2, 6, 12, 9, 14, 11, 9, 15, 15, 8],
        // Reverse all lanes.
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        // Reverse within each half.
        [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8],
        // Rotate left by one lane.
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0],
        // Rotate right by one lane.
        [15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        // Zip the two halves.
        [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15],
        // Unzip even and odd lanes.
        [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15],
        // Use the low half and a mixed half.
        [0, 1, 2, 3, 4, 5, 6, 7, 13, 7, 0, 13, 1, 15, 4, 1],
        // Use a mixed half and the high half.
        [13, 7, 0, 13, 1, 15, 4, 1, 8, 9, 10, 11, 12, 13, 14, 15],
        // Use both halves with repeated indices.
        [13, 7, 0, 13, 1, 15, 4, 1, 8, 3, 14, 2, 12, 6, 5, 10],
    );

    let signed = i16x16::from_array([
        -11,
        22,
        -33,
        44,
        -55,
        66,
        i16::MIN,
        88,
        99,
        -100,
        101,
        -102,
        103,
        -104,
        105,
        i16::MAX,
    ]);
    assert_eq!(
        signed.shuffle_consts::<6, 3, 15, 4, 0, 6, 5, 2, 13, 8, 9, 7, 1, 10, 12, 11>(),
        i16x16::from_array([
            i16::MIN,
            44,
            i16::MAX,
            -55,
            -11,
            i16::MIN,
            66,
            -33,
            -104,
            99,
            -100,
            88,
            22,
            101,
            103,
            -102,
        ])
    );
}

#[test]
fn test_shuffle_const_n32_8bit() {
    let array = core::array::from_fn::<_, 32, _>(|i| (i as u8).wrapping_mul(0x11));
    let simd = u8x32::from_array(array);

    macro_rules! permutations {
        ($([$($index:literal),+]),+; [$($signed_index:literal),+] $(,)?) => {
            $(
                assert_eq!(
                    simd.shuffle_consts::<$($index),+>().to_array(),
                    [$(array[$index]),+],
                    "indices {:?}", [$($index),+],
                );
            )+

            let signed = array.map(|lane| lane as i8);
            assert_eq!(
                i8x32::from_array(signed).shuffle_consts::<$($signed_index),+>().to_array(),
                [$(signed[$signed_index]),+],
                "indices {:?}", [$($signed_index),+],
            );
        };
    }
    permutations!(
        // Identity.
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        ],
        // Within one half.
        [
            3, 1, 0, 2, 6, 4, 7, 5, 12, 9, 14, 11, 9, 15, 15, 8,
            19, 17, 16, 18, 22, 20, 23, 21, 28, 25, 30, 27, 25, 31, 31, 24
        ],
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            3, 1, 0, 2, 6, 4, 7, 5, 12, 9, 14, 11, 9, 15, 15, 8
        ],
        [
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
            19, 17, 16, 18, 22, 20, 23, 21, 28, 25, 30, 27, 25, 31, 31, 24
        ],
        // Across halves.
        [
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        ],
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            2, 16, 31, 5, 5, 27, 0, 17, 21, 7, 6, 29, 4, 10, 1, 17
        ],
        [
            18, 0, 15, 21, 21, 11, 16, 1, 5, 23, 22, 13, 20, 26, 17, 1,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        ],
        // Broadcasts.
        [
            3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
        ],
        [
            27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27,
            27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27
        ],
        [
            15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
            16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16
        ],
        // Rotations.
        [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0
        ],
        [
            11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
            27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
        ],
        [
            31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
        ],
        // Reverse.
        [
            31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
        ],
        [
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16
        ],
        // Zip, unzip, and transpose.
        [
            0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23,
            8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31
        ],
        [
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31
        ],
        [
            0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30,
            1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31
        ],
        // Pseudo-random.
        [
            2, 16, 31, 5, 5, 27, 0, 17, 21, 7, 6, 29, 4, 10, 1, 17,
            1, 17, 26, 20, 13, 22, 23, 5, 1, 16, 11, 21, 21, 15, 0, 18
        ];
        // Signed.
        [
            18, 0, 15, 21, 21, 11, 16, 1, 5, 23, 22, 13, 20, 26, 17, 1,
            2, 16, 31, 5, 5, 27, 0, 17, 21, 7, 6, 29, 4, 10, 1, 17
        ],
    );
}

#[test]
fn test_shuffle_const_n32_16bit() {
    let array = core::array::from_fn::<_, 32, _>(|i| (i as u16).wrapping_mul(0x1235));
    let simd = u16x32::from_array(array);

    macro_rules! permutations {
        ($([$($index:literal),+ $(,)?]),+; [$($signed_index:literal),+ $(,)?] $(,)?) => {
            $(
                assert_eq!(
                    simd.shuffle_consts::<$($index),+>().to_array(),
                    [$(array[$index]),+],
                    "indices {:?}", [$($index),+],
                );
            )+

            let signed = array.map(|lane| lane as i16);
            assert_eq!(
                i16x32::from_array(signed).shuffle_consts::<$($signed_index),+>().to_array(),
                [$(signed[$signed_index]),+],
                "indices {:?}", [$($signed_index),+],
            );
        };
    }
    permutations!(
        // Identity.
        [
            0, 1, 2, 3, 4, 5, 6, 7,
            8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31,
        ],
        // Swap halves.
        [
            16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31,
            0, 1, 2, 3, 4, 5, 6, 7,
            8, 9, 10, 11, 12, 13, 14, 15,
        ],
        // Broadcast from the low half.
        [
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
        ],
        // Broadcast from the high half.
        [
            27, 27, 27, 27, 27, 27, 27, 27,
            27, 27, 27, 27, 27, 27, 27, 27,
            27, 27, 27, 27, 27, 27, 27, 27,
            27, 27, 27, 27, 27, 27, 27, 27,
        ],
        // Broadcast each half.
        [
            15, 15, 15, 15, 15, 15, 15, 15,
            15, 15, 15, 15, 15, 15, 15, 15,
            16, 16, 16, 16, 16, 16, 16, 16,
            16, 16, 16, 16, 16, 16, 16, 16,
        ],
        // Select both halves from the low half.
        [
            0, 1, 2, 3, 4, 5, 6, 7,
            8, 9, 10, 11, 12, 13, 14, 15,
            3, 1, 9, 2, 6, 12, 7, 5,
            12, 1, 14, 11, 9, 15, 15, 8,
        ],
        // Select both halves from the high half.
        [
            16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31,
            19, 17, 25, 18, 22, 28, 23, 21,
            28, 17, 30, 27, 25, 31, 31, 24,
        ],
        // Permute within each quarter.
        [
            3, 1, 0, 2, 6, 4, 7, 5,
            12, 9, 14, 11, 9, 15, 15, 8,
            19, 17, 16, 18, 22, 20, 23, 21,
            28, 25, 30, 27, 25, 31, 31, 24,
        ],
        // Reverse all lanes.
        [
            31, 30, 29, 28, 27, 26, 25, 24,
            23, 22, 21, 20, 19, 18, 17, 16,
            15, 14, 13, 12, 11, 10, 9, 8,
            7, 6, 5, 4, 3, 2, 1, 0,
        ],
        // Reverse within each half.
        [
            15, 14, 13, 12, 11, 10, 9, 8,
            7, 6, 5, 4, 3, 2, 1, 0,
            31, 30, 29, 28, 27, 26, 25, 24,
            23, 22, 21, 20, 19, 18, 17, 16,
        ],
        // Rotate left by one lane.
        [
            1, 2, 3, 4, 5, 6, 7, 8,
            9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24,
            25, 26, 27, 28, 29, 30, 31, 0,
        ],
        // Rotate left by eleven lanes.
        [
            11, 12, 13, 14, 15, 16, 17, 18,
            19, 20, 21, 22, 23, 24, 25, 26,
            27, 28, 29, 30, 31, 0, 1, 2,
            3, 4, 5, 6, 7, 8, 9, 10,
        ],
        // Rotate right by one lane.
        [
            31, 0, 1, 2, 3, 4, 5, 6,
            7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 21, 22,
            23, 24, 25, 26, 27, 28, 29, 30,
        ],
        // Zip halves.
        [
            0, 16, 1, 17, 2, 18, 3, 19,
            4, 20, 5, 21, 6, 22, 7, 23,
            8, 24, 9, 25, 10, 26, 11, 27,
            12, 28, 13, 29, 14, 30, 15, 31,
        ],
        // Unzip even and odd lanes.
        [
            0, 2, 4, 6, 8, 10, 12, 14,
            16, 18, 20, 22, 24, 26, 28, 30,
            1, 3, 5, 7, 9, 11, 13, 15,
            17, 19, 21, 23, 25, 27, 29, 31,
        ],
        // Transpose halves.
        [
            0, 16, 2, 18, 4, 20, 6, 22,
            8, 24, 10, 26, 12, 28, 14, 30,
            1, 17, 3, 19, 5, 21, 7, 23,
            9, 25, 11, 27, 13, 29, 15, 31,
        ],
        // Pseudo-random across all quarters.
        [
            2, 16, 31, 5, 11, 27, 0, 17,
            21, 7, 6, 29, 4, 10, 1, 17,
            1, 17, 26, 20, 13, 22, 23, 5,
            1, 16, 11, 21, 28, 15, 0, 18,
        ];
        // Signed.
        [
            18, 0, 15, 21, 21, 11, 31, 1,
            5, 23, 22, 13, 20, 26, 17, 1,
            2, 16, 31, 5, 5, 27, 0, 17,
            21, 7, 6, 29, 4, 10, 1, 17,
        ],
    );
}

#[test]
fn test_shuffle_const_n8_64bit() {
    let array = [21, 32, 43, 54, 65, 76, 1 << 63, u64::MAX];
    let simd = u64x8::from_array(array);

    macro_rules! permutations {
        ($([$($index:literal),+]),+ $(,)?) => {$(
            assert_eq!(
                simd.shuffle_consts::<$($index),+>().to_array(),
                [$(array[$index]),+],
                "indices {:?}", [$($index),+],
            );
        )+};
    }
    permutations!(
        // Identity.
        [0, 1, 2, 3, 4, 5, 6, 7],
        // AVX-512 vpermilpd: select within each 128-bit pair.
        [1, 0, 3, 2, 5, 4, 7, 6],
        [0, 0, 3, 3, 5, 4, 6, 7],
        // AVX-512 vshufi64x2: move whole pairs.
        [6, 7, 2, 3, 4, 5, 0, 1],
        // AVX-512 vpermq: repeat a four-lane shuffle.
        [3, 0, 3, 1, 7, 4, 7, 5],
        // Without AVX-512: independently shuffle the two source halves.
        [3, 1, 2, 0, 6, 4, 7, 5],
        // AVX2 mixed-source 128-bit pair picks.
        [0, 1, 4, 5, 6, 7, 2, 3],
        // AVX2 low/high unpacks in both operand orders.
        [0, 4, 2, 6, 5, 1, 7, 3],
        [4, 0, 6, 2, 1, 5, 3, 7],
        // AVX2 permute plus blend.
        [4, 1, 6, 3, 0, 5, 2, 7],
        // Without AVX2: same-source and two-source 128-bit pair selectors.
        [0, 0, 3, 2, 4, 5, 7, 7],
        [0, 4, 2, 5, 7, 0, 3, 5],
        // General selections.
        [7, 6, 5, 4, 3, 2, 1, 0],
        // Broadcasts.
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2, 2, 2, 2],
        [3, 3, 3, 3, 3, 3, 3, 3],
        [4, 4, 4, 4, 4, 4, 4, 4],
        [5, 5, 5, 5, 5, 5, 5, 5],
        [6, 6, 6, 6, 6, 6, 6, 6],
        [7, 7, 7, 7, 7, 7, 7, 7],
        // Rotations, including the four-lane half swap.
        [1, 2, 3, 4, 5, 6, 7, 0],
        [2, 3, 4, 5, 6, 7, 0, 1],
        [3, 4, 5, 6, 7, 0, 1, 2],
        [4, 5, 6, 7, 0, 1, 2, 3],
        [5, 6, 7, 0, 1, 2, 3, 4],
        [6, 7, 0, 1, 2, 3, 4, 5],
        [7, 0, 1, 2, 3, 4, 5, 6],
        // Duplicate each half in order.
        [0, 1, 2, 3, 0, 1, 2, 3],
        [4, 5, 6, 7, 4, 5, 6, 7],
        // Interleave, deinterleave, and cross-half movement.
        [0, 4, 1, 5, 2, 6, 3, 7],
        [0, 2, 4, 6, 1, 3, 5, 7],
        [0, 1, 2, 4, 3, 5, 6, 7],
        [0, 1, 2, 3, 4, 5, 0, 7],
        [0, 1, 7, 3, 4, 5, 6, 7],
        // Fixed pseudo-random selections.
        [6, 3, 0, 6, 1, 7, 4, 1],
        [5, 5, 2, 3, 7, 1, 0, 6],
        [2, 4, 2, 7, 0, 6, 1, 4],
        [7, 4, 5, 1, 6, 1, 3, 0],
        [1, 2, 2, 0, 5, 7, 7, 4],
        [3, 6, 3, 4, 0, 3, 5, 2],
        [0, 7, 5, 2, 6, 0, 0, 4],
        [4, 2, 3, 5, 4, 4, 6, 7],
        [6, 0, 7, 3, 4, 2, 6, 5],
        [1, 5, 4, 4, 2, 1, 7, 5],
        [6, 1, 6, 0, 3, 5, 5, 2],
        [4, 7, 4, 5, 6, 5, 7, 6],
        [3, 0, 3, 1, 2, 1, 0, 2],
        [0, 5, 6, 4, 2, 4, 3, 7],
        [3, 1, 2, 4, 7, 6, 2, 0],
        [5, 7, 1, 2, 1, 3, 6, 3],
    );

    let signed = i64x8::from_array([-11, 22, -33, 44, -55, 66, i64::MIN, 88]);
    assert_eq!(
        signed.shuffle_consts::<6, 3, 1, 4, 0, 6, 5, 2>(),
        i64x8::from_array([i64::MIN, 44, 22, -55, -11, i64::MIN, 66, -33])
    );

    let float_bits = [
        (-0.0f64).to_bits(),
        0x7ff8_0000_0000_1234,
        1.5f64.to_bits(),
        0,
        2.0f64.to_bits(),
        (-3.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        0xfff8_0000_0000_5678,
    ];
    let floats = f64x8::from_bits(u64x8::from_array(float_bits));
    assert_eq!(
        floats
            .shuffle_consts::<7, 0, 1, 3, 6, 1, 0, 5>()
            .to_bits()
            .to_array(),
        [
            float_bits[7],
            float_bits[0],
            float_bits[1],
            float_bits[3],
            float_bits[6],
            float_bits[1],
            float_bits[0],
            float_bits[5],
        ]
    );
}

#[test]
fn test_shuffle_zeroing() {
    for_simd_types!(|T, N| {
        // The values themselves do not matter here, as long as each lane is
        // different
        let simd = Simd::from_array(std::array::from_fn(|i| (i * 3 + 4) as T));

        for indices in shuffle_indices(1).map(|indices| indices.map(|index| index as Unsigned)) {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                simd.as_array()
                    .get(indices[i] as usize)
                    .copied()
                    .unwrap_or_default()
            }));
            let actual = simd.shuffle_zeroing(SimdUnsigned::from_array(indices));

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_shuffle_wrapping() {
    for_simd_types!(|T, N| {
        // The values themselves do not matter here, as long as each lane is
        // different
        let simd = Simd::from_array(std::array::from_fn(|i| (i * 3 + 4) as T));

        for indices in shuffle_indices(1).map(|indices| indices.map(|index| index as Unsigned)) {
            let expected = Simd::from_array(std::array::from_fn(|i| {
                simd.as_array()[indices[i] as usize % N]
            }));
            let actual = simd.shuffle_wrapping(SimdUnsigned::from_array(indices));

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_array_shuffle() {
    macro_rules! test_inputs {
        ($INPUTS:literal) => {
            for_simd_types!(|T, N| {
                // The values themselves do not matter here, as long as each lane is
                // different
                let simd: [Simd; $INPUTS] = std::array::from_fn(|input| {
                    Simd::from_array(std::array::from_fn(|lane| {
                        ((input * N + lane) * 3 + 4) as T
                    }))
                });

                for indices in
                    shuffle_indices($INPUTS).map(|indices| indices.map(|index| index as Unsigned))
                {
                    let indices = SimdUnsigned::from_array(indices);
                    let zeroing = simd.shuffle_zeroing(indices);
                    let wrapping = simd.shuffle_wrapping(indices);
                    let actual = simd.shuffle(indices);

                    let is_8bit = size_of::<T>() == 1;

                    if is_8bit {
                        // An additional guarantee is made for all 8-bit types

                        assert!((actual.simd_eq(zeroing) | actual.simd_eq(wrapping)).all());
                    } else {
                        let overflow =
                            cast::<SimdUnsigned, Simd>(indices.simd_ge((N * $INPUTS) as Unsigned));

                        assert!((actual.simd_eq(zeroing) | overflow).all());
                    }
                }
            });
        };
    }
    test_inputs!(2);
    test_inputs!(3);
    test_inputs!(4);
}

#[test]
fn test_array_shuffle_zeroing() {
    macro_rules! test_inputs {
        ($INPUTS:literal) => {
            for_simd_types!(|T, N| {
                // The values themselves do not matter here, as long as each lane is
                // different
                let simd: [Simd; $INPUTS] = std::array::from_fn(|input| {
                    Simd::from_array(std::array::from_fn(|lane| {
                        ((input * N + lane) * 3 + 4) as T
                    }))
                });

                for indices in
                    shuffle_indices($INPUTS).map(|indices| indices.map(|index| index as Unsigned))
                {
                    let expected = Simd::from_array(std::array::from_fn(|i| {
                        simd.map(Simd::to_array)
                            .into_iter()
                            .flatten()
                            .nth(indices[i] as usize)
                            .unwrap_or_default()
                    }));
                    let actual = simd.shuffle_zeroing(SimdUnsigned::from_array(indices));

                    assert_eq!(actual, expected);
                }
            });
        };
    }
    test_inputs!(2);
    test_inputs!(3);
    test_inputs!(4);
}

#[test]
fn test_array_shuffle_wrapping() {
    macro_rules! test_inputs {
        ($INPUTS:literal) => {
            for_simd_types!(|T, N| {
                // The values themselves do not matter here, as long as each lane is
                // different
                let simd: [Simd; $INPUTS] = std::array::from_fn(|input| {
                    Simd::from_array(std::array::from_fn(|lane| {
                        ((input * N + lane) * 3 + 4) as T
                    }))
                });

                for indices in
                    shuffle_indices($INPUTS).map(|indices| indices.map(|index| index as Unsigned))
                {
                    let expected = Simd::from_array(std::array::from_fn(|i| {
                        simd.map(Simd::to_array)
                            .into_iter()
                            .flatten()
                            .nth(indices[i] as usize % (N * $INPUTS))
                            .unwrap()
                    }));
                    let actual = simd.shuffle_wrapping(SimdUnsigned::from_array(indices));

                    assert_eq!(actual, expected);
                }
            });
        };
    }
    test_inputs!(2);
    test_inputs!(3);
    test_inputs!(4);
}

/// A helper function for shuffle tests that generates an iterator over indices
/// to test.
///
/// This can wrap indices intentionally, `inputs` (the number of input vectors)
/// is used to compute the total in-bounds index count.
///
/// Its important that this function goes over enough values to catch bugs and
/// edge cases.
fn shuffle_indices<const N: usize>(inputs: usize) -> impl Iterator<Item = [usize; N]> {
    (0..N)
        .map(|offset| std::array::from_fn(|i| i * 3 + offset))
        .chain(fuzz_iter())
        .map(move |indices| {
            indices.map(|index| {
                // We need both in bounds and out of bounds indices, so wrap indices
                // half of the time
                if index & 0b1000 != 0 {
                    index % (N * inputs)
                } else {
                    index
                }
            })
        })
}

#[test]
fn test_transpose() {
    for_simd_types!(|T, N| {
        let array =
            std::array::from_fn(|i| Simd::from_array(std::array::from_fn(|j| (i * 100 + j) as T)));
        let expected =
            std::array::from_fn(|i| Simd::from_array(std::array::from_fn(|j| (j * 100 + i) as T)));
        let actual = Simd::transpose(array);

        assert_eq!(expected, actual);
    });
}

#[test]
fn test_interleave_low() {
    for_simd_types!(|T, N| {
        let a = std::array::from_fn(|i| (i + 1) as T);
        let b = std::array::from_fn(|i| (i + 100) as T);

        let actual = Simd::from_array(a).interleave_low(Simd::from_array(b));
        let expected = Simd::from_array(std::array::from_fn(|i| {
            a.into_iter()
                .zip(b)
                .flat_map(|(a, b)| [a, b])
                .nth(i)
                .unwrap()
        }));

        assert_eq!(actual, expected);
    });
}

#[test]
fn test_interleave_high() {
    for_simd_types!(|T, N| {
        let a = std::array::from_fn(|i| (i + 1) as T);
        let b = std::array::from_fn(|i| (i + 100) as T);

        let actual = Simd::from_array(a).interleave_high(Simd::from_array(b));
        let expected = Simd::from_array(std::array::from_fn(|i| {
            a.into_iter()
                .zip(b)
                .flat_map(|(a, b)| [a, b])
                .skip(N)
                .nth(i)
                .unwrap()
        }));

        assert_eq!(actual, expected);
    });
}

/// Scalar `(add_mul_lo, add_mul_hi)` for one `u32` lane, from the definition.
fn add_mul_reference_u32<const W: u32>(acc: u32, a: u32, b: u32) -> (u32, u32) {
    let mask = u32::MAX >> (32 - W);
    let product = (a & mask) as u64 * (b & mask) as u64;
    (
        acc.wrapping_add((product as u32) & mask),
        acc.wrapping_add((product >> W) as u32),
    )
}

/// Scalar `(add_mul_lo, add_mul_hi)` for one `u64` lane, from the definition.
fn add_mul_reference_u64<const W: u32>(acc: u64, a: u64, b: u64) -> (u64, u64) {
    let mask = u64::MAX >> (64 - W);
    let product = (a & mask) as u128 * (b & mask) as u128;
    (
        acc.wrapping_add((product as u64) & mask),
        acc.wrapping_add((product >> W) as u64),
    )
}

/// Fuzz `add_mul_lo` / `add_mul_hi` for one type against the scalar reference,
/// at each of the given widths.
macro_rules! check_add_mul {
  ($Simd:ident, $reference:ident, [$($W:literal),* $(,)?]) => {
    for [acc, a, b] in fuzz_iter::<[$Simd; 3]>() {
      let (acc_arr, a_arr, b_arr) = (acc.to_array(), a.to_array(), b.to_array());
      $({
        let expected_lo = $Simd::from_array(std::array::from_fn(|i| {
          $reference::<$W>(acc_arr[i], a_arr[i], b_arr[i]).0
        }));
        let expected_hi = $Simd::from_array(std::array::from_fn(|i| {
          $reference::<$W>(acc_arr[i], a_arr[i], b_arr[i]).1
        }));
        let ty = stringify!($Simd);
        assert_eq!(expected_lo, acc.add_mul_lo::<$W>(a, b), "lo at W={} for {ty}", $W);
        assert_eq!(expected_hi, acc.add_mul_hi::<$W>(a, b), "hi at W={} for {ty}", $W);
      })*
    }
  };
}

#[test]
fn test_add_mul_lo() {
    // `add_mul_lo` is inconsistently missing from types.

    // 3*5 = 15; 2^16 mod 2^16 = 0; 3*(2^15+1) mod 2^16 = 2^15+3; MAX+1 wraps.
    let acc = u32x4::from_array([7, 1, 0, u32::MAX]);
    let a = u32x4::from_array([3, 1 << 8, (1 << 15) + 1, 1]);
    let b = u32x4::from_array([5, 1 << 8, 3, 1]);
    assert_eq!(
        u32x4::from_array([22, 1, (1 << 15) + 3, 0]),
        acc.add_mul_lo::<16>(a, b)
    );

    // The same shape one width family up, where 52 is the IFMA width.
    let acc = u64x4::from_array([7, 1, 0, u64::MAX]);
    let a = u64x4::from_array([3, 1 << 30, (1 << 51) + 1, 1]);
    let b = u64x4::from_array([5, 1 << 30, 3, 1]);
    assert_eq!(
        u64x4::from_array([22, 1, (1 << 51) + 3, 0]),
        acc.add_mul_lo::<52>(a, b)
    );
}

#[test]
fn test_add_mul_hi() {
    // `add_mul_hi` is inconsistently missing from types.

    // 15 >> 16 = 0; 2^16 >> 16 = 1; (2^16+2^15+3) >> 16 = 1; 1 >> 16 = 0.
    let acc = u32x4::from_array([7, 1, 0, 9]);
    let a = u32x4::from_array([3, 1 << 8, (1 << 15) + 1, 1]);
    let b = u32x4::from_array([5, 1 << 8, 3, 1]);
    assert_eq!(u32x4::from_array([7, 2, 1, 9]), acc.add_mul_hi::<16>(a, b));

    // 15 >> 52 = 0; 2^60 >> 52 = 256; (2^52+2^51+3) >> 52 = 1; 1 >> 52 = 0.
    let acc = u64x4::from_array([7, 1, 0, 9]);
    let a = u64x4::from_array([3, 1 << 30, (1 << 51) + 1, 1]);
    let b = u64x4::from_array([5, 1 << 30, 3, 1]);
    assert_eq!(
        u64x4::from_array([7, 257, 1, 9]),
        acc.add_mul_hi::<52>(a, b)
    );
}

#[test]
fn test_add_mul_ignores_operand_bits_above_w() {
    // The IFMA instructions truncate their operands, so every backend must too.
    let acc = u32x4::splat(0);
    let a = u32x4::splat((1 << 16) | 7);
    let b = u32x4::splat((u32::MAX ^ ((1 << 16) - 1)) | 5);
    assert_eq!(u32x4::splat(35), acc.add_mul_lo::<16>(a, b));
    assert_eq!(acc, acc.add_mul_hi::<16>(a, b));

    let acc = u64x4::splat(0);
    let a = u64x4::splat((1 << 52) | 7);
    let b = u64x4::splat((u64::MAX ^ ((1 << 52) - 1)) | 5);
    assert_eq!(u64x4::splat(35), acc.add_mul_lo::<52>(a, b));
    assert_eq!(acc, acc.add_mul_hi::<52>(a, b));
}

#[test]
fn test_add_mul_matches_reference() {
    // The widths straddle each implementation's boundaries: the 32-bit types take
    // a native lane multiply up to 16 and go scalar above it, the 64-bit types
    // take a widening multiply up to 32, IFMA at 52, and scalar otherwise.
    check_add_mul!(u32x4, add_mul_reference_u32, [1, 15, 16, 17, 26, 32]);
    check_add_mul!(u32x8, add_mul_reference_u32, [1, 15, 16, 17, 26, 32]);
    check_add_mul!(u32x16, add_mul_reference_u32, [1, 15, 16, 17, 26, 32]);
    check_add_mul!(u64x2, add_mul_reference_u64, [1, 26, 32, 33, 51, 52, 64]);
    check_add_mul!(u64x4, add_mul_reference_u64, [1, 26, 32, 33, 51, 52, 64]);
    check_add_mul!(u64x8, add_mul_reference_u64, [1, 26, 32, 33, 51, 52, 64]);
}

#[test]
fn test_max() {
    for_simd_types!(|T: Integer, N| {
        for [value, other] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| value[i].max(other[i])));
            let actual = Simd::from_array(value).max(Simd::from_array(other));

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_min() {
    for_simd_types!(|T: Integer, N| {
        for [value, other] in fuzz_iter::<[[T; N]; 2]>() {
            let expected = Simd::from_array(std::array::from_fn(|i| value[i].min(other[i])));
            let actual = Simd::from_array(value).min(Simd::from_array(other));

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_clamp() {
    for_simd_types!(|T: Integer, N| {
        for [value, mut min, mut max] in fuzz_iter::<[[T; N]; 3]>() {
            for (min, max) in min.iter_mut().zip(&mut max) {
                if *min > *max {
                    *min = 5;
                    *max = 6;
                }
            }

            let expected =
                Simd::from_array(std::array::from_fn(|i| value[i].clamp(min[i], max[i])));
            let actual =
                Simd::from_array(value).clamp(Simd::from_array(min), Simd::from_array(max));

            assert_eq!(actual, expected);
        }
    });
}

#[test]
fn test_reduce_max() {
    for_simd_types!(|T: Integer, N| {
        for value in fuzz_iter::<[T; N]>() {
            for i in 0..=N {
                let mut value = value;
                if i != N {
                    value[i] = T::MAX;
                }

                let expected = value.into_iter().max().unwrap();
                let actual = Simd::from_array(value).reduce_max();

                assert_eq!(actual, expected);
            }
        }
    });
}

#[test]
fn test_reduce_min() {
    for_simd_types!(|T: Integer, N| {
        for value in fuzz_iter::<[T; N]>() {
            for i in 0..=N {
                let mut value = value;
                if i != N {
                    value[i] = T::MIN;
                }

                let expected = value.into_iter().min().unwrap();
                let actual = Simd::from_array(value).reduce_min();

                assert_eq!(actual, expected);
            }
        }
    });
}

#[test]
fn test_from_small() {
    // `from_{small}` is inconsistently missing from types.

    for value in once([
        10,
        2,
        -3,
        4,
        5,
        -6,
        7,
        8,
        9,
        7,
        i8::MAX,
        12,
        13,
        6,
        55,
        i8::MIN,
    ])
    .chain(fuzz_iter())
    {
        let expected = i16x16::from_array(value.map(|x| x as i16));
        let actual = i16x16::from_i8x16(i8x16::from_array(value));

        assert_eq!(expected, actual);
    }

    for value in once([
        10,
        2,
        -3,
        4,
        5,
        -6,
        7,
        8,
        9,
        7,
        i8::MAX,
        12,
        13,
        6,
        55,
        i8::MIN,
        10,
        2,
        -3,
        4,
        5,
        -6,
        7,
        8,
        9,
        7,
        i8::MAX,
        12,
        13,
        6,
        55,
        i8::MIN,
    ])
    .chain(fuzz_iter())
    {
        let expected = i16x32::from_array(value.map(|x| x as i16));
        let actual = i16x32::from_i8x32(i8x32::from_array(value));

        assert_eq!(expected, actual);
    }

    for value in once([1, 2, 3, 4, 5, 6, i16::MIN + 1, i16::MIN]).chain(fuzz_iter()) {
        let expected = i32x8::from_array(value.map(|x| x as i32));
        let actual = i32x8::from_i16x8(i16x8::from_array(value));

        assert_eq!(expected, actual);
    }

    for value in once([
        1,
        2,
        3,
        4,
        5,
        6,
        i16::MIN + 1,
        i16::MIN,
        1,
        2,
        3,
        4,
        5,
        6,
        i16::MIN + 1,
        i16::MIN,
    ])
    .chain(fuzz_iter())
    {
        let expected = i32x16::from_array(value.map(|x| x as i32));
        let actual = i32x16::from_i16x16(i16x16::from_array(value));

        assert_eq!(expected, actual);
    }

    for value in once([1, 2, 3, 4, 5, i16::MAX as u16, u16::MAX - 1, u16::MAX]).chain(fuzz_iter()) {
        let expected = i32x8::from_array(value.map(|x| x as i32));
        let actual = i32x8::from_u16x8(u16x8::from_array(value));

        assert_eq!(expected, actual);
    }

    for value in once([10, 2, 3, 4, 5, 6, 7, 8, 9, 7, 127, 12, 13, 6, 55, 255]).chain(fuzz_iter()) {
        let expected = u16x16::from_array(value.map(|x| x as u16));
        let actual = u16x16::from(u8x16::from_array(value));

        assert_eq!(expected, actual);
    }

    for value in once([1, 2, 3, 4, 5, i16::MAX as u16, u16::MAX - 1, u16::MAX]).chain(fuzz_iter()) {
        let expected = u32x8::from_array(value.map(|x| x as u32));
        let actual = u32x8::from(u16x8::from_array(value));

        assert_eq!(expected, actual);
    }

    for value in once([
        1,
        2,
        3,
        4,
        5,
        i16::MAX as u16,
        u16::MAX - 1,
        u16::MAX,
        1,
        2,
        3,
        4,
        5,
        i16::MAX as u16,
        u16::MAX - 1,
        u16::MAX,
    ])
    .chain(fuzz_iter())
    {
        let expected = u32x16::from_array(value.map(|x| x as u32));
        let actual = u32x16::from(u16x16::from_array(value));

        assert_eq!(expected, actual);
    }
}

#[test]
fn test_to_array() {
    for_simd_types!(|T, N| {
        let array = std::array::from_fn(|i| i as T);

        assert_eq!(Simd::from_array(array).to_array(), array);
    });
}

#[test]
fn test_ne_bytes() {
    // `to_ne_bytes` returns the raw memory representation of the vector,
    // matching the primitive scalar `to_ne_bytes` per element, and
    // `from_ne_bytes` is its inverse. Both hold on little-endian and
    // big-endian targets.
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let simd = Simd::from_array(value);
            let bytes = simd.to_ne_bytes();
            assert_eq!(Simd::from_ne_bytes(bytes).to_ne_bytes(), bytes);

            let expected: [u8; size_of::<Simd>()] = value
                .into_iter()
                .flat_map(T::to_ne_bytes)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            assert_eq!(bytes, expected);
        }
    });
    for_simd_types!(|T: Integer, N| {
        for value in fuzz_iter::<[T; N]>() {
            let simd = Simd::from_array(value);
            let bytes = simd.to_ne_bytes();
            assert_eq!(Simd::from_ne_bytes(bytes).to_ne_bytes(), bytes);

            let expected: [u8; size_of::<Simd>()] = value
                .into_iter()
                .flat_map(T::to_ne_bytes)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            assert_eq!(bytes, expected);
        }
    });
}

#[test]
fn test_as_array() {
    for_simd_types!(|T, N| {
        let array = std::array::from_fn(|i| i as T);

        assert_eq!(Simd::from_array(array).as_array(), &array);
    });
}

#[test]
fn test_as_mut_array() {
    for_simd_types!(|T, N| {
        let mut array = std::array::from_fn(|i| i as T);

        assert_eq!(Simd::from_array(array).as_mut_array(), &mut array);
    });
}

#[test]
fn test_from_slice_unaligned() {
    // `from_slice_unaligned` only exists for select types and is inconsistent
    // with `from(...slice...)`.

    let slice = [0, 1_i8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let expected = i8x16::from_array([1_i8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    let actual = i8x16::from_slice_unaligned(&slice[1..17]);
    assert_eq!(actual, expected);

    let slice = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let expected = i16x8::from_array([1, 2, 3, 4, 5, 6, 7, 8]);
    let actual = i16x8::from_slice_unaligned(&slice[1..9]);
    assert_eq!(actual, expected);
}

#[test]
fn test_from_slice() {
    for_simd_types!(|T, N| {
        for len in 0..=N + 3 {
            let vec = Vec::from_iter((0..len).map(|i| i as T));
            let slice = vec.as_slice();

            if slice.len() > N {
                // This is what should happen here, but there is no way to test it.
                // assert_panic!(Simd::from(slice));
            } else {
                let result = Simd::from(slice);
                assert_eq!(&result.as_array()[..slice.len()], slice);
                assert!(
                    result.as_array()[slice.len()..]
                        .iter()
                        .all(|x| *x == 0 as T)
                );
            }
        }
    });
}

#[test]
fn test_simd_align_to() {
    for_simd_types!(|T, N| {
        let array = std::array::from_fn::<T, 100, _>(|i| i as T);
        for start in 0..100 {
            let slice = &array[start..];
            let (head, body, tail) = Simd::simd_align_to(slice);

            assert_eq!(head.len() + body.len() * N + tail.len(), slice.len());
            assert_eq!(head, &slice[..head.len()]);
            for (i, body_item) in body.iter().enumerate() {
                let offset = head.len() + i * N;
                assert_eq!(body_item.as_array(), &slice[offset..offset + N]);
            }
            assert_eq!(tail, &slice[head.len() + body.len() * N..]);
        }
    });
}

#[test]
fn test_simd_align_to_mut() {
    for_simd_types!(|T, N| {
        let mut array = std::array::from_fn::<T, 100, _>(|i| i as T);
        for start in 0..100 {
            let slice = &identity(array)[start..];
            let (head, body, tail) = Simd::simd_align_to_mut(&mut array[start..]);

            assert_eq!(head.len() + body.len() * N + tail.len(), slice.len());
            assert_eq!(head, &slice[..head.len()]);
            for (i, body_item) in body.iter().enumerate() {
                let offset = head.len() + i * N;
                assert_eq!(body_item.as_array(), &slice[offset..offset + N]);
            }
            assert_eq!(tail, &slice[head.len() + body.len() * N..]);
        }
    });
}

#[cfg(feature = "serde")]
#[test]
fn test_serde() {
    for_simd_types!(|T: Float, N| {
        for value in fuzz_iter::<[T; N]>() {
            let value = Simd::from_array(value);

            let serialized = bincode::serialize(&value).expect("serialization panicked");
            let deserialized =
                bincode::deserialize::<Simd>(&serialized).expect("deserializaion panicked");

            assert_bit_eq!(deserialized, value);
        }
    });
    for_simd_types!(|T: Integer, N| {
        for value in fuzz_iter::<[T; N]>() {
            let value = Simd::from_array(value);

            let serialized = bincode::serialize(&value).expect("serialization panicked");
            let deserialized =
                bincode::deserialize::<Simd>(&serialized).expect("deserializaion panicked");

            assert_eq!(deserialized, value);
        }
    });
}
