use wide::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, u32x4, u32x8, u32x16, u64x2, u64x4, u64x8};

/// An equality check with different rules than the `==` operator, tailored for
/// SIMD-float tests.
///
/// - This treats all NaNs as equal to each other. This is because most `wide`
///   functions do not guarantee anything about returned NaN bit patterns.
/// - By default, this treats `-0.0` and `0.0` as not equal. Passing
///   `0.0 = -0.0` after the two arguments overrides this.
/// - Passing `max_abs_diff = _` checks for approximate equality instead of
///   exact. If either value or `max_abs_diff` are non-finite, exact equality is
///   used. This automatically treats `0.0` and `-0.0` as equal.
/// - Passing `max_ulp_diff = _` checks for ULPs-based equality instead of
///   exact. If either value is non-finite, exact equality is used. This
///   automatically treats `0.0` and `-0.0` as equal.
macro_rules! float_eq {
    ($left:expr, $right:expr $(,)?) => {
        crate::utils::FloatEq::float_eq($left, $right, false)
    };
    ($left:expr, $right:expr, 0.0 = -0.0 $(,)?) => {
        crate::utils::FloatEq::float_eq($left, $right, true)
    };
    ($left:expr, $right:expr, max_abs_diff = $max_abs_diff:expr $(,)?) => {
        crate::utils::FloatEq::float_abs_diff_eq($left, $right, $max_abs_diff)
    };
    ($left:expr, $right:expr, max_ulp_diff = $max_ulp_diff:expr $(,)?) => {
        crate::utils::FloatEq::float_ulp_diff_eq($left, $right, $max_ulp_diff)
    };
}
pub(crate) use float_eq;

/// Float-equality functionality.
///
/// The items not marked `#[doc(hidden)]` are meant to be used in tests.
pub trait FloatEq: Copy {
    type Unsigned;

    /// Elementwise `(self - other).abs()`.
    ///
    /// This is mainly used for diagnostics.
    fn abs_diff(self, other: Self) -> Self;

    /// Returns the elementwise ULP difference.
    ///
    /// This is mainly used for diagnostics.
    fn ulp_diff(self, other: Self) -> Self::Unsigned;

    /// Checks `self.to_bits() == other.to_bits()` for each value.
    fn bit_eq(self, other: Self) -> bool;

    #[doc(hidden)]
    fn float_eq(self, other: Self, zero_eq_neg_zero: bool) -> bool;

    #[doc(hidden)]
    fn float_abs_diff_eq(self, other: Self, max_abs_diff: Self) -> bool;

    #[doc(hidden)]
    fn float_ulp_diff_eq(self, other: Self, max_ulp_diff: u32) -> bool;
}

macro_rules! float {
    ($T:ident, $TUnsigned:ident) => {
        impl FloatEq for $T {
            type Unsigned = $TUnsigned;

            fn abs_diff(self, other: Self) -> Self {
                (self - other).abs()
            }

            fn ulp_diff(self, other: Self) -> Self::Unsigned {
                let self_bits = if self.is_sign_negative() {
                    self.abs().to_bits().cast_signed().strict_neg()
                } else {
                    self.abs().to_bits().cast_signed()
                };
                let other_bits = if other.is_sign_negative() {
                    other.abs().to_bits().cast_signed().strict_neg()
                } else {
                    other.abs().to_bits().cast_signed()
                };

                if self.is_finite() && other.is_finite() {
                    self_bits.abs_diff(other_bits)
                } else {
                    $TUnsigned::MAX
                }
            }

            fn bit_eq(self, other: Self) -> bool {
                self.to_bits() == other.to_bits()
            }

            fn float_eq(self, other: Self, zero_eq_neg_zero: bool) -> bool {
                if zero_eq_neg_zero {
                    self == other || (self.is_nan() && other.is_nan())
                } else {
                    self.to_bits() == other.to_bits() || (self.is_nan() && other.is_nan())
                }
            }

            fn float_abs_diff_eq(self, other: Self, max_abs_diff: Self) -> bool {
                self == other
                    || (self.is_nan() && other.is_nan())
                    || (self.is_finite()
                        && other.is_finite()
                        && max_abs_diff.is_finite()
                        && FloatEq::abs_diff(self, other) <= max_abs_diff)
            }

            fn float_ulp_diff_eq(self, other: Self, max_ulp_diff: u32) -> bool {
                if self.is_nan() || other.is_nan() {
                    self.is_nan() && other.is_nan()
                } else if self.is_infinite() || other.is_infinite() {
                    self == other
                } else {
                    FloatEq::ulp_diff(self, other) <= max_ulp_diff as $TUnsigned
                }
            }
        }
    };
}
float!(f32, u32);
float!(f64, u64);

impl<T, const N: usize> FloatEq for [T; N]
where
    T: FloatEq,
{
    type Unsigned = [T::Unsigned; N];

    fn abs_diff(self, other: Self) -> Self {
        core::array::from_fn(|i| self[i].abs_diff(other[i]))
    }

    fn ulp_diff(self, other: Self) -> Self::Unsigned {
        core::array::from_fn(|i| self[i].ulp_diff(other[i]))
    }

    fn bit_eq(self, other: Self) -> bool {
        (0..N).all(|i| self[i].bit_eq(other[i]))
    }

    fn float_eq(self, other: Self, zero_eq_neg_zero: bool) -> bool {
        (0..N).all(|i| self[i].float_eq(other[i], zero_eq_neg_zero))
    }

    fn float_abs_diff_eq(self, other: Self, max_abs_diff: Self) -> bool {
        (0..N).all(|i| self[i].float_abs_diff_eq(other[i], max_abs_diff[i]))
    }

    fn float_ulp_diff_eq(self, other: Self, max_ulp_diff: u32) -> bool {
        (0..N).all(|i| self[i].float_ulp_diff_eq(other[i], max_ulp_diff))
    }
}

impl<T0, T1> FloatEq for (T0, T1)
where
    T0: FloatEq,
    T1: FloatEq,
{
    type Unsigned = (T0::Unsigned, T1::Unsigned);

    fn abs_diff(self, other: Self) -> Self {
        (self.0.abs_diff(other.0), self.1.abs_diff(other.1))
    }

    fn ulp_diff(self, other: Self) -> Self::Unsigned {
        (self.0.ulp_diff(other.0), self.1.ulp_diff(other.1))
    }

    fn bit_eq(self, other: Self) -> bool {
        self.0.bit_eq(other.0) && self.1.bit_eq(other.1)
    }

    fn float_eq(self, other: Self, zero_eq_neg_zero: bool) -> bool {
        self.0.float_eq(other.0, zero_eq_neg_zero) && self.1.float_eq(other.1, zero_eq_neg_zero)
    }

    fn float_abs_diff_eq(self, other: Self, max_abs_diff: Self) -> bool {
        self.0.float_abs_diff_eq(other.0, max_abs_diff.0)
            && self.1.float_abs_diff_eq(other.1, max_abs_diff.1)
    }

    fn float_ulp_diff_eq(self, other: Self, max_ulp_diff: u32) -> bool {
        self.0.float_ulp_diff_eq(other.0, max_ulp_diff)
            && self.1.float_ulp_diff_eq(other.1, max_ulp_diff)
    }
}

macro_rules! simd_float {
    ($T:ident, $N:literal, $Simd:ident, $SimdUnsigned:ident) => {
        impl FloatEq for $Simd {
            type Unsigned = $SimdUnsigned;

            fn abs_diff(self, other: Self) -> Self {
                Self::from_array(self.to_array().abs_diff(other.to_array()))
            }

            fn ulp_diff(self, other: Self) -> Self::Unsigned {
                $SimdUnsigned::from_array(self.to_array().ulp_diff(other.to_array()))
            }

            fn bit_eq(self, other: Self) -> bool {
                self.to_array().bit_eq(other.to_array())
            }

            fn float_eq(self, other: Self, zero_eq_neg_zero: bool) -> bool {
                self.to_array().float_eq(other.to_array(), zero_eq_neg_zero)
            }

            fn float_abs_diff_eq(self, other: Self, max_abs_diff: Self) -> bool {
                self.to_array()
                    .float_abs_diff_eq(other.to_array(), max_abs_diff.to_array())
            }

            fn float_ulp_diff_eq(self, other: Self, max_abs_diff: u32) -> bool {
                self.to_array()
                    .float_ulp_diff_eq(other.to_array(), max_abs_diff)
            }
        }
    };
}
simd_float!(f32, 4, f32x4, u32x4);
simd_float!(f32, 8, f32x8, u32x8);
simd_float!(f32, 16, f32x16, u32x16);
simd_float!(f64, 2, f64x2, u64x2);
simd_float!(f64, 4, f64x4, u64x4);
simd_float!(f64, 8, f64x8, u64x8);

mod tests {
    use crate::utils::FloatEq;

    #[test]
    fn test_ulp_diff() {
        assert_eq!((-0.0f32).ulp_diff(0.0), 0);
        assert_eq!(0.0f32.ulp_diff(-0.0), 0);

        for x in [-1.0f32, -0.0, 0.0, 1.0] {
            for steps in 0..10 {
                let mut x_stepped_up = x;
                for _ in 0..steps {
                    x_stepped_up = x_stepped_up.next_up();
                }

                let mut x_stepped_down = x;
                for _ in 0..steps {
                    x_stepped_down = x_stepped_down.next_down();
                }

                assert_eq!(x.ulp_diff(x_stepped_up), steps);
                assert_eq!(x.ulp_diff(x_stepped_down), steps);
            }
        }
    }

    #[test]
    fn test_bit_eq() {
        assert!(1.0f32.bit_eq(1.0));
        assert!(!1.0f32.bit_eq(1.0f32.next_up()));
        assert!(0.0f32.bit_eq(0.0));
        assert!(!0.0f32.bit_eq(-0.0));
        assert!(f32::NAN.bit_eq(f32::NAN));
        assert!(!f32::NAN.bit_eq(-f32::NAN));
    }

    #[test]
    fn test_float_eq() {
        assert!(float_eq!(1.0, 1.0));
        assert!(!float_eq!(1.0, 2.0));
        assert!(float_eq!(0.0, 0.0));
        assert!(float_eq!(-0.0, -0.0));
        assert!(!float_eq!(0.0, -0.0));
        assert!(!float_eq!(-0.0, 0.0));
        assert!(float_eq!(f32::NAN, f32::NAN));
        assert!(!float_eq!(1f32, 1f32.next_up()));

        assert!(float_eq!(1.0, 1.0, 0.0 = -0.0));
        assert!(!float_eq!(1.0, 2.0, 0.0 = -0.0));
        assert!(float_eq!(0.0, 0.0, 0.0 = -0.0));
        assert!(float_eq!(-0.0, -0.0, 0.0 = -0.0));
        assert!(float_eq!(0.0, -0.0, 0.0 = -0.0));
        assert!(float_eq!(-0.0, 0.0, 0.0 = -0.0));
        assert!(float_eq!(f32::NAN, f32::NAN, 0.0 = -0.0));
        assert!(!float_eq!(1f32, 1f32.next_up(), 0.0 = -0.0));
    }

    #[test]
    fn test_float_abs_diff_eq() {
        assert!(!float_eq!(1.0, 1.2, max_abs_diff = 0.1));
        assert!(float_eq!(1.0, 1.2, max_abs_diff = 0.2));
        assert!(float_eq!(1.0, 1.2, max_abs_diff = 0.3));
        assert!(float_eq!(0.0, 0.0, max_abs_diff = 0.2));
        assert!(float_eq!(-0.0, -0.0, max_abs_diff = 0.2));
        assert!(float_eq!(0.0, -0.0, max_abs_diff = 0.2));
        assert!(float_eq!(-0.0, 0.0, max_abs_diff = 0.2));
        assert!(float_eq!(f32::NAN, f32::NAN, max_abs_diff = 0.2));
        assert!(!float_eq!(1f32, 1f32.next_up(), max_abs_diff = 0.0));
        assert!(float_eq!(1.0, 1.0, max_abs_diff = 0.0));
    }

    #[test]
    fn test_float_ulp_diff_eq() {
        for two_equal_values in [(1f32, 1f32), (0.0, 0.0), (-0.0, 0.0)] {
            let (a, b) = two_equal_values;

            assert!(float_eq!(a, b, max_ulp_diff = 0));
            assert!(!float_eq!(a, b.next_up(), max_ulp_diff = 0));
            assert!(!float_eq!(a, b.next_up().next_up(), max_ulp_diff = 0));
            assert!(float_eq!(a, b, max_ulp_diff = 1));
            assert!(float_eq!(a, b.next_up(), max_ulp_diff = 1));
            assert!(!float_eq!(a, b.next_up().next_up(), max_ulp_diff = 1));
            assert!(float_eq!(a, b, max_ulp_diff = 2));
            assert!(float_eq!(a, b.next_up(), max_ulp_diff = 2));
            assert!(float_eq!(a, b.next_up().next_up(), max_ulp_diff = 2));
            assert!(float_eq!(a, b, max_ulp_diff = 3));
            assert!(float_eq!(a, b.next_up(), max_ulp_diff = 3));
            assert!(float_eq!(a, b.next_up().next_up(), max_ulp_diff = 3));
        }
    }
}
