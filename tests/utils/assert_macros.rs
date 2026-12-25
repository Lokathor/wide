/// A custom version of [`core::assert!`] that additionaly accepts the syntax:
///
/// ```
/// assert!(condition, dbg!(variable_0, variable_1, ...));
/// ```
///
/// The optional `dbg!` section is used to print the values of appropriate
/// parameters when a test fails, with shorter syntax than what
/// [`core::assert!`] supports.
macro_rules! assert {
    ($condition:expr $(, dbg!($($ctx:expr),* $(,)?))? $(, $message:literal $($args:tt)*)?) => {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !$condition {
            println!("{}", stringify!($condition));
            println!();

            $($(dbg!($ctx);)*)?

            $(
                println!("\n");
                println!($message $($args)*);
            )?

            panic!("\nassert! failed");
        }
    };
}
pub(crate) use assert;

/// A custom version of [`core::assert_eq!`] that additionaly accepts the
/// syntax:
///
/// ```
/// assert_eq!(a, b, dbg!(variable_0, variable_1, ...));
/// ```
///
/// The optional `dbg!` section is used to print the values of appropriate
/// parameters when a test fails, with shorter syntax than what
/// [`core::assert_eq!`] supports.
macro_rules! assert_eq {
    ($left:expr, $right:expr $(, dbg!($($ctx:expr),* $(,)?))? $(, $message:literal $($args:tt)*)?) => {
        match (&$left, &$right) {
            (left, right) => {
                if !(*left == *right) {
                    println!("{:>12} = {left:?}", stringify!($left));
                    println!("{:>12} = {right:?}", stringify!($right));
                    $($(dbg!($ctx);)*)?

                    $(
                        println!("\n");
                        println!($message $($args)*);
                    )?

                    panic!("\nassert_eq! failed");
                }
            }
        }
    };
}
pub(crate) use assert_eq;

/// Asserts bit-equality for two float values.
///
/// This is different from `==` equality. This treats `-0.0` and
/// `0.0` as not equal and only treats NaNs with equal bit patterns as equal,
/// whereas `==` treats `-0.0` and `0.0` as equal and treats all NaNs as not
/// equal.
///
/// This accepts the synatx:
///
/// ```
/// assert_bit_eq!(a, b, dbg!(variable_0, variable_1, ...));
/// ```
///
/// The optional `dbg!` section is used to print the values of appropriate
/// parameters when a test fails.
macro_rules! assert_bit_eq {
    ($left:expr, $right:expr $(, dbg!($($ctx:expr),* $(,)?))? $(, $message:literal $($args:tt)*)?) => {
        match ($left, $right) {
            (left, right) => {
                if !crate::utils::FloatEq::bit_eq(left, right) {
                    println!("{:>12} = {left:?}", stringify!($left));
                    println!("{:>12} = {right:?}", stringify!($right));
                    $($(dbg!($ctx);)*)?

                    $(
                        println!("\n");
                        println!($message $($args)*);
                    )?

                    panic!("\nassert_bit_eq! failed");
                }
            }
        }
    };
}
pub(crate) use assert_bit_eq;

/// Asserts an equality check with different rules than the `==` operator,
/// tailored for SIMD-float tests.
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
///
/// This accepts the synatx:
///
/// ```
/// assert_float_eq!(a, b, dbg!(variable_0, variable_1, ...));
/// ```
///
/// The optional `dbg!` section is used to print the values of appropriate
/// parameters when a test fails.
macro_rules! assert_float_eq {
    (
        $left:expr,
        $right:expr
        $(, 0.0 = -$zero_marker:tt)?
        $(, max_abs_diff = $max_abs_diff:expr)?
        $(, max_ulp_diff = $max_ulp_diff:expr)?
        $(, dbg!($($ctx:expr),* $(,)?))?
    ) => {
        match ($left, $right) {
            (left, right) => {
                if !crate::utils::float_eq!(
                    left,
                    right
                    $(, 0.0 = -$zero_marker)?
                    $(, max_abs_diff = $max_abs_diff)?
                    $(, max_ulp_diff = $max_ulp_diff)?
                ) {
                    println!("{:>12} = {left:?}", stringify!($left));
                    println!("{:>12} = {right:?}", stringify!($right));
                    $(
                        println!("    abs_diff = {:?}", crate::utils::FloatEq::abs_diff(left, right));
                        println!("max_abs_diff = {:?}", $max_abs_diff);
                    )?
                    $(
                        println!("    ulp_diff = {:?}", crate::utils::FloatEq::ulp_diff(left, right));
                        println!("max_ulp_diff = {:?}", $max_ulp_diff);
                    )?
                    $($(dbg!($ctx);)*)?

                    panic!("\nassert_float_eq! failed");
                }
            }
        }
    };
}
pub(crate) use assert_float_eq;

mod tests {
    #[test]
    fn test_assert() {
        super::assert!(true);
    }

    #[test]
    #[should_panic]
    fn test_assert_panic() {
        super::assert!(false);
    }

    #[test]
    fn test_assert_eq() {
        super::assert_eq!(1, 1);
    }

    #[test]
    #[should_panic]
    fn test_assert_eq_panic() {
        super::assert_eq!(1, 2);
    }

    #[test]
    fn test_assert_bit_eq() {
        super::assert_bit_eq!(1.0, 1.0);
    }

    #[test]
    #[should_panic]
    fn test_assert_bit_eq_panic() {
        super::assert_bit_eq!(1.0, 2.0);
    }

    #[test]
    fn test_assert_float_eq() {
        super::assert_float_eq!(1.0, 1.0);
    }

    #[test]
    #[should_panic]
    fn test_assert_float_eq_panic() {
        super::assert_float_eq!(1.0, 2.0);
    }
}
