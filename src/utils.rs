use core::ops::{BitAnd, BitXor};

use bytemuck::cast;

use crate::SimdElement;

/// Creates an implied bound when applied as a supertrait.
///
/// This code is copied from the
/// [`imply-hack`](https://crates.io/crates/imply-hack) crate, which is not
/// added as a dependency in order to minimize compile times.
///
/// ```ignore
/// trait MyTrait<T>: Imply<T, Is: Bound> {} // Implies T: Bound
/// ```
pub trait Imply<T>: sealed::ImplyInner<T, Is = T> {}

impl<T, U> Imply<T> for U {}

mod sealed {
    pub trait ImplyInner<T> {
        type Is;
    }

    impl<T, U> ImplyInner<T> for U {
        type Is = T;
    }
}

/// A macro applied on a SIMD-backend trait definition, that generates a version
/// of the trait that is implemented for `T` instead of `Simd<T, N>`.
///
/// This exists because the `SupportsLaneCount<N>` trait cannot add bounds such
/// as `Simd<Self, N>: SimdBackend<Self, N>` directly, because Rust does not
/// properly support such implied bounds.
///
/// Thus, `SupportsLaneCount<N>` uses these generated traits that are
/// implemented for `T` and have blanket implementations for any `T` and `N`
/// where the original trait is implemented, e.g.
/// `impl<T, const N: usize> TSimdBackend<T, N> for T where Simd<T, N>: SimdBackend<T, N>`.
///
/// # Limitations
///
/// - Backend-trait items cannot use the `Self` type. Instead, write
///   `Simd<T, N>` directly. The `self` parameter does work.
///
/// # Attribute macro
///
/// If Rust stabilizes support for declarative attribute macros, this macro
/// should switch to that. That will enable formatting for backend-trait
/// definitions.
macro_rules! generate_t_backend_trait {
    (
        @helper_arm
        after_input_tokens_already_emitted(TTrait = $TTrait:ident)

        $(#[$_trait_meta:meta])*
        $vis:vis trait $Trait:ident<T, const N: usize>: Sized
        where
            T: $TraitTBound:ident + SupportsLaneCount<N> $(,)?
        {
            $(type $Inner:ident: Copy;)?
            $(
                $(#[$_fn_meta:meta])*
                fn $fn:ident
                $(<$(const $CONST_PARAM:ident: $ConstParamTy:ty),* $(,)?>)?
                ($($param:ident $(: $ParamTy:ty)?),* $(,)?)
                $(-> $OutputTy:ty)?
                $(where T: $FnTBound:path $(,)? $_body:block)?
                $(;)?
            )*
        }
    ) => {
        /// A version of
        #[doc = concat!("[`", stringify!($Trait), "<T, N>`]")]
        /// that is implemented for `T` instead of [`Simd<T, N>`].
        ///
        /// This trait exists because the [`SupportsLaneCount<N>`] trait cannot
        /// add the bound
        #[doc = concat!("`Simd<Self, N>: ", stringify!($Trait), "<Self, N>`")]
        /// directly, because Rust does not properly support such implied
        /// bounds.
        ///
        /// Thus, [`SupportsLaneCount<N>`] uses
        #[doc = concat!("[`", stringify!($TTrait), "<T, N>`],")]
        /// which is implemented for `T` and has a blanket implementation for
        /// any
        #[doc = concat!("`Simd<T, N>: ", stringify!($Trait), "<T, N>`.")]
        $vis trait $TTrait<T, const N: usize> {
            $(type $Inner: Copy;)?
            $(
                // This segment must be its own macro arm, because functions
                // with/without the `self` parameter need different handling.
                generate_t_backend_trait!(
                    @helper_arm
                    emit_t_backend_trait_fn(TraitTBound = $TraitTBound)

                    fn $fn
                    $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
                    ($($param $(: $ParamTy)?),*)
                    $(-> $OutputTy)?
                    $(where T: $FnTBound)?;
                );
            )*
        }

        impl<T, const N: usize> $TTrait<T, N> for T
        where
            T: $TraitTBound + SupportsLaneCount<N>,
            Simd<T, N>: $Trait<T, N>,
        {
            $(type $Inner = <Simd<T, N> as $Trait<T, N>>::Inner;)?
            $(
                // This segment must be its own macro arm, because functions
                // with/without the `self` parameter need different handling.
                generate_t_backend_trait!(
                    @helper_arm
                    emit_t_backend_trait_impl_fn(Trait = $Trait)

                    fn $fn
                    $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
                    ($($param $(: $ParamTy)?),*)
                    $(-> $OutputTy)?
                    $(where T: $FnTBound)?;
                );
            )*
        }
    };

    // Helper arms that match functions with the `self` parameter

    (
        @helper_arm
        emit_t_backend_trait_fn(TraitTBound = $TraitTBound:ident)

        fn $fn:ident
        $(<$(const $CONST_PARAM:ident: $ConstParamTy:ty),*>)?
        (self $(, $param:ident: $ParamTy:ty)*)
        $(-> $OutputTy:ty)?
        $(where T: $FnTBound:path)?;
    ) => {
        #[track_caller]
        fn $fn
        $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
        (this: Simd<T, N> $(, $param: $ParamTy)*)
        $(-> $OutputTy)?
        where
            T: $TraitTBound + SupportsLaneCount<N> $(+ $FnTBound)?;
    };

    (
        @helper_arm
        emit_t_backend_trait_impl_fn(Trait = $Trait:ident)

        fn $fn:ident
        $(<$(const $CONST_PARAM:ident: $ConstParamTy:ty),*>)?
        (self $(, $param:ident: $ParamTy:ty)*)
        $(-> $OutputTy:ty)?
        $(where T: $FnTBound:path)?;
    ) => {
        #[inline]
        fn $fn
        $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
        (this: Simd<T, N> $(, $param: $ParamTy)*)
        $(-> $OutputTy)?
        $(where T: $FnTBound,)?
        {
            $Trait::<T, N>::$fn
            $(::<$($CONST_PARAM),*>)?
            (this $(, $param)*)
        }
    };

    // Helper arms that match functions without the `self` parameter

    (
        @helper_arm
        emit_t_backend_trait_fn(TraitTBound = $TraitTBound:ident)

        fn $fn:ident
        $(<$(const $CONST_PARAM:ident: $ConstParamTy:ty),*>)?
        ($($param:ident: $ParamTy:ty),*)
        $(-> $OutputTy:ty)?
        $(where T: $FnTBound:path)?;
    ) => {
        #[track_caller]
        fn $fn
        $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
        ($($param: $ParamTy),*)
        $(-> $OutputTy)?
        where
            T: $TraitTBound + SupportsLaneCount<N> $(+ $FnTBound)?;
    };

    (
        @helper_arm
        emit_t_backend_trait_impl_fn(Trait = $Trait:ident)

        fn $fn:ident
        $(<$(const $CONST_PARAM:ident: $ConstParamTy:ty),*>)?
        ($($param:ident: $ParamTy:ty),*)
        $(-> $OutputTy:ty)?
        $(where T: $FnTBound:path)?;
    ) => {
        #[inline]
        fn $fn
        $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
        ($($param: $ParamTy),*)
        $(-> $OutputTy)?
        $(where T: $FnTBound,)?
        {
            <Simd<T, N> as $Trait<T, N>>::$fn
            $(::<$($CONST_PARAM),*>)?
            ($($param),*)
        }
    };

    // This is the root arm. All other arms are helpers.
    (#[generate_t_backend_trait($TTrait:ident)] $($tt:tt)*) => {
        $($tt)*
        generate_t_backend_trait!(
            @helper_arm
            after_input_tokens_already_emitted(TTrait = $TTrait)
            $($tt)*
        );
    };
}

/// Utilities for primitive float types used in `simd_float.rs`.
///
/// This trait simply wraps existing float functionality so that it is
/// accessible to the generic context that implements the public SIMD float API.
pub(crate) trait PrimitiveFloatUtils {
    const NEG_ZERO: Self;
    const HALF: Self;
    const EPSILON: Self;
    const MIN: Self;
    const MIN_POSITIVE: Self;
    const MAX: Self;
    const NAN: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;

    const E: Self;
    const FRAC_1_PI: Self;
    const FRAC_2_PI: Self;
    const FRAC_2_SQRT_PI: Self;
    const FRAC_1_SQRT_2: Self;
    const FRAC_PI_2: Self;
    const FRAC_PI_3: Self;
    const FRAC_PI_4: Self;
    const FRAC_PI_6: Self;
    const FRAC_PI_8: Self;
    const LN_2: Self;
    const LN_10: Self;
    const LOG2_E: Self;
    const LOG10_E: Self;
    const LOG10_2: Self;
    const LOG2_10: Self;
    const PI: Self;
    const SQRT_2: Self;
    const TAU: Self;

    const RADIANS_TO_DEGREES_RATIO: Self;
    const DEGREES_TO_RADIANS_RATIO: Self;

    const HALF_NEXT_DOWN: Self;
    const ROUND_BOUNDS_LIMIT: Self;

    const SIGN_MANTISSA_MASK_FROM_BITS: Self;
}

/// Utilities for primitive integer types used in `simd_integer.rs`.
///
/// This trait simply wraps existing integer functionality so that it is
/// accessible to the generic context that implements the public SIMD integer
/// API.
pub(crate) trait PrimitiveIntegerUtils: SimdElement {
    const BITS: u32;
    const BITS_AS_UNSIGNED: Self::Unsigned;

    const MIN: Self;
}

macro_rules! float {
    (
        $T:ident,
        EXPONENT_MASK = $EXPONENT_MASK:literal,
        MANTISSA_MASK = $MANTISSA_MASK:literal,
    ) => {
        impl PrimitiveFloatUtils for $T {
            const NEG_ZERO: Self = -0.0;
            const HALF: Self = 0.5;
            const EPSILON: Self = Self::EPSILON;
            const MIN: Self = Self::MIN;
            const MIN_POSITIVE: Self = Self::MIN_POSITIVE;
            const MAX: Self = Self::MAX;
            const NAN: Self = Self::NAN;
            const INFINITY: Self = Self::INFINITY;
            const NEG_INFINITY: Self = Self::NEG_INFINITY;

            const E: Self = core::$T::consts::E;
            const FRAC_1_PI: Self = core::$T::consts::FRAC_1_PI;
            const FRAC_2_PI: Self = core::$T::consts::FRAC_2_PI;
            const FRAC_2_SQRT_PI: Self = core::$T::consts::FRAC_2_SQRT_PI;
            const FRAC_1_SQRT_2: Self = core::$T::consts::FRAC_1_SQRT_2;
            const FRAC_PI_2: Self = core::$T::consts::FRAC_PI_2;
            const FRAC_PI_3: Self = core::$T::consts::FRAC_PI_3;
            const FRAC_PI_4: Self = core::$T::consts::FRAC_PI_4;
            const FRAC_PI_6: Self = core::$T::consts::FRAC_PI_6;
            const FRAC_PI_8: Self = core::$T::consts::FRAC_PI_8;
            const LN_2: Self = core::$T::consts::LN_2;
            const LN_10: Self = core::$T::consts::LN_10;
            const LOG2_E: Self = core::$T::consts::LOG2_E;
            const LOG10_E: Self = core::$T::consts::LOG10_E;
            const LOG10_2: Self = core::$T::consts::LOG10_2;
            const LOG2_10: Self = core::$T::consts::LOG2_10;
            const PI: Self = core::$T::consts::PI;
            const SQRT_2: Self = core::$T::consts::SQRT_2;
            const TAU: Self = core::$T::consts::TAU;

            const RADIANS_TO_DEGREES_RATIO: Self = 180.0 / core::$T::consts::PI;
            const DEGREES_TO_RADIANS_RATIO: Self = core::$T::consts::PI / 180.0;

            const HALF_NEXT_DOWN: Self = (0.5 as Self).next_down();
            const ROUND_BOUNDS_LIMIT: Self = (1u64 << (Self::MANTISSA_DIGITS - 1)) as Self;

            const SIGN_MANTISSA_MASK_FROM_BITS: Self =
                Self::from_bits($MANTISSA_MASK | Self::to_bits(-0.0));
        }
    };
}
float!(
    f32,
    EXPONENT_MASK = 0x7f80_0000,
    MANTISSA_MASK = 0x007f_ffff,
);
float!(
    f64,
    EXPONENT_MASK = 0x7ff0_0000_0000_0000,
    MANTISSA_MASK = 0x000f_ffff_ffff_ffff,
);

macro_rules! integer {
    ($T:ident) => {
        impl PrimitiveIntegerUtils for $T {
            const BITS: u32 = Self::BITS;
            const BITS_AS_UNSIGNED: Self::Unsigned = Self::BITS as Self::Unsigned;

            const MIN: Self = Self::MIN;
        }
    };
}
integer!(i8);
integer!(i16);
integer!(i32);
integer!(i64);
integer!(i128);
integer!(isize);
integer!(u8);
integer!(u16);
integer!(u32);
integer!(u64);
integer!(u128);
integer!(usize);

/// Modifies an `impl` block such that calling functions with target features
/// that are guaranteed at compile time does not require an `unsafe` block.
///
/// This macro is only needed due to a language limitation. If language support
/// for this pattern gets stabilized, this macro can be removed.
///
/// This macro disables formatting, since rustfmt does not understand its
/// syntax. If declarative attribute macros get stabilized, this macro can use
/// attribute syntax which will reenable formatting.
///
/// Each target feature must be explicitly listed inside this macro's
/// implementation in order to be supported. If a target feature does not work,
/// it may be missing from this macro's list.
macro_rules! safe_target_feature {
    // In order to support both inherent and trait implementations this must use
    // redirection
    (impl $Self:ident $body:tt) => {
        impl $Self {
            safe_target_feature! { Self = $Self, $body }
        }
    };
    (impl $Trait:ident for $Self:ident $body:tt) => {
        impl $Trait for $Self {
            safe_target_feature! { Self = $Self, $body }
        }
    };
    (impl $Trait:ident<$Arg0:tt, $Arg1:tt> for $Self:ident $body:tt) => {
        impl $Trait<$Arg0, $Arg1> for $Self {
            safe_target_feature! { Self = $Self, $body }
        }
    };

    (
        Self = $Self:ty,
        {
            // `impl` blocks that use `safe_target_feature` may contain macro
            // calls at the start, so accept them and re-emit them
            $($macro_name:ident!$macro_args:tt)*

            $(
                // Match a function item
                $(#[$meta:meta])+
                $vis:vis
                $($keyword_or_name:ident)+ // This trick enables support for keywords before `fn`
                $(<$(const $CONST_PARAM:ident: $ConstParamTy:ty),* $(,)?>)?
                ($($param:ident $(: $ParamTy:ty)?),* $(,)?) // The type is optional so that `self` works
                $(-> $OutputTy:ty)?
                $body:block
            )*
        }
    ) => {
        $($macro_name!$macro_args)*

        $(
            // Paste the original function signature
            $(#[$meta])+
            $vis $($keyword_or_name)+
            $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
            ($($param $(: $ParamTy)?),*)
            $(-> $OutputTy)?
            // Paste a modified body
            {
                // Internally paste the original function. This trait is used so
                // that the function is not exposed outside of this block.
                trait OriginalFn: Sized {
                    #[track_caller]
                    unsafe fn original_fn
                    $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
                    ($($param $(: $ParamTy)?),*)
                    $(-> $OutputTy)?;
                }

                impl OriginalFn for $Self {
                    // Enable target features that are guaranteed at compile time
                    #[cfg_attr(target_feature = "avx", target_feature(enable = "avx"))]
                    #[cfg_attr(target_feature = "avx2", target_feature(enable = "avx2"))]
                    #[cfg_attr(target_feature = "avx512bw", target_feature(enable = "avx512bw"))]
                    #[cfg_attr(target_feature = "avx512dq", target_feature(enable = "avx512dq"))]
                    #[cfg_attr(target_feature = "avx512f", target_feature(enable = "avx512f"))]
                    #[cfg_attr(target_feature = "avx512ifma", target_feature(enable = "avx512ifma"))]
                    #[cfg_attr(target_feature = "avx512vbmi", target_feature(enable = "avx512vbmi"))]
                    #[cfg_attr(target_feature = "avx512vl", target_feature(enable = "avx512vl"))]
                    #[cfg_attr(target_feature = "fma", target_feature(enable = "fma"))]
                    #[cfg_attr(target_feature = "neon", target_feature(enable = "neon"))]
                    #[cfg_attr(target_feature = "sse", target_feature(enable = "sse"))]
                    #[cfg_attr(target_feature = "sse2", target_feature(enable = "sse2"))]
                    #[cfg_attr(target_feature = "sse3", target_feature(enable = "sse3"))]
                    #[cfg_attr(target_feature = "sse4.1", target_feature(enable = "sse4.1"))]
                    #[cfg_attr(target_feature = "sse4.2", target_feature(enable = "sse4.2"))]
                    #[cfg_attr(target_feature = "ssse3", target_feature(enable = "ssse3"))]
                    #[inline]
                    unsafe fn original_fn
                    $(<$(const $CONST_PARAM: $ConstParamTy),*>)?
                    ($($param $(: $ParamTy)?),*)
                    $(-> $OutputTy)?
                    $body
                }

                // SAFETY: `original_fn` only enables target features that are
                // guaranteed at compile time via cfg.
                unsafe { <Self as OriginalFn>::original_fn$(::<$($CONST_PARAM),*>)?($($param),*) }
            }
        )*
    };
}

macro_rules! pick {
  ($(if #[cfg($($test:meta),*)] {
      $($if_tokens:tt)*
    })else+ else {
      $($else_tokens:tt)*
    }) => {
    pick!{
      @__forests [ ] ;
      $( [ {$($test),*} {$($if_tokens)*} ], )*
      [ { } {$($else_tokens)*} ],
    }
  };
  (if #[cfg($($if_meta:meta),*)] {
      $($if_tokens:tt)*
    } $(else if #[cfg($($else_meta:meta),*)] {
      $($else_tokens:tt)*
    })*) => {
    pick!{
      @__forests [ ] ;
      [ {$($if_meta),*} {$($if_tokens)*} ],
      $( [ {$($else_meta),*} {$($else_tokens)*} ], )*
    }
  };
  (@__forests [$($not:meta,)*];) => {
    /* halt expansion */
  };
  (@__forests [$($not:meta,)*]; [{$($m:meta),*} {$($tokens:tt)*}], $($rest:tt)*) => {
    #[cfg(all( $($m,)* not(any($($not),*)) ))]
    pick!{ @__identity $($tokens)* }
    pick!{ @__forests [ $($not,)* $($m,)* ] ; $($rest)* }
  };
  (@__identity $($tokens:tt)*) => {
    $($tokens)*
  };
}

macro_rules! impl_unary_operator {
  (T: $ElementBound:ident, $Op:ident, $op:ident, $backend:path, $(#[$doc:meta])*) => {
    impl<T, const N: usize> $Op for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self) -> Self::Output {
        $backend(self)
      }
    }

    impl<T, const N: usize> $Op for &Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Simd<T, N>;

      $(#[$doc])*
      #[inline]
      fn $op(self) -> Self::Output {
        $backend(*self)
      }
    }
  }
}

/// Implements a binary operator of `SIMD x SIMD` and `SIMD x T`.
///
/// Binary operators are implemented for `Simd x Simd`, `Simd x T` and
/// `T x Simd`. This macro implements the first two kinds, and
/// [`impl_binary_operator_for_scalar!`] implements the third one.
macro_rules! impl_binary_operator {
  (
    T: $ElementBound:ident,
    $Op:ident,
    $op:ident,
    $OpAssign:ident,
    $op_assign:ident,
    $backend:path,
    $(#[$doc:meta])*,
    $(#[$doc_scalar:meta])*
  ) => {
    impl<T, const N: usize> $Op for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: Self) -> Self::Output {
        $backend(self, rhs)
      }
    }

    impl<T, const N: usize> $Op<T> for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Self;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: T) -> Self::Output {
        $backend(self, Self::splat(rhs))
      }
    }

    impl<T, const N: usize> $OpAssign for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: Self) {
        *self = $backend(*self, rhs);
      }
    }

    impl<T, const N: usize> $OpAssign<T> for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      $(#[$doc_scalar])*
      #[inline]
      fn $op_assign(&mut self, rhs: T) {
        *self = $backend(*self, Self::splat(rhs));
      }
    }

    impl<T, const N: usize> $Op<&Self> for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &Self) -> Self::Output {
        $backend(self, *rhs)
      }
    }

    impl<T, const N: usize> $Op<&T> for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Self;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: &T) -> Self::Output {
        $backend(self, Self::splat(*rhs))
      }
    }

    impl<T, const N: usize> $OpAssign<&Self> for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: &Self) {
        *self = $backend(*self, *rhs);
      }
    }

    impl<T, const N: usize> $OpAssign<&T> for Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      $(#[$doc_scalar])*
      #[inline]
      fn $op_assign(&mut self, rhs: &T) {
        *self = $backend(*self, Self::splat(*rhs));
      }
    }

    impl<T, const N: usize> $Op<Simd<T, N>> for &Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Simd<T, N>;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: Simd<T, N>) -> Self::Output {
        $backend(*self, rhs)
      }
    }

    impl<T, const N: usize> $Op<T> for &Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Simd<T, N>;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: T) -> Self::Output {
        $backend(*self, Simd::<T, N>::splat(rhs))
      }
    }

    impl<T, const N: usize> $Op<&Simd<T, N>> for &Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Simd<T, N>;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &Simd<T, N>) -> Self::Output {
        $backend(*self, *rhs)
      }
    }

    impl<T, const N: usize> $Op<&T> for &Simd<T, N>
    where
        T: $ElementBound + SupportsLaneCount<N>,
    {
      type Output = Simd<T, N>;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: &T) -> Self::Output {
        $backend(*self, Simd::<T, N>::splat(*rhs))
      }
    }
  }
}

/// Implements a binary operator of `T x Simd` for SIMD vectors of a given `T`
/// type.
///
/// Binary operators are implemented for `Simd x Simd`, `Simd x T` and
/// `T x Simd`. This macro implements the third kind, and
/// [`impl_binary_operator!`] implements the first two.
///
/// This is separated from the [`impl_binary_operator!`] macro because unlike
/// for `SIMD x SIMD` and `SIMD x T`, there are limitations for implementing
/// `T x SIMD` where it's impossible to define a blanket implementation like
/// `impl<T, const N: usize> Add<Simd<T, N>> for T` because of orphan rules.
/// Unlike [`impl_binary_operator!`], this macro only accepts one concrete `T`
/// type.
macro_rules! impl_binary_operator_for_scalar {
  (
    $T:ident,
    $Op:ident,
    $op:ident,
    $OpAssign:ident,
    $op_assign:ident,
    $backend:path,
    $(#[$scalar_doc:meta])*
  ) => {
    impl<const N: usize> $Op<Simd<$T, N>> for $T
    where
        $T: SupportsLaneCount<N>,
    {
      type Output = Simd<$T, N>;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: Simd<$T, N>) -> Self::Output {
        $backend(Simd::<$T, N>::splat(self), rhs)
      }
    }

    impl<const N: usize> $Op<&Simd<$T, N>> for $T
    where
        $T: SupportsLaneCount<N>,
    {
      type Output = Simd<$T, N>;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &Simd<$T, N>) -> Self::Output {
        $backend(Simd::<$T, N>::splat(self), *rhs)
      }
    }

    impl<const N: usize> $Op<Simd<$T, N>> for &$T
    where
        $T: SupportsLaneCount<N>,
    {
      type Output = Simd<$T, N>;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: Simd<$T, N>) -> Self::Output {
        $backend(Simd::<$T, N>::splat(*self), rhs)
      }
    }

    impl<const N: usize> $Op<&Simd<$T, N>> for &$T
    where
        $T: SupportsLaneCount<N>,
    {
      type Output = Simd<$T, N>;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &Simd<$T, N>) -> Self::Output {
        $backend(Simd::<$T, N>::splat(*self), *rhs)
      }
    }
  }
}

macro_rules! const_f32_as_f32x4 {
    ($i:ident, $f:expr) => {
        #[allow(non_upper_case_globals)]
        pub const $i: f32x4 = f32x4::from_array([$f; 4]);
    };
}

macro_rules! const_f32_as_f32x8 {
    ($i:ident, $f:expr) => {
        #[allow(non_upper_case_globals)]
        pub const $i: f32x8 = f32x8::from_array([$f; 8]);
    };
}

macro_rules! const_f32_as_f32x16 {
    ($i:ident, $f:expr) => {
        #[allow(non_upper_case_globals)]
        pub const $i: f32x16 = f32x16::from_array([$f; 16]);
    };
}

macro_rules! const_f64_as_f64x2 {
    ($i:ident, $f:expr) => {
        #[allow(non_upper_case_globals)]
        pub const $i: f64x2 = f64x2::from_array([$f; 2]);
    };
}

macro_rules! const_f64_as_f64x4 {
    ($i:ident, $f:expr) => {
        #[allow(non_upper_case_globals)]
        pub const $i: f64x4 = f64x4::from_array([$f; 4]);
    };
}

macro_rules! const_f64_as_f64x8 {
    ($i:ident, $f:expr) => {
        #[allow(non_upper_case_globals)]
        pub const $i: f64x8 = f64x8::from_array([$f; 8]);
    };
}

// TODO: make these generic over `mul_add`? Worth it?

macro_rules! polynomial_2 {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        x2.mul_add($c2, x.mul_add($c1, $c0))
    }};
}

macro_rules! polynomial_3 {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        $c3.mul_add(x, $c2).mul_add(x2, $c1.mul_add(x, $c0))
    }};
}

macro_rules! polynomial_4 {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr ,$c3:expr, $c4:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        $c3.mul_add(x, $c2).mul_add(x2, $c1.mul_add(x, $c0)) + $c4 * x4
    }};
}

macro_rules! polynomial_5 {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr, $c5:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        $c3.mul_add(x, $c2)
            .mul_add(x2, $c5.mul_add(x, $c4).mul_add(x4, $c1.mul_add(x, $c0)))
    }};
}

macro_rules! polynomial_5n {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        x2.mul_add(
            x.mul_add($c3, $c2),
            (x4.mul_add($c4 + x, x.mul_add($c1, $c0))),
        )
    }};
}

macro_rules! polynomial_6 {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr, $c5:expr ,$c6:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        x4.mul_add(
            x2.mul_add($c6, x.mul_add($c5, $c4)),
            x2.mul_add(x.mul_add($c3, $c2), x.mul_add($c1, $c0)),
        )
    }};
}

macro_rules! polynomial_6n {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr, $c5:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        x4.mul_add(
            x.mul_add($c5, x2 + $c4),
            x2.mul_add(x.mul_add($c3, $c2), x.mul_add($c1, $c0)),
        )
    }};
}

macro_rules! polynomial_7 {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr, $c5:expr, $c6:expr, $c7:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        x4.mul_add(
            x2.mul_add(x.mul_add($c7, $c6), x.mul_add($c5, $c4)),
            x2.mul_add(x.mul_add($c3, $c2), x.mul_add($c1, $c0)),
        )
    }};
}

macro_rules! polynomial_8 {
    ($x:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr, $c5:expr,  $c6:expr, $c7:expr, $c8:expr $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        let x8 = x4 * x4;
        x4.mul_add(
            x2.mul_add($c7.mul_add(x, $c6), x.mul_add($c5, $c4)),
            x8.mul_add($c8, x2.mul_add(x.mul_add($c3, $c2), x.mul_add($c1, $c0))),
        )
    }};
}

macro_rules! polynomial_13 {
    // calculates polynomial c13*x^13 + c12*x^12 + ... + c1*x + c0
    ($x:expr,  $c2:expr, $c3:expr, $c4:expr, $c5:expr,$c6:expr, $c7:expr, $c8:expr,$c9:expr, $c10:expr, $c11:expr, $c12:expr, $c13:expr  $(,)?) => {{
        let x = $x;
        let x2 = x * x;
        let x4 = x2 * x2;
        let x8 = x4 * x4;
        x8.mul_add(
            x4.mul_add(
                x.mul_add($c13, $c12),
                x2.mul_add(x.mul_add($c11, $c10), x.mul_add($c9, $c8)),
            ),
            x4.mul_add(
                x2.mul_add(x.mul_add($c7, $c6), x.mul_add($c5, $c4)),
                x2.mul_add(x.mul_add($c3, $c2), x),
            ),
        )
    }};
}

/// A mask for the low `W` bits, the only part of a 64-bit `add_mul_lo` or
/// `add_mul_hi` operand that is read.
#[inline]
pub const fn add_mul_operand_mask_u64<const W: u32>() -> u64 {
    const { assert!(W >= 1 && W <= 64, "`add_mul` width must be in `1..=64`") };
    u64::MAX >> (64 - W)
}

/// One `u64` lane of `add_mul_lo`: `acc + ((a * b) mod 2^W)`.
#[inline]
pub fn add_mul_lo_lane_u64<const W: u32>(acc: u64, a: u64, b: u64) -> u64 {
    let mask = add_mul_operand_mask_u64::<W>();
    let product = (a & mask) as u128 * (b & mask) as u128;
    acc.wrapping_add(product as u64 & mask)
}

/// One `u64` lane of `add_mul_hi`: `acc + ((a * b) >> W)`.
#[inline]
pub fn add_mul_hi_lane_u64<const W: u32>(acc: u64, a: u64, b: u64) -> u64 {
    let mask = add_mul_operand_mask_u64::<W>();
    let product = (a & mask) as u128 * (b & mask) as u128;
    acc.wrapping_add((product >> W) as u64)
}

/// A mask for the low `W` bits, the only part of a 32-bit `add_mul_lo` or
/// `add_mul_hi` operand that is read.
#[inline]
pub const fn add_mul_operand_mask_u32<const W: u32>() -> u32 {
    const { assert!(W >= 1 && W <= 32, "`add_mul` width must be in `1..=32`") };
    u32::MAX >> (32 - W)
}

/// One `u32` lane of `add_mul_lo`: `acc + ((a * b) mod 2^W)`.
#[inline]
pub fn add_mul_lo_lane_u32<const W: u32>(acc: u32, a: u32, b: u32) -> u32 {
    let mask = add_mul_operand_mask_u32::<W>();
    let product = (a & mask) as u64 * (b & mask) as u64;
    acc.wrapping_add(product as u32 & mask)
}

/// One `u32` lane of `add_mul_hi`: `acc + ((a * b) >> W)`.
#[inline]
pub fn add_mul_hi_lane_u32<const W: u32>(acc: u32, a: u32, b: u32) -> u32 {
    let mask = add_mul_operand_mask_u32::<W>();
    let product = (a & mask) as u64 * (b & mask) as u64;
    acc.wrapping_add((product >> W) as u32)
}

#[allow(dead_code)]
pub fn generic_bit_blend<T>(mask: T, y: T, n: T) -> T
where
    T: Copy + BitXor<Output = T> + BitAnd<Output = T>,
{
    n ^ ((n ^ y) & mask)
}

#[allow(unused)]
pub fn software_sqrt(x: f64) -> f64 {
    use core::num::Wrapping;
    type wu32 = Wrapping<u32>;
    const fn w(u: u32) -> wu32 {
        Wrapping(u)
    }
    let mut z: f64;
    let sign: wu32 = w(0x80000000);
    let mut ix0: i32;
    let mut s0: i32;
    let mut q: i32;
    let mut m: i32;
    let mut t: i32;
    let mut i: i32;
    let mut r: wu32;
    let mut t1: wu32;
    let mut s1: wu32;
    let mut ix1: wu32;
    let mut q1: wu32;
    // extract data

    pick! {
      if #[cfg(target_endian = "little")]
      {
        let [low, high]: [u32; 2] = cast(x);
        ix0 = high as i32;
        ix1 = w(low);
      }
      else
      {
        let [high, low]: [u32; 2] = cast(x);
        ix0 = high as i32;
        ix1 = w(low);
      }
    }

    // inf and nan
    {
        if x.is_nan() {
            return f64::NAN;
        }
        if ix0 & 0x7ff00000 == 0x7ff00000 {
            return x * x + x;
        }
    }
    // handle zero
    {
        if ix0 <= 0 {
            if ((ix0 & (!sign).0 as i32) | (ix1.0 as i32)) == 0 {
                return x;
            } else if ix0 < 0 {
                return (x - x) / (x - x);
            }
        }
    }
    // normalize
    {
        m = ix0 >> 20;
        if m == 0 {
            // subnormal
            while ix0 == 0 {
                m -= 21;
                ix0 |= (ix1 >> 11).0 as i32;
                ix1 <<= 21;
            }
            i = 0;
            while ix0 & 0x00100000 == 0 {
                ix0 <<= 1;
                i += 1;
            }
            m -= i - 1;
            ix0 |= ix1.0.wrapping_shr((32 - i).cast_unsigned()) as i32;
            ix1 <<= i as usize;
        }
        // un-bias exponent
        m -= 1023;
        ix0 = (ix0 & 0x000fffff) | 0x00100000;
        if (m & 1) != 0 {
            // odd m, double the input to make it even
            ix0 += ix0 + ((ix1 & sign) >> 31).0 as i32;
            ix1 += ix1;
        }
        m >>= 1;
    }
    // generate sqrt bit by bit
    {
        ix0 += ix0 + ((ix1 & sign) >> 31).0 as i32;
        ix1 += ix1;
        // q and q1 store the sqrt(x);
        q = 0;
        q1 = w(0);
        s0 = 0;
        s1 = w(0);
        // our bit that moves from right to left
        r = w(0x00200000);
        while r != w(0) {
            t = s0 + (r.0 as i32);
            if t <= ix0 {
                s0 = t + (r.0 as i32);
                ix0 -= t;
                q += (r.0 as i32);
            }
            ix0 += ix0 + ((ix1 & sign) >> 31).0 as i32;
            ix1 += ix1;
            r >>= 1;
        }
        r = sign;
        while r != w(0) {
            t1 = s1 + r;
            t = s0;
            if (t < ix0) || ((t == ix0) && (t1 <= ix1)) {
                s1 = t1 + r;
                if t1 & sign == sign && (s1 & sign) == w(0) {
                    s0 += 1;
                }
                ix0 -= t;
                if ix1 < t1 {
                    ix0 -= 1;
                }
                ix1 -= t1;
                q1 += r;
            }
            ix0 += ix0 + ((ix1 & sign) >> 31).0 as i32;
            ix1 += ix1;
            r >>= 1;
        }
    }
    // use floating add to find out rounding direction
    {
        if ix0 | (ix1.0 as i32) != 0 {
            z = 1.0 - 1.0e-300;
            if z >= 1.0 {
                z = 1.0 + 1.0e-300;
                if q1 == w(0xffffffff) {
                    q1 = w(0);
                    q += 1;
                } else if z > 1.0 {
                    if q1 == w(0xfffffffe) {
                        q += 1;
                    }
                    q1 += w(2);
                } else {
                    q1 += q1 & w(1);
                }
            }
        }
    }
    // finish up
    ix0 = (q >> 1) + 0x3fe00000;
    ix1 = q1 >> 1;
    if q & 1 == 1 {
        ix1 |= sign;
    }
    ix0 += m << 20;

    pick! {
      if #[cfg(target_endian = "little")]
      {
        cast::<[u32; 2], f64>([ix1.0, ix0 as u32])
      }
      else
      {
        cast::<[u32; 2], f64>([ix0 as u32, ix1.0])
      }
    }
}

#[cfg(test)]
mod tests {
    use crate::utils::software_sqrt;

    #[test]
    fn test_software_sqrt() {
        assert!(software_sqrt(f64::NAN).is_nan());
        assert_eq!(software_sqrt(f64::INFINITY), f64::INFINITY);
        assert_eq!(software_sqrt(0.0), 0.0);
        assert_eq!(software_sqrt(-0.0), -0.0);
        assert!(software_sqrt(-1.0).is_nan());
        assert!(software_sqrt(f64::NEG_INFINITY).is_nan());
        assert_eq!(software_sqrt(4.0), 2.0);
        assert_eq!(software_sqrt(9.0), 3.0);
        assert_eq!(software_sqrt(16.0), 4.0);
        assert_eq!(software_sqrt(25.0), 5.0);
        assert_eq!(software_sqrt(5000.0 * 5000.0), 5000.0);
    }
}
