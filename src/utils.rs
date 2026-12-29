use core::ops::{BitAnd, BitXor};

use bytemuck::must_cast as cast;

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
                    #[cfg_attr(target_feature = "avx512bitalg", target_feature(enable = "avx512bitalg"))]
                    #[cfg_attr(target_feature = "avx512bw", target_feature(enable = "avx512bw"))]
                    #[cfg_attr(target_feature = "avx512dq", target_feature(enable = "avx512dq"))]
                    #[cfg_attr(target_feature = "avx512f", target_feature(enable = "avx512f"))]
                    #[cfg_attr(target_feature = "avx512ifma", target_feature(enable = "avx512ifma"))]
                    #[cfg_attr(target_feature = "avx512vbmi", target_feature(enable = "avx512vbmi"))]
                    #[cfg_attr(target_feature = "avx512vl", target_feature(enable = "avx512vl"))]
                    #[cfg_attr(target_feature = "avx512vpopcntdq", target_feature(enable = "avx512vpopcntdq"))]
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
  ($Simd:ident, $Op:ident, $op:ident, $op_backend:ident, $(#[$doc:meta])*) => {
    impl $Op for $Simd {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self) -> Self::Output {
        self.$op_backend()
      }
    }

    impl $Op for &$Simd {
      type Output = $Simd;

      $(#[$doc])*
      #[inline]
      fn $op(self) -> Self::Output {
        self.$op_backend()
      }
    }
  }
}

macro_rules! impl_binary_operator {
  (
    $T:ident,
    $Simd:ident,
    $Op:ident,
    $op:ident,
    $OpAssign:ident,
    $op_assign:ident,
    $op_backend:ident,
    $(#[$doc:meta])*,
    $(#[$doc_scalar:meta])*,
    $(#[$scalar_doc:meta])*
  ) => {
    impl $Op for $Simd {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: Self) -> Self::Output {
        self.$op_backend(rhs)
      }
    }

    impl $Op<$T> for $Simd {
      type Output = Self;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: $T) -> Self::Output {
        self.$op_backend(Self::splat(rhs))
      }
    }

    impl $Op<$Simd> for $T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: $Simd) -> Self::Output {
        $Simd::splat(self).$op_backend(rhs)
      }
    }

    impl $OpAssign for $Simd {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: Self) {
        *self = self.$op_backend(rhs);
      }
    }

    impl $OpAssign<$T> for $Simd {
      $(#[$doc_scalar])*
      #[inline]
      fn $op_assign(&mut self, rhs: $T) {
        *self = self.$op_backend(Self::splat(rhs));
      }
    }

    impl $Op<&Self> for $Simd {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &Self) -> Self::Output {
        self.$op_backend(*rhs)
      }
    }

    impl $Op<&$T> for $Simd {
      type Output = Self;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: &$T) -> Self::Output {
        self.$op_backend(Self::splat(*rhs))
      }
    }

    impl $Op<&$Simd> for $T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &$Simd) -> Self::Output {
        $Simd::splat(self).$op_backend(*rhs)
      }
    }

    impl $OpAssign<&Self> for $Simd {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: &Self) {
        *self = (*self).$op_backend(*rhs);
      }
    }

    impl $OpAssign<&$T> for $Simd {
      $(#[$doc_scalar])*
      #[inline]
      fn $op_assign(&mut self, rhs: &$T) {
        *self = self.$op_backend(Self::splat(*rhs));
      }
    }

    impl $Op<$Simd> for &$Simd {
      type Output = $Simd;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: $Simd) -> Self::Output {
        (*self).$op_backend(rhs)
      }
    }

    impl $Op<$T> for &$Simd {
      type Output = $Simd;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: $T) -> Self::Output {
        self.$op_backend($Simd::splat(rhs))
      }
    }

    impl $Op<$Simd> for &$T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: $Simd) -> Self::Output {
        $Simd::splat(*self).$op_backend(rhs)
      }
    }

    impl $Op<&$Simd> for &$Simd {
      type Output = $Simd;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &$Simd) -> Self::Output {
        self.$op_backend(*rhs)
      }
    }

    impl $Op<&$T> for &$Simd {
      type Output = $Simd;

      $(#[$doc_scalar])*
      #[inline]
      fn $op(self, rhs: &$T) -> Self::Output {
        self.$op_backend($Simd::splat(*rhs))
      }
    }

    impl $Op<&$Simd> for &$T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &$Simd) -> Self::Output {
        $Simd::splat(*self).$op_backend(*rhs)
      }
    }
  }
}

macro_rules! impl_shift_operator {
  (
    $T:ident,
    $Simd:ident,
    $UnsignedSimd:ident,
    $SignedSimd:ident,
    $Op:ident,
    $op:ident,
    $OpAssign:ident,
    $op_assign:ident,
    $op_backend:ident,
    $op_scalar_backend:ident,
    $(#[$doc:meta])*,
    $(#[$doc_scalar:meta])*,
    $(#[$scalar_doc:meta])*
  ) => {
    impl $Op<$UnsignedSimd> for $Simd {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: $UnsignedSimd) -> Self::Output {
        self.$op_backend(rhs)
      }
    }

    impl $Op<$SignedSimd> for $Simd {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: $SignedSimd) -> Self::Output {
        self.$op_backend(rhs.cast_unsigned())
      }
    }

    impl $Op<$UnsignedSimd> for $T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: $UnsignedSimd) -> Self::Output {
        $Simd::splat(self).$op_backend(rhs)
      }
    }

    impl $Op<$SignedSimd> for $T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: $SignedSimd) -> Self::Output {
        $Simd::splat(self).$op_backend(rhs.cast_unsigned())
      }
    }

    impl $OpAssign<$UnsignedSimd> for $Simd {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: $UnsignedSimd) {
        *self = self.$op_backend(rhs);
      }
    }

    impl $OpAssign<$SignedSimd> for $Simd {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: $SignedSimd) {
        *self = self.$op_backend(rhs.cast_unsigned());
      }
    }

    impl $Op<&$UnsignedSimd> for $Simd {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &$UnsignedSimd) -> Self::Output {
        self.$op_backend(*rhs)
      }
    }

    impl $Op<&$SignedSimd> for $Simd {
      type Output = Self;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &$SignedSimd) -> Self::Output {
        self.$op_backend(rhs.cast_unsigned())
      }
    }

    impl $Op<&$UnsignedSimd> for $T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &$UnsignedSimd) -> Self::Output {
        $Simd::splat(self).$op_backend(*rhs)
      }
    }

    impl $Op<&$SignedSimd> for $T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &$SignedSimd) -> Self::Output {
        $Simd::splat(self).$op_backend(rhs.cast_unsigned())
      }
    }

    impl $OpAssign<&$UnsignedSimd> for $Simd {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: &$UnsignedSimd) {
        *self = self.$op_backend(*rhs);
      }
    }

    impl $OpAssign<&$SignedSimd> for $Simd {
      $(#[$doc])*
      #[inline]
      fn $op_assign(&mut self, rhs: &$SignedSimd) {
        *self = self.$op_backend(rhs.cast_unsigned());
      }
    }

    impl $Op<$UnsignedSimd> for &$Simd {
      type Output = $Simd;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: $UnsignedSimd) -> Self::Output {
        self.$op_backend(rhs)
      }
    }

    impl $Op<$SignedSimd> for &$Simd {
      type Output = $Simd;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: $SignedSimd) -> Self::Output {
        self.$op_backend(rhs.cast_unsigned())
      }
    }

    impl $Op<$UnsignedSimd> for &$T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: $UnsignedSimd) -> Self::Output {
        $Simd::splat(*self).$op_backend(rhs)
      }
    }

    impl $Op<$SignedSimd> for &$T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: $SignedSimd) -> Self::Output {
        $Simd::splat(*self).$op_backend(rhs.cast_unsigned())
      }
    }

    impl $Op<&$UnsignedSimd> for &$Simd {
      type Output = $Simd;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &$UnsignedSimd) -> Self::Output {
        self.$op_backend(*rhs)
      }
    }

    impl $Op<&$SignedSimd> for &$Simd {
      type Output = $Simd;

      $(#[$doc])*
      #[inline]
      fn $op(self, rhs: &$SignedSimd) -> Self::Output {
        self.$op_backend(rhs.cast_unsigned())
      }
    }

    impl $Op<&$UnsignedSimd> for &$T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &$UnsignedSimd) -> Self::Output {
        $Simd::splat(*self).$op_backend(*rhs)
      }
    }

    impl $Op<&$SignedSimd> for &$T {
      type Output = $Simd;

      $(#[$scalar_doc])*
      #[inline]
      fn $op(self, rhs: &$SignedSimd) -> Self::Output {
        $Simd::splat(*self).$op_backend(rhs.cast_unsigned())
      }
    }

    macro_rules! impl_scalar {
      ($T2:ident) => {
        impl $Op<$T2> for $Simd {
          type Output = Self;

          $(#[$doc_scalar])*
          #[inline]
          fn $op(self, rhs: $T2) -> Self::Output {
            self.$op_scalar_backend(rhs as u32)
          }
        }

        impl $OpAssign<$T2> for $Simd {
          $(#[$doc_scalar])*
          #[inline]
          fn $op_assign(&mut self, rhs: $T2) {
            *self = self.$op_scalar_backend(rhs as u32);
          }
        }

        impl $Op<&$T2> for $Simd {
          type Output = Self;

          $(#[$doc_scalar])*
          #[inline]
          fn $op(self, rhs: &$T2) -> Self::Output {
            self.$op_scalar_backend(*rhs as u32)
          }
        }

        impl $OpAssign<&$T2> for $Simd {
          $(#[$doc_scalar])*
          #[inline]
          fn $op_assign(&mut self, rhs: &$T2) {
            *self = self.$op_scalar_backend(*rhs as u32);
          }
        }

        impl $Op<$T2> for &$Simd {
          type Output = $Simd;

          $(#[$doc_scalar])*
          #[inline]
          fn $op(self, rhs: $T2) -> Self::Output {
            self.$op_scalar_backend(rhs as u32)
          }
        }

        impl $Op<&$T2> for &$Simd {
          type Output = $Simd;

          $(#[$doc_scalar])*
          #[inline]
          fn $op(self, rhs: &$T2) -> Self::Output {
            self.$op_scalar_backend(*rhs as u32)
          }
        }
      }
    }
    impl_scalar!(u32);
    impl_scalar!(i8);
    impl_scalar!(i16);
    impl_scalar!(i32);
    impl_scalar!(i64);
    impl_scalar!(i128);
    impl_scalar!(isize);
    impl_scalar!(u8);
    impl_scalar!(u16);
    impl_scalar!(u64);
    impl_scalar!(u128);
    impl_scalar!(usize);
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

/// Tells the compiler that the branch calling this is rarely taken, so that it
/// keeps the code of that branch out of the usual path.
// TODO: replace with `core::hint::cold_path` once MSRV is >= 1.95
#[cold]
#[inline(always)]
pub fn cold_path() {}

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

/// Transposes a square array of vectors, given a name for each vector in its
/// first half and then in its second.
///
/// Interleaving each vector with the one half the array after it moves the top
/// bit of a lane's vector index to the bottom of its lane index, and the top
/// bit of its lane index to the bottom of its vector index. Doing so for every
/// bit swaps the two.
///
/// Use this macro for:
///
/// * 128-bit vectors
/// * 256-bit vectors with 4 lanes
/// * 512-bit vectors with 8 lanes on AVX-512
///
/// Use `transpose_squares!` for all others. Moving lanes between the 128-bit
/// halves of a vector is slow. Squares do it twice per vector, and this macro
/// would do it in each of its three or more rounds.
///
/// This is a macro since the compiler doesn't always unroll a loop over the
/// vectors, which leaves them in memory.
macro_rules! transpose_interleaved {
    ($data:expr, [$($a:ident)*], [$($b:ident)*]) => {{
        let [$(mut $a,)* $(mut $b,)*] = $data;
        for _ in 0..const { Self::LANES.ilog2() } {
            [$($a,)* $($b,)*] = [$($a.interleave_low($b), $a.interleave_high($b),)*];
        }
        [$($a,)* $($b,)*]
    }};
}

/// Transposes a big square of vectors by cutting it into smaller ones.
///
/// The macro takes the indices of the small squares along one side, so `[0 1]`
/// cuts it into 2x2 of them. Each one is transposed as `$Square` vectors (`A`
/// becomes `A'`), and squares swap places across the diagonal:
///
/// ```text
/// +---+---+      +----+----+
/// | A | B |      | A' | C' |
/// +---+---+  ->  +----+----+
/// | C | D |      | B' | D' |
/// +---+---+      +----+----+
/// ```
///
/// This is a macro since the compiler doesn't always unroll loops over the
/// squares or inline closures that transpose them.
macro_rules! transpose_squares {
    ($data:expr, $Square:ident, $indices:tt) => {
        transpose_squares!(@columns $data, $Square, $indices, $indices)
    };
    (@columns $data:expr, $Square:ident, [$($x:tt)*], $indices:tt) => {{
        const SIDE: usize = [$($x),*].len();
        // `rows[y][lane][x]` is a row of the square at `x`, `y`
        type Rows = [[[$Square; SIDE]; $Square::LANES as usize]; SIDE];

        let rows: Rows = cast($data);
        cast::<Rows, _>([$(transpose_squares!(@column rows, $Square, $x, $indices)),*])
    }};
    (@column $rows:ident, $Square:ident, $x:tt, [$($y:tt)*]) => {{
        let squares = [$($Square::transpose($rows[$y].map(|row| row[$x]))),*];
        core::array::from_fn(|lane| [$(squares[$y][lane]),*])
    }};
}

/// Implements `mul_even_odd` for a signed 8-bit type on x86, which has no 8-bit
/// multiplication. It returns the 16-bit products of the even and of the odd
/// lanes, which is faster than widening each half of the inputs.
macro_rules! impl_signed_mul_even_odd {
    ($Simd:ident, $WideLanes:ident, $cfg:meta) => {
        #[$cfg]
        impl $Simd {
            #[inline]
            fn mul_even_odd(self, rhs: Self) -> [$WideLanes; 2] {
                let a: $WideLanes = cast(self);
                let b: $WideLanes = cast(rhs);
                let high_bytes = $WideLanes::splat(!0xff);
                // With both inputs in the high bytes, the product is in the high
                // half. The odd lanes are already there, and clearing the even
                // ones is faster than shifting them out.
                [
                    (a << 8_u32).mul_keep_high(b << 8_u32),
                    (a & high_bytes).mul_keep_high(b & high_bytes),
                ]
            }
        }
    };
}

/// Implements `move_signs` for a signed 8-bit type. It returns two vectors with
/// the same products as `self` and `rhs`, but without a negative lane in the
/// first one, for the dot product instructions that read one vector as unsigned.
macro_rules! impl_move_signs {
    ($Simd:ident, $Unsigned:ident, $cfg:meta) => {
        #[$cfg]
        impl $Simd {
            #[inline]
            fn move_signs(self, rhs: Self) -> ($Unsigned, Self) {
                // Don't use `psignb` for this: LLVM can't remove it where it knows
                // that `self` isn't negative.
                let negative = self.is_negative();

                pick! {
                  if #[cfg(target_feature="sse4.1")] {
                    // LLVM turns this into the fastest code for each target, and
                    // into a blend of two constants if `rhs` is constant.
                    (self.unsigned_abs(), negative.select(-rhs, rhs))
                  } else {
                    // SSSE3 has no blend instruction, so `select` consists of bit
                    // operations. LLVM doesn't recognize them as a conditional
                    // negation if `rhs` comes straight from memory, so write the
                    // fastest code for it by hand instead.
                    (self.unsigned_abs(), (rhs ^ negative) - negative)
                  }
                }
            }
        }
    };
}

/// Implements `mul_even_odd` for an unsigned 8-bit type, like
/// `impl_signed_mul_even_odd!`, and `join_even_odd`, which splits such products
/// of either signedness into their low and high bytes, in the order of the
/// original lanes.
macro_rules! impl_unsigned_mul_even_odd {
    ($Simd:ident, $WideLanes:ident, $cfg:meta) => {
        #[$cfg]
        impl $Simd {
            #[inline]
            fn mul_even_odd(self, rhs: Self) -> [$WideLanes; 2] {
                let a: $WideLanes = cast(self);
                let b: $WideLanes = cast(rhs);
                let low_bytes = $WideLanes::splat(0xff);
                [
                    (a & low_bytes) * (b & low_bytes),
                    (a >> 8_u32) * (b >> 8_u32),
                ]
            }

            #[inline]
            pub(crate) fn join_even_odd(even: $WideLanes, odd: $WideLanes) -> (Self, Self) {
                let low_bytes = $WideLanes::splat(0xff);
                (
                    cast(low_bytes.bitselect(even, odd << 8_u32)),
                    cast(low_bytes.bitselect(even >> 8_u32, odd)),
                )
            }
        }
    };
}

/// Implements `mul_even_odd_high`, a `mul_keep_high` for an unsigned 8-bit type
/// on x86. It's faster than `mul_even_odd` with `join_even_odd`, because the
/// high byte of each product is already where the result needs it.
macro_rules! impl_unsigned_mul_even_odd_high {
    ($Simd:ident, $WideLanes:ident, $cfg:meta) => {
        #[$cfg]
        impl $Simd {
            #[inline]
            fn mul_even_odd_high(self, rhs: Self) -> Self {
                let a: $WideLanes = cast(self);
                let b: $WideLanes = cast(rhs);
                let low_bytes = $WideLanes::splat(0xff);
                // The product of two high bytes fills the high half, so its high
                // byte is in the high byte. Moving one input to the low byte
                // moves the product down by a byte as well.
                let even = (a << 8_u32).mul_keep_high(b & low_bytes);
                let odd = (a & !low_bytes).mul_keep_high(b & !low_bytes);

                cast(low_bytes.bitselect(even, odd))
            }
        }
    };
}

/// Implements `mul_even_odd` for a 32-bit type on x86, where the only widening
/// 32-bit multiplication, `$mul`, reads just the even lanes. It returns the
/// 64-bit products of the even and of the odd lanes.
macro_rules! impl_mul_even_odd_32 {
    ($Simd:ident, $WideLanes:ident, $mul:ident, $shuffle:ident, $cfg:meta) => {
        #[$cfg]
        safe_target_feature! {
        impl $Simd {
            #[inline]
            fn mul_even_odd(self, rhs: Self) -> [$WideLanes; 2] {
                let odd_to_even = |x: Self| {
                    // Shuffles are faster on Intel CPUs since Ice Lake, because
                    // the multiplications leave more units free for them than for
                    // shifts. Shifts are faster on older ones. Most Intel CPUs with
                    // AVX-512 are new enough for shuffles.
                    if cfg!(target_feature = "avx512f") {
                        $shuffle::<0b_00_11_00_01>(x.0)
                    } else {
                        (cast::<Self, $WideLanes>(x) >> 32_u32).0
                    }
                };

                [
                    $WideLanes($mul(self.0, rhs.0)),
                    $WideLanes($mul(odd_to_even(self), odd_to_even(rhs))),
                ]
            }
        }
        }
    };
}

/// Implements `join_even_odd` for an unsigned 32-bit type on x86, which splits
/// the products of `mul_even_odd` of either signedness into their low and high
/// halves, in the order of the original lanes.
macro_rules! impl_join_even_odd_32 {
    ($Simd:ident, $WideLanes:ident, $shuffle:ident, $cfg:meta) => {
        #[$cfg]
        safe_target_feature! {
        impl $Simd {
            #[inline]
            pub(crate) fn join_even_odd(even: $WideLanes, odd: $WideLanes) -> (Self, Self) {
                let low_half = $WideLanes::splat(0xffff_ffff);
                // Shuffles move the halves instead of shifts, which would compete
                // with the multiplications for the same units on Intel CPUs.
                let low_to_high = $WideLanes($shuffle::<0b_10_10_00_00>(odd.0));
                let high_to_low = $WideLanes($shuffle::<0b_11_11_01_01>(even.0));
                (
                    cast(low_half.bitselect(even, low_to_high)),
                    cast(low_half.bitselect(high_to_low, odd)),
                )
            }
        }
        }
    };
}
