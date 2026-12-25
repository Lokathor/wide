#![no_std]
#![allow(non_camel_case_types)]
#![warn(clippy::doc_markdown)]
#![warn(clippy::missing_inline_in_public_items)]
#![allow(clippy::eq_op)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::let_and_return)]
#![allow(clippy::unusual_byte_groupings)]
#![allow(clippy::misrefactored_assign_op)]
#![allow(clippy::approx_constant)]
#![forbid(missing_docs)]
#![forbid(unsafe_op_in_unsafe_fn)]
#![cfg_attr(
    all(feature = "nightly_wasm64", target_arch = "wasm64"),
    feature(simd_wasm64)
)]

//! A crate to help you go wide.
//!
//! This crate provides SIMD-compatible data types.
//!
//! When possible, explicit SIMD is used with all the math operations here. As a
//! fallback, the fact that all the lengths of a fixed length array are doing
//! the same thing will often make LLVM notice that it should use SIMD
//! instructions to complete the task. In the worst case, the code just becomes
//! totally scalar (though the math is still correct, at least).
//!
//! # Generics
//!
//! All SIMD vector types are aliases to [`Simd<T, N>`], which is generic over
//! element type `T` and lane count `N`. The sealed [`SimdElement`] trait is
//! implemented for supported element types.
//!
//! Only specific lane counts are supported. The set of supported lane counts
//! varies by element type. The sealed [`SupportsLaneCount<N>`] marker trait is
//! used to represent this restriction. To reduce boilerplate, the trait bound
//! `T: SupportsLaneCount<N>` implicitly guarantees that
//! `T::Unsigned: SupportsLaneCount<N>` and `T::Signed: SupportsLaneCount<N>`
//! hold as well.
//!
//! ```
//! # use wide::{Simd, SimdElement, SupportsLaneCount};
//! #
//! fn generic_over_n<const N: usize>(x: Simd<f32, N>) -> Simd<f32, N>
//! where
//!     f32: SupportsLaneCount<N>,
//!     // Implicitly guarantees:
//!     // u32: SupportsLaneCount<N>,
//!     // i32: SupportsLaneCount<N>,
//! {
//!     // ...
//! #    unimplemented!()
//! }
//!
//! fn generic_over_tn<T, const N: usize>(x: Simd<T, N>) -> Simd<T, N>
//! where
//!     T: SimdElement + SupportsLaneCount<N>,
//!     // Implicitly guarantees:
//!     // T::Unsigned: SupportsLaneCount<N>,
//!     // T::Signed: SupportsLaneCount<N>,
//! {
//!     // ...
//! #    unimplemented!()
//! }
//! ```
//!
//! The [`PrimitiveFloat`], [`PrimitiveInteger`], [`PrimitiveSigned`] and
//! [`PrimitiveUnsigned`] marker traits enable functionality in [`Simd<T, N>`]
//! that is specific to primitive floats and primitive integers.
//!
//! These traits do not provide functionality themselves. To access non-SIMD
//! functionality on `T`, combine these traits with traits from a crate such as
//! [`num-primitive`](https://crates.io/crates/num-primitive).
//!
//! ```
//! # use wide::{PrimitiveFloat, Simd, SupportsLaneCount};
//! #
//! fn use_simd_float_functionality<T, const N: usize>(x: Simd<T, N>) -> Simd<T, N>
//! where
//!     T: PrimitiveFloat + SupportsLaneCount<N>,
//! {
//!     x.sin().mul_add(x, x).acos().exp().abs()
//! }
//! ```
//!
//! These additional marker traits for `T` only exist for specific operations:
//!
//! - [`HasDoubleWidth`] is required for [`Simd::widening_mul`]
//! - [`Zeroable`] is required for [`Simd::shuffle_zeroing`]
//!
//! # Masks
//!
//! SIMD vector masks are per-element booleans, and are represented by SIMD
//! vectors where each element's value in bits is either all zeros (`false`) or
//! all ones (`true`).
//!
//! SIMD versions of functions that regularly return `bool` return masks. For
//! example, [`f32::is_sign_positive`] returns `bool`, and
//! [`f32x4::is_sign_positive`] returns an [`f32x4`] that represents a mask.
//! The [`select`] method can be used to perform a per-element `if` statement
//! over a mask. For example, for this simple scalar code:
//!
//! ```
//! let x = 1.0_f32;
//!
//! let result = if x.is_sign_positive() {
//!     5.0
//! } else {
//!     3.0
//! };
//!
//! assert_eq!(result, 5.0);
//! ```
//!
//! This is the SIMD version:
//!
//! ```
//! # use wide::f32x4;
//! #
//! let x = f32x4::from_array([1.0, -1.0, -1.0, 1.0]);
//!
//! let result = x.is_sign_positive().select(
//!     f32x4::splat(5.0),
//!     f32x4::splat(3.0),
//! );
//!
//! assert_eq!(result, f32x4::from_array([5.0, 3.0, 3.0, 5.0]));
//! ```
//!
//! To select from two values of a downstream type, implement the [`Select`]
//! trait.
//!
//! # Shuffling
//!
//! Shuffling, also known as swizzling, creates a new SIMD vector by selecting
//! elements from one or more input vectors according to a set of indices.
//!
//! Single-input shuffling is performed using the [`shuffle`] method and its
//! variants. Multi-input shuffling is performed by placing the input vectors in
//! an array and calling the corresponding methods from [`ShuffleExt`].
//!
//! Currently, constant-index shuffling is only supported for specific types,
//! with the [`shuffle_consts`] method.
//!
//! Runtime-index based shuffling:
//!
//! ```
//! use wide::{f32x4, ShuffleExt, u32x4};
//!
//! let simd_a = f32x4::from_array([0.0, 1.0, 2.0, 3.0]);
//! let simd_b = f32x4::from_array([100.0, 101.0, 102.0, 103.0]);
//!
//! let reverse = simd_a.shuffle(u32x4::from_array([3, 2, 1, 0]));
//!
//! assert_eq!(reverse, f32x4::from_array([3.0, 2.0, 1.0, 0.0]));
//!
//! // Here, indices `0..4` map to `simd_a`, and indices `4..8` map to `simd_b`
//! let from_two_vectors = [simd_a, simd_b].shuffle(u32x4::from_array([2, 3, 4, 5]));
//!
//! assert_eq!(from_two_vectors, f32x4::from_array([2.0, 3.0, 100.0, 101.0]));
//! ```
//!
//! Constant-index based shuffling:
//!
//! ```
//! use wide::f32x4;
//!
//! let simd_a = f32x4::from_array([0.0, 1.0, 2.0, 3.0]);
//!
//! let reverse = simd_a.shuffle_consts::<3, 2, 1, 0>();
//!
//! assert_eq!(reverse, f32x4::from_array([3.0, 2.0, 1.0, 0.0]));
//! ```
//!
//! # Casting
//!
//! The SIMD types implement the [`bytemuck::Pod`] trait, which means that it
//! is possible to do bitwise casts between SIMD types of the same size with
//! the [`bytemuck::cast()`] function and others. `bytemuck` is re-exported by
//! this crate for convenience.
//!
//! This typically does not have much, if any, runtime overhead in optimized
//! builds.
//!
//! # Feature flags
//!
//! * `std`: This causes the feature to link to `std`.
//!   * Currently this just improves the performance of `sqrt` when an explicit
//!     SIMD `sqrt` isn't available.
//! * `nightly_wasm64`: Enables SIMD on `wasm64` targets with the `simd128`
//!   target feature. Requires a Nightly compiler because it turns on the
//!   unstable `simd_wasm64` compiler feature. This feature is **not** covered
//!   by the crate's semver guarantees.
//!
//! [`select`]: f32x4::select
//! [`shuffle`]: f32x4::shuffle
//! [`shuffle_consts`]: f32x4::shuffle_consts
//! [`Wrapping<T>`]: core::num::Wrapping

// Note(Lokathor): Due to standard library magic, the std-only methods for f32
// and f64 will automatically be available simply by declaring this.
#[cfg(feature = "std")]
extern crate std;

// TODO
// Add/Sub/Mul/Div with constant
// Shuffle left/right/by index

// Re-export so that users don't need to add a bytemuck dependency of their own
pub use bytemuck;

#[expect(deprecated)]
pub use crate::{
    primitive_traits::{
        HasDoubleWidth, PrimitiveFloat, PrimitiveInteger, PrimitiveSigned, PrimitiveUnsigned,
    },
    simd::{
        AlignTo, CmpEq, CmpGe, CmpGt, CmpLe, CmpLt, CmpNe, Select, ShuffleExt, Simd,
        SimdAssociatedTypes, SimdElement, SupportsLaneCount, Zeroable, f32x4, f32x8, f32x16, f64x2,
        f64x4, f64x8, i8x16, i8x32, i8x64, i16x8, i16x16, i16x32, i32x4, i32x8, i32x16, i64x2,
        i64x4, i64x8, u8x16, u8x32, u8x64, u16x8, u16x16, u16x32, u32x4, u32x8, u32x16, u64x2,
        u64x4, u64x8,
    },
};

#[cfg(all(
    target_arch = "wasm64",
    target_feature = "simd128",
    not(feature = "nightly_wasm64")
))]
compile_error!(
    "using `wide` on `wasm64` with the `simd128` target feature requires the \
     `nightly_wasm64` cargo feature (and a Nightly compiler)"
);

// This module is intentionally defined first. `#[macro_use]` only exposes the
// module's macros to code defined after that module. This module contains
// macros that are used by all other modules.
#[macro_use]
mod utils;
mod primitive_traits;
mod simd_float_or_integer;

// The following modules are intentionally separated by blank lines. These
// modules contain public `impl` blocks for SIMD types. The order of module
// definition controls the order in which `impl` blocks are shown by rustdoc.
// The blank lines prevent rustfmt from reordering these modules.

#[macro_use]
mod simd;

mod simd_float;

#[macro_use]
mod simd_integer;

mod simd_signed;

mod simd_unsigned;

mod simd_inconsistent;

// The following modules define each SIMD type's internal representation and
// function implementations. They do not contribute to the public API. For
// functions supported by only some SIMD types, declare the public functions in
// `simd_inconsistent.rs` and have them call internal backend functions defined
// in these modules.

mod f32_backend;
mod f32x16_backend;
mod f32x4_backend;
mod f32x8_backend;
mod f64_backend;
mod f64x2_backend;
mod f64x4_backend;
mod f64x8_backend;
mod i16x16_backend;
mod i16x32_backend;
mod i16x8_backend;
mod i32x16_backend;
mod i32x4_backend;
mod i32x8_backend;
mod i64x2_backend;
mod i64x4_backend;
mod i64x8_backend;
mod i8x16_backend;
mod i8x32_backend;
mod i8x64_backend;
mod u16x16_backend;
mod u16x32_backend;
mod u16x8_backend;
mod u32x16_backend;
mod u32x4_backend;
mod u32x8_backend;
mod u64x2_backend;
mod u64x4_backend;
mod u64x8_backend;
mod u8x16_backend;
mod u8x32_backend;
mod u8x64_backend;

mod backend_imports {
    //! Exports items that should be imported by all SIMD-type backend modules.

    #[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
    pub use core::arch::aarch64::*;
    #[cfg(all(target_feature = "simd128", target_arch = "wasm32"))]
    pub use core::arch::wasm32::*;
    #[cfg(all(target_feature = "simd128", target_arch = "wasm64"))]
    pub use core::arch::wasm64::*;
    #[cfg(target_arch = "x86")]
    pub use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    pub use core::arch::x86_64::*;

    pub use bytemuck::{Zeroable, cast, cast_mut};

    #[allow(
        unused_imports,
        reason = "this is only used on some target configurations"
    )]
    pub use crate::utils::software_sqrt;
    pub(crate) use crate::{
        ShuffleExt, Simd, SimdAssociatedTypes, SimdElement, f32x4, f32x8, f32x16, f64x2, f64x4,
        f64x8, i8x16, i8x32, i8x64, i16x8, i16x16, i16x32, i32x4, i32x8, i32x16, i64x2, i64x4,
        i64x8,
        simd::SimdBackend,
        simd_float::SimdFloatBackend,
        simd_integer::SimdIntegerBackend,
        simd_signed::SimdSignedBackend,
        simd_unsigned::SimdUnsignedBackend,
        u8x16, u8x32, u8x64, u16x8, u16x16, u16x32, u32x4, u32x8, u32x16, u64x2, u64x4, u64x8,
        utils::{
            add_mul_hi_lane_u32, add_mul_hi_lane_u64, add_mul_lo_lane_u32, add_mul_lo_lane_u64,
            add_mul_operand_mask_u32, add_mul_operand_mask_u64, generic_bit_blend,
        },
    };
}
