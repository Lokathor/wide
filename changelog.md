# `wide` Changelog

## Unreleased

### Added

* [#442](https://github.com/Lokathor/wide/pull/442): Add SIMD float functions
  `asinh`, `acosh` and `atanh`

* [#426](https://github.com/Lokathor/wide/pull/426): Add SIMD float functions
  `mul_add_precise`, `mul_sub_precise`, `mul_neg_add_precise` and
  `mul_neg_sub_precise`, which always compute the result with only one rounding
  error

* [#429](https://github.com/Lokathor/wide/pull/429): Add SIMD float functions
  `is_subnormal` and `is_normal`

* [#430](https://github.com/Lokathor/wide/pull/430): Add general-SIMD function
  `from_bitmask`

* [#443](https://github.com/Lokathor/wide/pull/443): Add `shuffle_consts`
  function to `u64x4`, `i64x4`, `f64x4`

* [#456](https://github.com/Lokathor/wide/pull/456): Add `shuffle_consts`
  function to `u64x8`, `i64x8`, `f64x8`

* [#467](https://github.com/Lokathor/wide/pull/467): Add `shuffle_consts`
  function to `u32x8`, `i32x8`, `f32x8`

* [#473](https://github.com/Lokathor/wide/pull/473): Add `shuffle_consts`
  function to `u16x8`, `i16x8`

* [#477](https://github.com/Lokathor/wide/pull/477): Add `shuffle_consts`
  function to `u8x16`, `i8x16`

* [#482](https://github.com/Lokathor/wide/pull/482): Add `shuffle_consts`
  function to `u16x16`, `i16x16`

* [#484](https://github.com/Lokathor/wide/pull/484): Add `shuffle_consts`
  function to `u8x32`, `i8x32`

* [#NNN](https://github.com/Lokathor/wide/pull/NNN): Add `shuffle_consts`
  function to `u16x32`, `i16x32`

* [#461](https://github.com/Lokathor/wide/pull/461),
  [#463](https://github.com/Lokathor/wide/pull/463): Add SIMD integer functions
  `count_ones`, `count_zeros`

* [#460](https://github.com/Lokathor/wide/pull/460): Add `fast_dot` function to
  `i8x16`, `i8x32`, `i8x64`

* [#474](https://github.com/Lokathor/wide/pull/474): Add `dot` function to
  `i8x16`, `i8x32`, `i8x64`

* [#413](https://github.com/Lokathor/wide/pull/413): Add the Nightly-only
  `nightly_wasm64` cargo feature to support `wasm64` with `simd128`

### Changed

* [#428](https://github.com/Lokathor/wide/pull/428): **Performance Regression**.
  Avoid premature overflows to infinity in `midpoint`. The function now behaves
  like its scalar-float counterpart, but is slower.

* [#421](https://github.com/Lokathor/wide/pull/421): Use the dedicated
  across-lanes NEON intrinsics for `u8x16` `reduce_add`, `reduce_max` and
  `reduce_min` and `i8x16` `reduce_max` and `reduce_min`

### Performance

* [#418](https://github.com/Lokathor/wide/pull/418): Speed up `to_bitmask` on
  `aarch64` NEON for all types except those with two 64-bit lanes

* [#435](https://github.com/Lokathor/wide/pull/435),
  [#436](https://github.com/Lokathor/wide/pull/436),
  [#439](https://github.com/Lokathor/wide/pull/439),
  [#440](https://github.com/Lokathor/wide/pull/440),
  [#441](https://github.com/Lokathor/wide/pull/441),
  [#444](https://github.com/Lokathor/wide/pull/444),
  [#453](https://github.com/Lokathor/wide/pull/453),
  [#454](https://github.com/Lokathor/wide/pull/454): Speed up `transpose` for
  nearly all types and targets

* [#472](https://github.com/Lokathor/wide/pull/472): Speed up `shuffle_consts` on
  AVX2 and AVX-512 for types with four or eight 64-bit lanes, and
  `interleave_low` and `interleave_high` on AVX2 for types with eight of them

* [#480](https://github.com/Lokathor/wide/pull/480): Speed up `shuffle_consts` on
  x86 for types with four or eight 32-bit lanes

* [#419](https://github.com/Lokathor/wide/pull/419): Speed up `to_bitmask` on
  `simd128` for `u16x16`, `u16x32`, `u32x8`, `u32x16`, `u64x4`, `u64x8` and the
  float types built on them

* [#464](https://github.com/Lokathor/wide/pull/464): Speed up `to_bitmask` on
  x86 for `u16x32`, `i16x32` and for types with four or eight 64-bit lanes

* [#449](https://github.com/Lokathor/wide/pull/449): Speed up `reduce_max` and
  `reduce_min` on `simd128` for 16-bit and 32-bit integer vectors

* [#420](https://github.com/Lokathor/wide/pull/420): Speed up `reduce_add` on
  `simd128` for 8-bit and 16-bit integer vectors

* [#448](https://github.com/Lokathor/wide/pull/448): Speed up `simd_gt`,
  `simd_lt`, `simd_ge`, `simd_le` and functions built on them, such as `min`,
  `max`, `clamp`, `saturating_add` and `saturating_sub`, on `simd128` for
  `u64x*`

* [#450](https://github.com/Lokathor/wide/pull/450),
  [#465](https://github.com/Lokathor/wide/pull/465),
  [#469](https://github.com/Lokathor/wide/pull/469),
  [#475](https://github.com/Lokathor/wide/pull/475): Speed up `saturating_mul`
  for 8-bit and 16-bit integer vectors on x86, `aarch64` NEON and `simd128`,
  other 8-bit, 16-bit and 32-bit multiplications on x86, and other 8-bit ones
  on `simd128`

* [#422](https://github.com/Lokathor/wide/pull/422): Speed up `round` for
  `f32x*` and `f64x*` on `sse4.1`, `avx2`, `avx512f` and `simd128`, and for
  `f64x*` on targets without a SIMD path

* [#452](https://github.com/Lokathor/wide/pull/452): Use the `relaxed-simd`
  truncation instruction on `wasm` for `fast_trunc_int` and `fast_round_int` of
  `f32x*`

* [#423](https://github.com/Lokathor/wide/pull/423): Use the `relaxed-simd`
  fused multiply-add instructions on `wasm` for `mul_add`, `mul_sub`,
  `mul_neg_add` and `mul_neg_sub` of `f32x*` and `f64x*`

* [#451](https://github.com/Lokathor/wide/pull/451): Use the `relaxed-simd`
  min and max instructions on `wasm` for `fast_min` and `fast_max` of `f32x*`
  and `f64x*`, and for `fast_reduce_min` and `fast_reduce_max` of the types
  that build on them

* [#429](https://github.com/Lokathor/wide/pull/429): Optimize SIMD float
  functions `is_infinite` and `is_finite`

* [#434](https://github.com/Lokathor/wide/pull/434): Speed up
  `interleave_high` on `aarch64` NEON for 8-bit and 16-bit integer vectors

* [#459](https://github.com/Lokathor/wide/pull/459): Speed up `sinh`, `cosh` and
  other functions for `f32x*` and `f64x*` by marking rarely taken branches as
  cold

### Fixed

* [#471](https://github.com/Lokathor/wide/issues/471): Improve the precision of
  `f64xN::exp2` from about 2000 to 2 ULPs

* [#458](https://github.com/Lokathor/wide/issues/458): Fix handling of special
  inputs in `{simd-float}::powf_simd`, which was previously broken

* [#438](https://github.com/Lokathor/wide/issues/438): Fix inexact range
  reduction shared by `sin`, `cos`, `sin_cos` and `tan` on targets without fused
  multiply-add. For large finite inputs, `f32x*` sine and cosine could return
  values far outside `-1.0..=1.0`, and `f64x*` values slightly outside it

* [#417](https://github.com/Lokathor/wide/pull/417): Fix subnormal handling in
  `ln`, `log2`, and `log10` for `f32x*` and `f64x*` inputs

* [#415](https://github.com/Lokathor/wide/pull/415): Avoid premature overflow in
  `sinh` and `cosh` for large finite `f32x*` and `f64x*` inputs

* [#431](https://github.com/Lokathor/wide/pull/431): Fix `f64xN::sqrt` returning
  imprecise results for subnormal inputs when there is no `sse2`, `neon` nor
  `simd128` and the `std` feature is disabled

* [#425](https://github.com/Lokathor/wide/pull/425): Fix float `max`, `min`,
  `reduce_max` and `reduce_min` propagating signaling NaNs instead of ignoring
  them on `aarch64` targets

* [#425](https://github.com/Lokathor/wide/pull/425): Fix `mul_neg_sub` returning
  the wrong sign of `0.0` on `aarch64` targets

* [#425](https://github.com/Lokathor/wide/pull/425): Fix
  `f32xN::round_ties_even` returning the wrong sign of `0.0` on `sse2`-only
  targets

* [#425](https://github.com/Lokathor/wide/pull/425): Fix `ceil` returning the
  wrong sign of `0.0` on the non-SIMD fallback path

* [#466](https://github.com/Lokathor/wide/pull/466): Fix shuffles of several
  `u16x32` or `i16x32` returning wrong lanes with `avx512bw` but without
  `avx512vl`

## 1.8.0

* [#374](https://github.com/Lokathor/wide/pull/374): Bump the
  MSRV (Minimum Supported Rust Version) from `1.89` to `1.90`

### Added

* [#332](https://github.com/Lokathor/wide/pull/332): Add `replace_const` and
  `extract_const` functions

* [#331](https://github.com/Lokathor/wide/pull/331): Add float methods
  `reduce_max`, `fast_reduce_max`, `reduce_min`, `fast_reduce_min`

* [#328](https://github.com/Lokathor/wide/pull/328),
  [#356](https://github.com/Lokathor/wide/pull/356): Add `shuffle_consts` for
  `u32x4`, `u64x2`, `i32x4`, `i64x2`, `f32x4` and `f64x2`

* [#329](https://github.com/Lokathor/wide/pull/329): Add `unpack_lo` and
  `unpack_hi` for remaining types (these functions were renamed to
  `interleave_low` and `interleave_high`)

* [#374](https://github.com/Lokathor/wide/pull/374): Add signed integer
  `add/sub_unsigned` and unsigned integer `add/sub_signed`, including saturating
  and overflowing variants

* [#374](https://github.com/Lokathor/wide/pull/374): Add appropriate saturating
  and overflowing variants of integer `neg`, `abs` and shifts

* [#392](https://github.com/Lokathor/wide/pull/392): Add `LANES` and `BITS`
  constants for SIMD float types (previously they only existed for SIMD integer
  types)

### Fixed

* [#354](https://github.com/Lokathor/wide/pull/354): Fix unsound usage of
  `avx512bw` and `avx512dq` intrinsics when only `avx512f` is enabled

### Changed

* [#339](https://github.com/Lokathor/wide/pull/339),
  [#411](https://github.com/Lokathor/wide/pull/411): Rename multiple functions
  (for a precise list, see the first PR's description)

* [#355](https://github.com/Lokathor/wide/pull/355): Remove the `safe_arch`
  dependency

* [#333](https://github.com/Lokathor/wide/pull/333): Switch to a custom
  implementation of `serde::Deserialize`. This could slightly change the
  function's behavior

### Performance

* [#358](https://github.com/Lokathor/wide/pull/358): Construct the
  `f32x4::is_finite` exponent mask at compile time, avoiding a runtime
  `memset_pattern16` call on aarch64

* [#330](https://github.com/Lokathor/wide/pull/330): Add optimized `sse2` path
  for `f32x4::floor` and `f32x4::ceil`

* [#349](https://github.com/Lokathor/wide/pull/349): Add optimized `neon` path
  for `f64x2::round`, `f64x2::round_ties_even` and `f64x2::trunc`

* [#375](https://github.com/Lokathor/wide/pull/375): Add additional optimized
  `x86` paths for signed integer `abs`

* [#375](https://github.com/Lokathor/wide/pull/375): Add optimized `neon` path
  for the integer unary `-` operator

* [#375](https://github.com/Lokathor/wide/pull/375): Use `_mm*_srai_epi*` in
  signed integer `is_negative` where appropriate, which could be faster than the
  previous implementation

* [#375](https://github.com/Lokathor/wide/pull/375): Add the same optimizations
  as signed integer `is_negative` to float `is_sign_negative`

### Documentation

* [#340](https://github.com/Lokathor/wide/pull/340): Make documentation about
  the precision and determinism of float functions less vague

* [#336](https://github.com/Lokathor/wide/pull/336): Move functions shared
  between unsigned and signed integers into their own `impl` block in
  documentation

* [#341](https://github.com/Lokathor/wide/pull/341),
  [#364](https://github.com/Lokathor/wide/pull/364): Move `reduce_add`,
  `reduce_mul`, `from_ne_bytes`, `to_ne_bytes` and `bitselect` from the `impl`
  block of general-SIMD functionality to the separate `impl` blocks of floats
  and integers, and improve the documentation of those functions and operators

* [#365](https://github.com/Lokathor/wide/pull/365): Move the deprecated
  `pow_{simd-ty}` functions from the `impl` block of SIMD-float functionality to
  the `impl` block of inconsistent functionality and slightly change the
  function's documentation

* [#343](https://github.com/Lokathor/wide/pull/343): Remove type-specific
  documentation extensions from functions available for categories of SIMD types

* [#345](https://github.com/Lokathor/wide/pull/345): Fix cases where for the
  same function, different types had different parameter names (for example,
  `other` vs `rhs` in `min,max` functions)

## 1.7.1

* [#327](https://github.com/Lokathor/wide/pull/327): Fixed `i/u32x4::to_bitmask`
  incorrect result in fallback path

## 1.7

* Added `Select` trait for arbitrary types in the `select` method
* Added support for `select` with mixed types (e.g., selecting `f32x4` values
  with `u32x4` mask)
* Added `from_i16x16` and `From<i16x16>` to `i32x16`.
* Added `from_i8x32` and `From<i8x32>` to `i16x32`.
* Added runtime-index shuffle functions. Previous functions `swizzle` and
  `swizzle_relaxed` have been deprecated. See
  [PR #317](https://github.com/lokathor/wide/pull/317) for more information.
* Optimize `u8xL` shifts by a constant on AVX by using shift instructions on
  `u16x(L/2)`, followed by masking out the bits shifted across bytes.
  See [PR #319](https://github.com/Lokathor/wide/pull/319), which supersedes
  [#313](https://github.com/Lokathor/wide/pull/313).
* Added `from_ne_bytes` and `to_ne_bytes` to all SIMD vector types. See
  [this issue](https://github.com/Lokathor/wide/issues/144) for more
  information.
* Added `u8x64` and `i8x64` types. See
  [this PR](https://github.com/Lokathor/wide/issues/318).
* Fixed the `signum` documentation: the docs previously misstated the grammar
  and the set of inputs that map to `1.0`/`-1.0`. The behavior itself was
  already correct and matches [`f32::signum`].
* Optimized float `signum`. This changes the bit-patterns of returned NaNs.
* Optimized `copysign`.
* Added `add_mul_lo` and `add_mul_hi` for `u32xN` and `u64xN`: a fused
  multiply-add over the low `W` bits of each lane, keeping the low or high half
  of the product. `u64xN` uses `vpmadd52lo/hi` on AVX-512-IFMA when `W == 52`.
* Added `unpack_lo` and `unpack_hi` for `u32xN` and `u64xN`.

## 1.6.1

* Reverted a compile time optimization that triggered a compiler bug. See
  [this issue](https://github.com/Lokathor/wide/issues/303) for more
  information.
* Fixed code path errors that resulted when `avx512f` was enabled without
  `avx512dq`, which is a valid potential build. CI checks have been added for
  this combination to prevent recurrence.

## 1.6.0

* **Potential Change:** `i64xN` functions `to_bitmask`, `any`, `all` and `none`
  no longer guarantee that the sign-bit is used to decide whether an element is
  considered "true" or "false". This is being counted as a "bug" in the docs for
  previously being too specific.
* Added cast functions `cast_unsigned`, `cast_signed`, `to_bits`, `from_bits`.
* Added `u8x32`/`i8x32` `swizzle` and `swizzle_relaxed`: a full-width 32-entry
  byte table lookup (`vpermb` on AVX-512-VBMI, `vqtbl2` on NEON, emulated on
  AVX2/SSSE3).
* Fixed `i8x32`/`u8x32` `swizzle_half` on AVX2: out-of-range indices now
  correctly zero their output lane (previously leaked `self[..][0]`).
* Made `to_array`, `as_array` and `as_mut_array` available in const contexts.
* Added four unbounded-shift functions for integers.
* Renamed float function `pow_{simd-type-name}` to `powf_simd` and deprecated `powf`.
* Added conversions between `wide` types and native intrinsics SIMD types.
* Added `reduce_mul` for integers.
* Added integer functions `reduce_mul` and `mul_keep_low_high`.
* Added overflowing arithmetic for integers.
* Added float function `round_ties_even`.
* Fixed bugs in the fallback paths of `any`, `all`, `none` and `fast_clamp`.
* Added support for shifting SIMD vectors by values of `isize` and `usize` and
  SIMD vectors of "opposite-signedness".
* Deprecated `blend` and replaced it with `select` and `bitselect`.
* Fixed bug in `powf`.
* Fixed `clamp` and added guarantees for `fast_clamp`.
* Added small optimizations to `saturating_add/sub`.
* Fixed shift operators overflow behavior.
* Fixed `round` which previously behaved like `round_ties_even`.
* Fixed `UpperExp` formatting for floats.
* Renamed integer function `mul_widen` to `widening_mul` and added it for
  remaining types.
* Added integer function `mul_keep_high` for remaining types.
* Added missing `#[must_use]` annotations
* Updated documenattion.

## 1.5.0

* Added several functions and trait implementations that previously were only
  implemented for some types inconsistently.
* Added inherent `simd_*` comparison functions and deprecated the `Cmp*` traits.
* Added integer `Div` and `Rem` implementations.
* Added integer functions `clamp`, `saturating_mul` and `saturating_div`.
* Added signed integer functions `is_positive` and `signum`.
* Added additional float constants.
* Fixed slight bug in `f64xN` functions `round` and `round_int`.
* Fixed `simd_ne` NaN behavior for floats.
* Fixed bug in `u64x8::simd_lt`.
* Fixed bug in `i64x8` and `u64x8` function `to_bitmask`
* Fixed bugs in `u32x16` functions `any`, `all` and `none`.
* Optimized signed integer function `is_negative`.

## 1.4.0

* Added more float functions.
* Implemented `Rem` for float types.
* Renamed float function `sign_bit` to `is_sign_negative` and added
  `is_sign_positive`.
* Corrected [several bugs](https://github.com/Lokathor/wide/pull/261) with
  non-finite inputs for various math functions.

## 1.3.0

* Fixes the behaviour of `f32x16` functions `is_finite` and `round_int`. They
  previously gave incorrect output in some cases.
* Added more `f32x16` functionality.

## 1.2.0

* added reduce operations and dot to `i16x32`

## 1.1.2

* Use native NEON intrinsics for `f32x4::blend` and `f64x2::blend` on aarch64,
  improving performance by using a single `vbslq` instruction instead of the
  generic 3-operation fallback.

## 1.1.1

* Further improvements to the `Neg` impls on non-x86 targets.

## 1.1.0

* add `i64x2::min`, `i64x2::max`.
* add `u64x2::min`, `u64x2::max`.
* add `u64x8::min`.

## 1.0.3

* fix floating point negation edge cases, which also allows optimizations in
  more cases.

## 1.0.2

* fix edge case where `wide` was using the wrong avx512 sub-features to select
  when `safe_arch` functions could be called, causing build errors.

## 1.0.1

* initial stable version

## 0.8.3

* `to_bitmask` implemented for all unsigned int types.

## 0.8.2

* Fixed additional build errors on wasm targets.

## 0.8.1

* Fixed type errors in the fallback implementations of some methods that
  completely prevented compilation of the crate on some targets.

## 0.8.0

* **Breaking:**
  * `move_mask` returns unsigned values now.
  * `move_mask` and many other methods renamed to better align with the standard
    library portable simd types. See [issue
    209](https://github.com/Lokathor/wide/issues/209) for details.
