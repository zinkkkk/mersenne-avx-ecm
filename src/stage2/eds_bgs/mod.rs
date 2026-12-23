//! Direct-Ratio EDS-BGS Stage 2 engine for general Mersenne moduli `M_p = 2^p - 1`,
//! backed by FLINT 3 50-bit `sd_fft` and Mersenne CRT.

pub mod flint_ffi;
pub mod mod_arith;
pub mod partitioned;
pub mod pipeline;
pub mod poly_conv;
pub mod progress;
pub mod tool1;
pub mod tool3;
pub mod wheel_eds;
