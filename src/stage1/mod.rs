pub mod cache;
pub mod simd_edwards;

use crate::config::{FactorResult, Point};
use rug::Integer;
use std::sync::atomic::AtomicBool;

#[derive(Debug, Clone)]
pub struct Stage1Options<'a> {
    pub b1: u64,
    pub b1_prev_target: u64,
    pub resume_from_prime: u64,
    pub prev_extra_powers: Vec<(u64, u64)>,
    pub start_ed: Option<(Integer, Integer)>,
    pub stop_flag: Option<&'a AtomicBool>,
}

#[derive(Debug, Clone, Default)]
pub struct Stage1Report {
    pub q: Point,
    pub ed_point: Option<(Integer, Integer)>,
    pub extra_powers: Vec<(u64, u64)>,
    pub result: FactorResult,
    pub fft_desc: String,
    pub fft_len: usize,
    pub ffts: u64,
    pub maxerr: f64,
    pub primes_processed: u64,
    pub last_prime: u64,
    pub elapsed_sec: f64,
}

impl Default for Point {
    fn default() -> Self {
        Self {
            x: Integer::from(0),
            z: Integer::from(0),
        }
    }
}

/// Releases heap pages freed after clearing the Stage-1 w-NAF / `E(B1)` plan before Stage 2 starts.
pub fn trim_heap_if_linux() {
    #[cfg(target_os = "linux")]
    unsafe {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> core::ffi::c_int;
        }
        let _ = malloc_trim(0);
    }
}
