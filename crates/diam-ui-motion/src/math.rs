// diam-ui
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see [https://www.gnu.org/licenses/](https://www.gnu.org/licenses/).

//! Pure-Rust `#![no_std]` transcendental `f64` math helpers (`sqrt`, `exp`, `sin`, `cos`).

#![forbid(unsafe_code)]

use core::f64::consts::{LN_2, PI, TAU};

/// Computes the square root of `x` using Newton-Raphson iteration.
#[must_use]
pub fn sqrt(x: f64) -> f64 {
    if x <= 0.0 || x.is_nan() {
        return if x < 0.0 { f64::NAN } else { x };
    }
    if x.is_infinite() {
        return x;
    }
    let mut guess = f64::from_bits((x.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..8 {
        guess = f64::midpoint(guess, x / guess);
    }
    guess
}

/// Computes `e^x` using range reduction `x = k * ln(2) + r` and a degree-12 Taylor polynomial.
#[must_use]
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -745.0 {
        return 0.0;
    }

    let q = x / LN_2;
    #[allow(clippy::cast_possible_truncation)]
    let k_int = if q >= 0.0 {
        (q + 0.5) as i32
    } else {
        (q - 0.5) as i32
    };
    let k = f64::from(k_int);
    let r = x - k * LN_2;

    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for i in 1..=16_u32 {
        term *= r / f64::from(i);
        sum += term;
    }

    let scale_bits = ((i64::from(k_int) + 1023) << 52).cast_unsigned();
    if k_int <= -1023 {
        let shift = -1022 - k_int;
        let sub = f64::from_bits(1_u64 << (52 - shift.min(52)));
        return sum * sub;
    }
    sum * f64::from_bits(scale_bits)
}

/// Reduces `x` into `[-PI, PI]`.
#[must_use]
fn reduce_angle(x: f64) -> f64 {
    let mut r = x % TAU;
    if r > PI {
        r -= TAU;
    } else if r < -PI {
        r += TAU;
    }
    r
}

/// Computes `sin(x)` using range reduction and a degree-21 Taylor polynomial.
#[must_use]
pub fn sin(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let r = reduce_angle(x);
    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    for i in 1..=12_u32 {
        let denom = f64::from((2 * i) * (2 * i + 1));
        term = -term * r2 / denom;
        sum += term;
    }
    sum
}

/// Computes `cos(x)` using range reduction and a degree-20 Taylor polynomial.
#[must_use]
pub fn cos(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let r = reduce_angle(x);
    let r2 = r * r;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for i in 1..=12_u32 {
        let denom = f64::from((2 * i - 1) * (2 * i));
        term = -term * r2 / denom;
        sum += term;
    }
    sum
}