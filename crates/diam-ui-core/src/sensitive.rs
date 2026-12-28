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

//! Non-cloning sensitive credential buffer with deterministic volatile zeroization.
//!
//! This module contains the single isolated `unsafe` block permitted inside
//! `diam-ui-core` (Specification Section 12.3).

use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{Ordering, compiler_fence};

use crate::error::DiamUiError;

/// Default hard byte cap for a [`SensitiveBuffer`] (`4 KiB`).
pub const DEFAULT_MAX_SENSITIVE_BYTES: usize = 4096;

/// Overwrites every byte in `buf` with zero using volatile writes and a `SeqCst`
/// compiler fence so the optimizer cannot elide scrubbing.
fn zeroize_slice(buf: &mut [u8]) {
    for byte in buf {
        // SAFETY: `byte` is a valid, aligned, exclusively owned mutable reference
        // inside `buf`. Writing `0_u8` via `write_volatile` stays strictly in bounds.
        unsafe {
            core::ptr::write_volatile(byte, 0_u8);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Non-cloning heap buffer that deterministically scrubs memory on `Drop`, `clear()`,
/// and growth reallocation, and redacts `Debug` output.
pub struct SensitiveBuffer {
    bytes: Vec<u8>,
    max_capacity: usize,
}

impl Default for SensitiveBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl SensitiveBuffer {
    /// Creates an empty buffer capped at [`DEFAULT_MAX_SENSITIVE_BYTES`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            max_capacity: DEFAULT_MAX_SENSITIVE_BYTES,
        }
    }

    /// Creates an empty buffer with an explicit maximum byte cap.
    #[must_use]
    pub const fn with_max_capacity(max_capacity: usize) -> Self {
        Self {
            bytes: Vec::new(),
            max_capacity,
        }
    }

    /// Returns the active byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the active byte length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` if the buffer contains zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Appends `data`, scrubbing old backing storage if reallocation occurs.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::SensitiveCapacityExceeded`] if appending would exceed the configured capacity.
    pub fn push_slice(&mut self, data: &[u8]) -> Result<(), DiamUiError> {
        let new_len = self
            .bytes
            .len()
            .checked_add(data.len())
            .ok_or(DiamUiError::SensitiveCapacityExceeded)?;
        if new_len > self.max_capacity {
            return Err(DiamUiError::SensitiveCapacityExceeded);
        }

        if new_len > self.bytes.capacity() {
            let mut next = Vec::new();
            next.try_reserve_exact(new_len)
                .map_err(|_| DiamUiError::OutOfMemory)?;
            next.extend_from_slice(&self.bytes);
            next.extend_from_slice(data);
            zeroize_slice(&mut self.bytes);
            self.bytes = next;
        } else {
            self.bytes.extend_from_slice(data);
        }
        Ok(())
    }

    /// Scrubs all bytes via volatile writes and resets length to `0`.
    pub fn clear(&mut self) {
        zeroize_slice(&mut self.bytes);
        self.bytes.clear();
    }
}

impl Drop for SensitiveBuffer {
    fn drop(&mut self) {
        zeroize_slice(&mut self.bytes);
    }
}

impl fmt::Debug for SensitiveBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{SensitiveBuffer, zeroize_slice};
    use crate::error::DiamUiError;
    use alloc::format;

    #[test]
    fn debug_output_is_redacted() {
        let mut buf = SensitiveBuffer::new();
        buf.push_slice(b"super-secret").unwrap();
        assert_eq!(format!("{buf:?}"), "[REDACTED]");
        assert_eq!(buf.as_bytes(), b"super-secret");
        buf.clear();
        assert!(buf.is_empty());
    }

    #[test]
    fn zeroize_slice_clears_all_bytes() {
        let mut raw = [0xAA_u8; 16];
        zeroize_slice(&mut raw);
        assert!(raw.iter().all(|&b| b == 0));
    }

    #[test]
    fn enforces_max_capacity() {
        let mut buf = SensitiveBuffer::with_max_capacity(8);
        buf.push_slice(b"1234").unwrap();
        let err = buf.push_slice(b"56789");
        assert_eq!(err.unwrap_err(), DiamUiError::SensitiveCapacityExceeded);
    }
}