use std::sync::Arc;

use arrow::buffer::{Buffer, NullBuffer, OffsetBuffer};
use arrow_array::builder::NullBufferBuilder;
use arrow_array::{Array, BinaryArray, LargeBinaryArray, LargeStringArray, StringArray};

use super::{decode_error, FieldFlags};

/// Validates `data` as UTF-8, checking for ASCII first: for short strings
/// that is much cheaper than the out-of-line call to `str::from_utf8`.
pub(super) fn validate_utf8(data: &[u8]) -> Result<&str, prost::DecodeError> {
    if data.is_ascii() {
        // SAFETY: ASCII is valid UTF-8.
        Ok(unsafe { std::str::from_utf8_unchecked(data) })
    } else {
        std::str::from_utf8(data).map_err(|_| decode_error("invalid UTF-8"))
    }
}

/// A binary column of a singular field, built one row at a time. Unlike
/// arrow's builders, the value appended last can be replaced, for a field
/// that occurs more than once in a message (last one wins). Strings use
/// [`StringColumn`].
pub(super) struct ByteColumn {
    /// Starts with 0; one end offset per row. `i64` until [`Self::finish`].
    offsets: Vec<i64>,
    values: Vec<u8>,
    nulls: NullBufferBuilder,
    large: bool,
    /// Value bytes to reserve per row, as in [`Self::with_value_capacity`].
    value_bytes_per_row: usize,
}

impl ByteColumn {
    /// Room for `rows` rows; the value bytes still grow as needed.
    pub(super) fn with_capacity(large: bool, rows: usize) -> Self {
        Self::with_value_capacity(large, rows, 0)
    }

    /// Room for `rows` rows of `value_bytes_per_row` bytes each; longer
    /// values still fit, the value bytes grow as needed.
    fn with_value_capacity(large: bool, rows: usize, value_bytes_per_row: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self {
            offsets,
            values: Vec::with_capacity(rows.saturating_mul(value_bytes_per_row)),
            nulls: NullBufferBuilder::new(rows),
            large,
            value_bytes_per_row,
        }
    }

    #[inline(always)]
    pub(super) fn push(&mut self, value: &[u8]) {
        self.values.extend_from_slice(value);
        self.offsets.push(self.values.len() as i64);
        self.nulls.append_non_null();
    }

    pub(super) fn push_null(&mut self) {
        self.offsets.push(self.values.len() as i64);
        self.nulls.append_null();
    }

    #[inline]
    pub(super) fn push_or_replace(&mut self, value: &[u8], flags: &mut FieldFlags) {
        if flags.contains(FieldFlags::HAS_VALUE) {
            self.replace_cold(value);
        } else {
            self.push(value);
            flags.insert(FieldFlags::HAS_VALUE);
        }
    }

    /// [`super::push_wrapper`] for a string or bytes wrapper.
    #[inline(always)]
    pub(super) fn push_wrapper(&mut self, value: Option<&[u8]>, flags: &mut FieldFlags) {
        match value {
            Some(v) => self.push_or_replace(v, flags),
            None if !flags.contains(FieldFlags::HAS_VALUE) => self.push_or_replace(b"", flags),
            None => {}
        }
    }

    #[cold]
    fn replace_cold(&mut self, value: &[u8]) {
        let start = self.offsets[self.offsets.len() - 2] as usize;
        self.values.truncate(start);
        self.values.extend_from_slice(value);
        *self.offsets.last_mut().unwrap() = self.values.len() as i64;
    }

    /// Builds a binary array, large or not as configured.
    /// Leaves the column sized for `capacity` rows, as [`Self::with_capacity`].
    pub(super) fn finish(&mut self, capacity: usize) -> Arc<dyn Array> {
        let (offsets, values, nulls) = self.take_parts(capacity);
        if self.large {
            let offsets = OffsetBuffer::new(offsets.into());
            Arc::new(LargeBinaryArray::new(offsets, values, nulls))
        } else {
            Arc::new(BinaryArray::new(narrow_offsets(offsets), values, nulls))
        }
    }

    /// The offsets, values and nulls so far; the column is left empty.
    fn take_parts(&mut self, capacity: usize) -> (Vec<i64>, Buffer, Option<NullBuffer>) {
        let mut next_offsets = Vec::with_capacity(capacity + 1);
        next_offsets.push(0);
        let offsets = std::mem::replace(&mut self.offsets, next_offsets);
        let next_values = Vec::with_capacity(capacity.saturating_mul(self.value_bytes_per_row));
        let values = Buffer::from_vec(std::mem::replace(&mut self.values, next_values));
        (offsets, values, self.nulls.finish())
    }
}

/// `i32` offsets for an array that isn't large.
fn narrow_offsets(offsets: Vec<i64>) -> OffsetBuffer<i32> {
    let offsets: Vec<i32> = offsets
        .into_iter()
        .map(|o| i32::try_from(o).expect("byte array offset overflow"))
        .collect();
    OffsetBuffer::new(offsets.into())
}

/// A [`ByteColumn`] of strings. It only takes `&str`, so every value is
/// UTF-8 and [`Self::finish`] can build a string array without checking.
pub(super) struct StringColumn(ByteColumn);

impl StringColumn {
    /// Room for `rows` rows of `value_bytes_per_row` bytes each, see
    /// [`crate::PtarsConfig::string_capacity`].
    pub(super) fn with_capacity(large: bool, rows: usize, value_bytes_per_row: usize) -> Self {
        Self(ByteColumn::with_value_capacity(
            large,
            rows,
            value_bytes_per_row,
        ))
    }

    #[inline]
    pub(super) fn push(&mut self, value: &str) {
        self.0.push(value.as_bytes());
    }

    pub(super) fn push_null(&mut self) {
        self.0.push_null();
    }

    #[inline]
    pub(super) fn push_or_replace(&mut self, value: &str, flags: &mut FieldFlags) {
        self.0.push_or_replace(value.as_bytes(), flags);
    }

    /// [`super::push_wrapper`] for a string wrapper.
    pub(super) fn push_wrapper(&mut self, value: Option<&str>, flags: &mut FieldFlags) {
        self.0.push_wrapper(value.map(str::as_bytes), flags);
    }

    /// Builds a string array, large or not as configured.
    /// Leaves the column sized for `capacity` rows, as [`Self::with_capacity`].
    pub(super) fn finish(&mut self, capacity: usize) -> Arc<dyn Array> {
        let (offsets, values, nulls) = self.0.take_parts(capacity);
        // SAFETY: only `&str` values were pushed, so every value is UTF-8.
        if self.0.large {
            let offsets = OffsetBuffer::new(offsets.into());
            Arc::new(unsafe { LargeStringArray::new_unchecked(offsets, values, nulls) })
        } else {
            let offsets = narrow_offsets(offsets);
            Arc::new(unsafe { StringArray::new_unchecked(offsets, values, nulls) })
        }
    }
}
