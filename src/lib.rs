use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub mod container;
pub mod headers;
pub mod reorder;
pub mod toc;

#[cfg(feature = "testutil")]
pub mod testutil;

#[pyfunction]
fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Number of high-frequency (VarDCT) groups in `data`, or `1` if the input
/// is a single-section frame, uses an unsupported structure, has more
/// sections than the TOC permutation encoder can represent (see
/// `toc::max_encodable_sections`, I1), or otherwise fails to parse. `1`
/// means "not reorderable" — never panics or raises.
///
/// This applies the same `toc::sections_encodable` bound
/// `reorder::reorder_codestream` guards against, so the two functions never
/// disagree about whether a frame is reorderable (I1 final-review fix: a
/// frame that `num_hf_groups` reported as reorderable but that
/// `reorder_codestream` could only fail on used to reach this via a caught
/// panic instead of a clean `Err`).
#[pyfunction]
fn num_hf_groups(data: &[u8]) -> usize {
    // A malformed container can hit an `assert!` inside
    // `container::to_codestream`; catch that (and anything else) so this
    // function is infallible from Python. M2 final-review fix: install the
    // null panic hook around the catch_unwind (not just catch the unwind
    // itself) so malformed input never prints a Rust panic backtrace to
    // stderr -- this covers both a direct `num_hf_groups(data)` call from
    // Python and `py_reorder`'s internal order-validation call, which used
    // to run before `py_reorder` installed its own hook.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (codestream, _wrapping) = container::to_codestream(data);
        headers::parse(&codestream).map(|st| {
            if toc::sections_encodable(st.num_sections) {
                st.num_groups
            } else {
                1
            }
        })
    }));
    std::panic::set_hook(prev_hook);
    match result {
        Ok(Ok(n)) => n,
        _ => 1,
    }
}

/// The image's orientation (1-8, EXIF semantics) from the JXL image header.
///
/// Pixels decoded for display (djxl, Pillow) are already rotated by this, but
/// HF groups are laid out on the *coded* grid, so callers ranking groups from
/// a displayed-image heatmap must map it back. Infallible like
/// `num_hf_groups`: malformed input returns 1 and never prints a panic.
#[pyfunction]
fn orientation(data: &[u8]) -> u32 {
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (codestream, _wrapping) = container::to_codestream(data);
        headers::orientation(&codestream)
    }));
    std::panic::set_hook(prev_hook);
    match result {
        Ok(Some(o)) if (1..=8).contains(&o) => o,
        _ => 1,
    }
}

/// Reorder the HF (VarDCT) group sections of `data` according to `order`,
/// where `order[i]` is the source group index placed at destination slot `i`.
///
/// `order` must be a permutation of `0..num_hf_groups(data)`; otherwise this
/// raises `ValueError`. Any other failure (unsupported structure, malformed
/// input, internal panic) results in `data` being returned unchanged
/// (pass-through) — this function never raises for bad/unexpected bytes,
/// only for a malformed `order`.
// M4 final-review fix: pyo3's `#[pyfunction]` macro expands `py_reorder`
// into, among other things, a generated call wrapper that converts this
// function's `PyErr` error type into itself (a no-op `From<PyErr> for
// PyErr` conversion), which clippy correctly, if unhelpfully, flags as
// `useless_conversion`. That generated code is a sibling item emitted next
// to (not inside) `fn py_reorder` itself, so an `#[allow]` directly on the
// function doesn't reach it; nesting the function in its own module and
// putting the `#[allow]` on the module covers the generated sibling too,
// without silencing the lint anywhere else in the crate.
#[allow(clippy::useless_conversion)]
mod reorder_pyfn {
    use super::*;

    /// Reorder the HF (VarDCT) group sections of `data` according to
    /// `order`, where `order[i]` is the source group index placed at
    /// destination slot `i`.
    ///
    /// `order` must be a permutation of `0..num_hf_groups(data)`; otherwise
    /// this raises `ValueError`. Any other failure (unsupported structure,
    /// malformed input, internal panic) results in `data` being returned
    /// unchanged (pass-through) — this function never raises for
    /// bad/unexpected bytes, only for a malformed `order`.
    #[pyfunction(name = "reorder")]
    pub(crate) fn py_reorder(
        py: Python<'_>,
        data: &[u8],
        order: Vec<u32>,
    ) -> PyResult<Py<PyAny>> {
        let n = num_hf_groups(data);
        let expected_len = if n == 0 { 1 } else { n };
        let is_permutation = {
            // Not-reorderable inputs (expected_len <= 1) also accept an
            // empty order as a no-op, in addition to the trivial
            // permutation [0].
            if order.is_empty() && expected_len <= 1 {
                true
            } else {
                let mut seen = order.clone();
                seen.sort_unstable();
                let expected: Vec<u32> = (0..expected_len as u32).collect();
                seen == expected
            }
        };
        if !is_permutation {
            return Err(PyValueError::new_err(
                "order must be a permutation of 0..num_hf_groups(data)",
            ));
        }
        // Not reorderable -> byte-identical pass-through. A single-group
        // multi-pass (progressive) file still parses (one section per pass),
        // so without this it would fall through to a container rebuild that
        // changes the bytes (e.g. merging jxlp boxes) despite reordering
        // nothing.
        if n <= 1 {
            return Ok(pyo3::types::PyBytes::new(py, data).into_any().unbind());
        }

        // Everything past this point operates on possibly-malformed bytes;
        // the reorder core uses asserts/unwraps in a few edge cases (Task
        // 3), so guard the whole demux -> reorder -> remux pipeline with
        // catch_unwind and fall back to returning `data` unchanged on ANY
        // panic. This is the sacred pass-through invariant: never emit
        // broken output, never let a panic cross the FFI boundary as an
        // unhandled abort/exception.
        //
        // (M2 final-review fix: the order-validation `num_hf_groups(data)`
        // call above now silences its own panic hook internally -- see its
        // doc comment -- so this hook install only needs to cover the
        // reorder pipeline itself for the whole function to be
        // stderr-clean.)
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (codestream, wrapping) = container::to_codestream(data);
            match reorder::reorder_codestream(&codestream, &order) {
                // Unchanged layout: return the file itself, byte for byte.
                Ok(new_codestream) if new_codestream == codestream => data.to_vec(),
                Ok(new_codestream) => container::from_codestream(&new_codestream, &wrapping),
                Err(_unsupported) => data.to_vec(),
            }
        }));
        std::panic::set_hook(prev_hook);

        let out: Vec<u8> = result.unwrap_or_else(|_| data.to_vec());
        Ok(pyo3::types::PyBytes::new(py, &out).into_any().unbind())
    }
}
use reorder_pyfn::py_reorder;

#[pymodule]
fn _reorder(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(num_hf_groups, m)?)?;
    m.add_function(wrap_pyfunction!(orientation, m)?)?;
    m.add_function(wrap_pyfunction!(py_reorder, m)?)?;
    Ok(())
}
