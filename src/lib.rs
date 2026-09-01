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
/// is a single-section frame, uses an unsupported structure, or otherwise
/// fails to parse. `1` means "not reorderable" — never panics or raises.
#[pyfunction]
fn num_hf_groups(data: &[u8]) -> usize {
    // A malformed container can hit an `assert!` inside `container::to_codestream`;
    // catch that (and anything else) so this function is infallible from Python.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (codestream, _wrapping) = container::to_codestream(data);
        headers::parse(&codestream).map(|st| st.num_groups)
    }));
    match result {
        Ok(Ok(n)) => n,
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
#[pyfunction(name = "reorder")]
fn py_reorder(py: Python<'_>, data: &[u8], order: Vec<u32>) -> PyResult<Py<PyAny>> {
    let n = num_hf_groups(data);
    let expected_len = if n == 0 { 1 } else { n };
    let is_permutation = {
        // Not-reorderable inputs (expected_len <= 1) also accept an empty
        // order as a no-op, in addition to the trivial permutation [0].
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

    // Everything past this point operates on possibly-malformed bytes; the
    // reorder core uses asserts/unwraps in a few edge cases (Task 3), so
    // guard the whole demux -> reorder -> remux pipeline with catch_unwind
    // and fall back to returning `data` unchanged on ANY panic. This is the
    // sacred pass-through invariant: never emit broken output, never let a
    // panic cross the FFI boundary as an unhandled abort/exception.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (codestream, wrapping) = container::to_codestream(data);
        match reorder::reorder_codestream(&codestream, &order) {
            Ok(new_codestream) => container::from_codestream(&new_codestream, wrapping),
            Err(_unsupported) => data.to_vec(),
        }
    }));
    std::panic::set_hook(prev_hook);

    let out: Vec<u8> = result.unwrap_or_else(|_| data.to_vec());
    Ok(pyo3::types::PyBytes::new_bound(py, &out).into_any().unbind())
}

#[pymodule]
fn _reorder(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(num_hf_groups, m)?)?;
    m.add_function(wrap_pyfunction!(py_reorder, m)?)?;
    Ok(())
}
