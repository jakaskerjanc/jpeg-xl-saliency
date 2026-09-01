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

#[pymodule]
fn _reorder(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
