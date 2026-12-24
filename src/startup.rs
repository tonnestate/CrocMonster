//! Startup planning for a memory-mapped model file (Q8).
//!
//! Model start has two independent branches: CPU work on the file's metadata (vocabulary, tokenizer) and reading the
//! tensor bytes. The stock llama.cpp path runs them one after the other: it maps the whole file with `MAP_POPULATE`
//! before the first layer can run. When the file is not in the page cache, reading it in a second thread while the
//! metadata is parsed, and mapping lazily so the first layers can run before the last bytes arrive, shortens the
//! critical path to about `max(cpu, io)` instead of `cpu + io`. When the file is already cached there is no I/O to
//! overlap, and lazy mapping only moves page-table work into the first forward pass, so the stock path is kept.
//!
//! The plan never changes what is computed: the same bytes are mapped and the same kernels run.

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

/// How to start a model whose weights live in `path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartupPlan {
    /// Map the whole file before the first forward pass (stock behaviour).
    pub populate: bool,
    /// Read the file in a background thread while the caller parses metadata.
    pub prefetch: bool,
}

impl StartupPlan {
    /// The stock path: one synchronous populate, no extra thread.
    pub const STOCK: StartupPlan = StartupPlan { populate: true, prefetch: false };
    /// The cold path: lazy mapping plus a background read.
    pub const COLD: StartupPlan = StartupPlan { populate: false, prefetch: true };
}

/// Chooses the plan from the share of the file that is already in the page cache.
/// `threshold` is the resident share at or above which the file counts as warm. Without a residency
/// measurement (other systems, or an error) the stock path is chosen.
pub fn plan(path: &Path, threshold: f64) -> StartupPlan {
    match resident_fraction(path) {
        Ok(Some(f)) if f < threshold => StartupPlan::COLD,
        _ => StartupPlan::STOCK,
    }
}

/// Reads `path` sequentially to the end in a new thread, so its pages enter the page cache. Returns the bytes read.
pub fn prefetch(path: &Path) -> JoinHandle<io::Result<u64>> {
    let path: PathBuf = path.to_path_buf();
    std::thread::spawn(move || {
        let mut f = File::open(path)?;
        let mut buf = vec![0u8; 1 << 22];
        let mut total = 0u64;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                return Ok(total);
            }
            total += n as u64;
        }
    })
}

/// Share of the file's pages that are resident in the page cache, estimated from 256 evenly spaced pages (`mincore`).
/// `None` on systems without it.
pub fn resident_fraction(path: &Path) -> io::Result<Option<f64>> {
    imp::resident_fraction(path)
}

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> i32;
        fn sysconf(name: i32) -> i64;
    }
    const PROT_READ: i32 = 1;
    const MAP_SHARED: i32 = 1;
    const SC_PAGESIZE: i32 = 30;
    const SAMPLE: usize = 256;

    pub fn resident_fraction(path: &Path) -> io::Result<Option<f64>> {
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Some(1.0));
        }
        // SAFETY: read-only shared mapping of an open file, unmapped before return; mincore only reads page state.
        unsafe {
            let page = sysconf(SC_PAGESIZE) as usize;
            let addr = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, f.as_raw_fd(), 0);
            if addr as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            // 256 evenly spaced pages: a threshold decision needs a share, not a census (the full mincore over a
            // 1.2 GB file took 60-150 ms on the warm path, the sample takes well under 1 ms).
            let pages = len.div_ceil(page);
            let n = pages.min(SAMPLE);
            let mut resident = 0usize;
            let mut rc = 0;
            for i in 0..n {
                let pg = i * pages / n;
                let mut b = 0u8;
                rc = mincore((addr as *mut u8).add(pg * page) as *mut c_void, page.min(len - pg * page), &mut b);
                if rc != 0 {
                    break;
                }
                resident += (b & 1) as usize;
            }
            let err = io::Error::last_os_error();
            munmap(addr, len);
            if rc != 0 {
                return Err(err);
            }
            let pages = n;
            Ok(Some(resident as f64 / pages as f64))
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::io;
    use std::path::Path;
    pub fn resident_fraction(_: &Path) -> io::Result<Option<f64>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn prefetch_reads_every_byte_and_warm_file_keeps_stock_plan() {
        let dir = std::env::temp_dir().join(format!("croc_startup_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("w.bin");
        let data: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        assert_eq!(prefetch(&p).join().unwrap().unwrap(), data.len() as u64);
        // Just written and read: resident (on Linux), so the plan is the stock path.
        if let Some(f) = resident_fraction(&p).unwrap() {
            assert!(f > 0.9, "resident {f}");
        }
        assert_eq!(plan(&p, 0.5), StartupPlan::STOCK);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_file_falls_back_to_stock() {
        assert_eq!(plan(Path::new("/nonexistent/croc/model.gguf"), 0.5), StartupPlan::STOCK);
    }
}
