//! Optional CLI mirror. A failed sink must not stop the server or its worker.
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;

static MIRROR: Mutex<Option<File>> = Mutex::new(None);

pub fn open(path: &Path) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut options = File::options();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    *MIRROR.lock().unwrap() = Some(options.open(path)?);
    Ok(())
}

pub(crate) fn enabled() -> bool {
    MIRROR.lock().unwrap().is_some()
}

pub(crate) fn write(bytes: &[u8]) {
    let mut mirror = MIRROR.lock().unwrap();
    if let Some(file) = &mut *mirror
        && let Err(e) = file.write_all(bytes)
    {
        *mirror = None;
        let _ = writeln!(io::stderr(), "[serve] disabling failed log mirror ({e})");
    }
    drop(mirror);
    let _ = io::stderr().write_all(bytes);
}

pub fn line(message: std::fmt::Arguments<'_>) {
    write(format!("{message}\n").as_bytes());
}
