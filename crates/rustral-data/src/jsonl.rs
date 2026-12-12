//! Random-access byte-offset index for large JSONL files with optional `.idx` caching.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use serde_json::Value;

use crate::error::{DataError, Result};

const IDX_MAGIC: [u8; 8] = *b"RSTRIDX1";
const HEADER_LEN: usize = 8 + 8 + 8 + 4 + 8; // magic + file_len + mtime_secs + mtime_nanos + count

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LineEntry {
    offset: u64,
    line_number: usize,
}

/// Byte-offset index over a JSONL file supporting O(1) random access without
/// loading the entire file into memory.
#[derive(Debug)]
pub struct JsonlIndex {
    path: PathBuf,
    entries: Vec<LineEntry>,
    reader: Mutex<BufReader<File>>,
}

impl JsonlIndex {
    /// Scans `path` and builds an in-memory byte-offset index without writing a sidecar file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache(path, false)
    }

    /// Opens `path`, loading or writing the `<path>.idx` cache file when `use_cache` is true.
    pub fn open_with_cache(path: impl AsRef<Path>, use_cache: bool) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let meta = fs::metadata(&path).map_err(|source| DataError::Io {
            path: path.clone(),
            source,
        })?;
        let file_len = meta.len();
        let (mtime_secs, mtime_nanos) = metadata_mtime(&meta);

        let cache_file = Self::cache_path(&path);
        let entries = if use_cache {
            if let Some(cached) = try_read_cache(&cache_file, file_len, mtime_secs, mtime_nanos) {
                cached
            } else {
                let scanned = scan_offsets(&path)?;
                write_cache(&cache_file, file_len, mtime_secs, mtime_nanos, &scanned)?;
                scanned
            }
        } else {
            scan_offsets(&path)?
        };

        let file = File::open(&path).map_err(|source| DataError::Io {
            path: path.clone(),
            source,
        })?;
        Ok(Self {
            path,
            entries,
            reader: Mutex::new(BufReader::new(file)),
        })
    }

    /// Returns the sidecar index path (`<file>.idx`) for a JSONL file.
    pub fn cache_path(path: impl AsRef<Path>) -> PathBuf {
        let mut os = path.as_ref().as_os_str().to_os_string();
        os.push(".idx");
        PathBuf::from(os)
    }

    /// Returns the number of indexed non-empty lines.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the JSONL file contains no non-empty lines.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the path of the underlying JSONL file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the 1-based physical line number for record `index`.
    pub fn line_number(&self, index: usize) -> Option<usize> {
        self.entries.get(index).map(|e| e.line_number)
    }

    /// Seeks to record `index`, reads its line, and parses it as JSON.
    ///
    /// Returns a typed error containing the 1-based line number if the line
    /// contains invalid UTF-8 or malformed JSON.
    pub fn get(&self, index: usize) -> Result<Value> {
        let entry = *self.entries.get(index).ok_or(DataError::IndexOutOfBounds {
            index,
            len: self.entries.len(),
        })?;

        let mut buf = Vec::new();
        {
            let mut reader = self
                .reader
                .lock()
                .map_err(|_| DataError::LockPoisoned("JsonlIndex reader"))?;
            reader
                .seek(SeekFrom::Start(entry.offset))
                .map_err(|source| DataError::Io {
                    path: self.path.clone(),
                    source,
                })?;
            reader
                .read_until(b'\n', &mut buf)
                .map_err(|source| DataError::Io {
                    path: self.path.clone(),
                    source,
                })?;
        }

        let line_str = String::from_utf8(buf).map_err(|source| DataError::InvalidUtf8Line {
            path: self.path.clone(),
            line: entry.line_number,
            source,
        })?;
        let trimmed = line_str.trim_end_matches(['\r', '\n']);
        serde_json::from_str(trimmed).map_err(|source| DataError::MalformedJsonLine {
            path: self.path.clone(),
            line: entry.line_number,
            source,
        })
    }
}

fn metadata_mtime(meta: &fs::Metadata) -> (u64, u32) {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()))
}

fn scan_offsets(path: &Path) -> Result<Vec<LineEntry>> {
    let file = File::open(path).map_err(|source| DataError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut entries = Vec::new();
    let mut buf = Vec::new();
    let mut offset: u64 = 0;
    let mut line_number: usize = 0;

    loop {
        buf.clear();
        let bytes_read = reader
            .read_until(b'\n', &mut buf)
            .map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if bytes_read == 0 {
            break;
        }
        line_number += 1;
        if buf.iter().any(|b| !b.is_ascii_whitespace()) {
            entries.push(LineEntry {
                offset,
                line_number,
            });
        }
        offset += bytes_read as u64;
    }

    Ok(entries)
}

fn try_read_cache(
    cache_path: &Path,
    expected_len: u64,
    expected_secs: u64,
    expected_nanos: u32,
) -> Option<Vec<LineEntry>> {
    let mut file = File::open(cache_path).ok()?;
    let mut header = [0u8; HEADER_LEN];
    file.read_exact(&mut header).ok()?;
    if header[0..8] != IDX_MAGIC {
        return None;
    }
    let file_len = u64::from_le_bytes(header[8..16].try_into().ok()?);
    let mtime_secs = u64::from_le_bytes(header[16..24].try_into().ok()?);
    let mtime_nanos = u32::from_le_bytes(header[24..28].try_into().ok()?);
    let count = u64::from_le_bytes(header[28..36].try_into().ok()?);
    if file_len != expected_len || mtime_secs != expected_secs || mtime_nanos != expected_nanos {
        return None;
    }

    let count_usize = usize::try_from(count).ok()?;
    let mut raw = vec![0u8; count_usize.checked_mul(16)?];
    file.read_exact(&mut raw).ok()?;

    let mut entries = Vec::with_capacity(count_usize);
    for chunk in raw.chunks_exact(16) {
        let offset = u64::from_le_bytes(chunk[0..8].try_into().ok()?);
        let line_u64 = u64::from_le_bytes(chunk[8..16].try_into().ok()?);
        let line_number = usize::try_from(line_u64).ok()?;
        entries.push(LineEntry {
            offset,
            line_number,
        });
    }
    Some(entries)
}

fn write_cache(
    cache_path: &Path,
    file_len: u64,
    mtime_secs: u64,
    mtime_nanos: u32,
    entries: &[LineEntry],
) -> Result<()> {
    let file = File::create(cache_path).map_err(|source| DataError::Io {
        path: cache_path.to_path_buf(),
        source,
    })?;
    let mut writer = BufWriter::new(file);
    let mut write_all = |bytes: &[u8]| -> Result<()> {
        writer.write_all(bytes).map_err(|source| DataError::Io {
            path: cache_path.to_path_buf(),
            source,
        })
    };

    write_all(&IDX_MAGIC)?;
    write_all(&file_len.to_le_bytes())?;
    write_all(&mtime_secs.to_le_bytes())?;
    write_all(&mtime_nanos.to_le_bytes())?;
    write_all(&(entries.len() as u64).to_le_bytes())?;
    for entry in entries {
        write_all(&entry.offset.to_le_bytes())?;
        write_all(&(entry.line_number as u64).to_le_bytes())?;
    }
    writer.flush().map_err(|source| DataError::Io {
        path: cache_path.to_path_buf(),
        source,
    })
}
