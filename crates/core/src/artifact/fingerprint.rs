//! Stable, length-delimited SHA-256 content fingerprinting (`Fingerprint`).

use std::fs::File;
use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::{CancellationToken, Error, Result};

/// Stable, length-delimited hashing. Integers use a platform-independent byte order.
#[derive(Clone)]
pub struct Fingerprint(Sha256);

impl Fingerprint {
    pub fn new(domain: &str) -> Self {
        let mut h = Self(Sha256::new());
        h.bytes(domain.as_bytes());
        h
    }

    pub fn bytes(&mut self, bytes: &[u8]) {
        self.number(bytes.len() as u64);
        self.0.update(bytes);
    }

    pub fn number(&mut self, value: u64) {
        self.0.update(value.to_le_bytes());
    }

    /// Feed consecutive chunks of an already length-prefixed input.
    pub(crate) fn file_bytes(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    /// Stream a typed, deterministically ordered value without allocating
    /// another copy of large numerical columns. Delimit by its nested digest.
    pub fn ordered_json(&mut self, value: &impl serde::Serialize) -> Result<()> {
        struct Sink(Sha256);
        impl std::io::Write for Sink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.update(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut sink = Sink(Sha256::new());
        serde_json::to_writer(&mut sink, value)?;
        self.bytes(&sink.0.finalize());
        Ok(())
    }

    pub fn file(&mut self, path: &Path) -> Result<()> {
        self.file_checked(path, None)
    }

    pub fn file_checked(&mut self, path: &Path, cancel: Option<&CancellationToken>) -> Result<()> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        self.number(len);
        let mut buffer = [0_u8; 32 * 1024];
        let mut read = 0_u64;
        loop {
            if let Some(token) = cancel {
                token.check()?;
            }
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            read += count as u64;
            self.0.update(&buffer[..count]);
        }
        if read != len {
            return Err(Error::InvalidArgument(
                "input length changed during fingerprinting".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn finish_bytes(self) -> [u8; 32] {
        self.0.finalize().into()
    }

    pub fn finish(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = self.finish_bytes();
        let mut text = String::with_capacity(64);
        for v in digest {
            text.push(HEX[(v >> 4) as usize] as char);
            text.push(HEX[(v & 15) as usize] as char);
        }
        text
    }
}
