//! One-way cooperative cancellation. A request carries no additional data,
//! so relaxed loads suffice. No queue, runtime or worker thread is required.
use crate::{Error, Result};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// All clones observe the same cancellation. Use a fresh token for a new job.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<Signal>);

#[derive(Debug, Default)]
struct Signal {
    cancelled: AtomicBool,
    parent: Option<CancellationToken>,
}

impl CancellationToken {
    /// Cancelling the parent stops all readers. Closing just one reader
    /// must leave the sampler and any other readers usable.
    pub fn child(&self) -> Self {
        Self(Arc::new(Signal {
            parent: Some(self.clone()),
            ..Signal::default()
        }))
    }

    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::Relaxed);
    }

    #[inline]
    pub fn check(&self) -> Result<()> {
        let mut signal = Some(self);
        while let Some(token) = signal {
            if token.0.cancelled.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            signal = token.0.parent.as_ref();
        }
        Ok(())
    }
}
