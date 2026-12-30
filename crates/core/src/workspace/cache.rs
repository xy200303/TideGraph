//! Bounded cache for compiled device programs. Eviction never invalidates a
//! program still owned by a dispatch.
use lru::LruCache;
use std::{
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

pub struct PipelineCache<T>(Mutex<LruCache<u64, Arc<T>>>);

impl<T> Default for PipelineCache<T> {
    fn default() -> Self {
        Self(Mutex::new(LruCache::new(
            NonZeroUsize::new(64).unwrap_or(NonZeroUsize::MIN),
        )))
    }
}

impl<T> PipelineCache<T> {
    pub fn get(&self, key: u64) -> Option<Arc<T>> {
        self.0.lock().ok()?.get(&key).cloned()
    }

    pub fn insert(&self, key: u64, program: Arc<T>) {
        if let Ok(mut cache) = self.0.lock() {
            cache.put(key, program);
        }
    }
}
