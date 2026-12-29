//! Policy overhead only. Weights model decoded columns without disk or payload copies.
use foyer_memory::{Cache, CacheBuilder, LruConfig};
use lru::LruCache;
use serde_json::json;
use std::{
    hint::black_box,
    sync::{Arc, Mutex},
    time::Instant,
};

const CAP: usize = 64 << 20;
const HOT: usize = 100_000;
const REPLACE: usize = 20_000;
const PRESSURE: usize = 32;
const PAIRS: usize = 20;

fn weight(key: usize) -> usize {
    [256, 512, 1280, 2048][key % 4] << 10
}

trait Policy {
    fn get(&mut self, key: usize) -> Option<usize>;
    fn insert(&mut self, key: usize) -> usize;
    fn resize(&mut self, bytes: usize);
    fn used(&self) -> usize;
}

struct Foyer(Cache<usize, usize>);
impl Foyer {
    fn new() -> Self {
        Self(
            CacheBuilder::new(CAP)
                .with_shards(1)
                .with_eviction_config(LruConfig {
                    high_priority_pool_ratio: 0.0,
                })
                .with_weighter(|key: &usize, _: &usize| weight(*key))
                .build(),
        )
    }
}
impl Policy for Foyer {
    fn get(&mut self, key: usize) -> Option<usize> {
        self.0.get(&key).map(|entry| *entry.value())
    }
    fn insert(&mut self, key: usize) -> usize {
        *self.0.insert(key, key).value()
    }
    fn resize(&mut self, bytes: usize) {
        assert!(self.0.resize(bytes).is_ok());
    }
    fn used(&self) -> usize {
        self.0.usage()
    }
}

struct SyncLru {
    entries: LruCache<usize, Arc<usize>>,
    used: usize,
    limit: usize,
}
impl SyncLru {
    fn new() -> Self {
        Self {
            entries: LruCache::unbounded(),
            used: 0,
            limit: CAP,
        }
    }
    fn trim(&mut self, remaining: usize) {
        while self.used > remaining {
            let Some((oldest, _)) = self.entries.pop_lru() else {
                panic!("missing block")
            };
            self.used -= weight(oldest);
        }
    }
}
impl Policy for SyncLru {
    fn get(&mut self, key: usize) -> Option<usize> {
        self.entries.get(&key).cloned().map(|value| *value)
    }
    fn insert(&mut self, key: usize) -> usize {
        let value = Arc::new(key);
        self.trim(self.limit - weight(key));
        assert!(self.entries.put(key, value.clone()).is_none());
        self.used += weight(key);
        *value
    }
    fn resize(&mut self, bytes: usize) {
        self.limit = bytes;
        self.trim(bytes);
    }
    fn used(&self) -> usize {
        self.used
    }
}

fn sample(name: &str, cache: impl Policy) -> serde_json::Value {
    let state = Mutex::new(cache);
    let access = || state.lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..64 {
        assert_eq!(access().insert(i), i);
    }
    assert_eq!(access().used(), CAP);
    let now = Instant::now();
    for i in 0..HOT {
        let key = black_box(i & 63);
        assert_eq!(access().get(key), Some(key));
    }
    let hot = now.elapsed().as_nanos();
    // Restore oldest-first order so the weight of each new key equals
    // that of the key displaced at the front of the list.
    for i in 0..64 {
        assert_eq!(access().get(i), Some(i));
    }
    let now = Instant::now();
    for i in 64..REPLACE + 64 {
        assert_eq!(access().insert(black_box(i)), i);
    }
    let replace = now.elapsed().as_nanos();
    assert_eq!(access().used(), CAP);
    let mut first = REPLACE;
    let now = Instant::now();
    for _ in 0..PRESSURE {
        access().resize(CAP / 2);
        assert_eq!(access().used(), CAP / 2);
        assert_eq!(access().get(first), None);
        assert_eq!(access().get(first + 63), Some(first + 63));
        access().resize(CAP);
        for i in first + 64..first + 96 {
            assert_eq!(access().insert(i), i);
        }
        assert_eq!(access().used(), CAP);
        first += 32;
    }
    let pressure = now.elapsed().as_nanos();
    json!({"library": name, "hot_ns": hot, "replace_ns": replace, "pressure_ns": pressure})
}

fn main() {
    let mut samples = Vec::new();
    for i in 0..=PAIRS {
        let pair = if i % 2 == 1 {
            [sample("foyer", Foyer::new()), sample("lru", SyncLru::new())]
        } else {
            [sample("lru", SyncLru::new()), sample("foyer", Foyer::new())]
        };
        if i > 0 {
            samples.push(pair);
        }
    }
    println!(
        "{}",
        json!({
            "scope": "policy only, logical byte weights, one outer mutex, no I/O",
            "capacity_bytes": CAP, "weights_kib": [256,512,1280,2048],
            "hot": HOT, "replace": REPLACE, "pressure": PRESSURE,
            "warmup_pairs": 1, "pairs": samples
        })
    );
}
