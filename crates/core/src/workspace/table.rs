use crate::{Error, Result};

fn overflow() -> Error {
    Error::InvalidArgument("workspace table size overflow".into())
}

/// Hash table buckets, control tail and alignment for a requested capacity.
pub(crate) fn table_bytes<K, V>(required: usize) -> Result<usize> {
    if required == 0 {
        return Ok(0);
    }
    let buckets = required
        .checked_mul(8)
        .ok_or_else(overflow)?
        .div_ceil(7)
        .max(4)
        .checked_next_power_of_two()
        .ok_or_else(overflow)?;
    let bytes = buckets
        .checked_mul(size_of::<(K, V)>() + 1)
        .and_then(|v| v.checked_add(32 + align_of::<(K, V)>()))
        .ok_or_else(overflow)?;
    Ok(bytes)
}

impl super::Workspace {
    pub fn set<K: Eq + std::hash::Hash>(&self, capacity: usize) -> Result<SearchMap<K, ()>> {
        self.check_cancelled()?;
        let mut table = SearchMap::new(self);
        table.reserve_to(capacity)?;
        Ok(table)
    }
}

/// Append-only table. A growth lease covers buckets, control bytes and
/// alignment while the old table is still live. Access within capacity is
/// local. No mutable deref: callers cannot accidentally grow without admission.
pub struct SearchMap<K, V> {
    values: ahash::AHashMap<K, V>,
    lease: Option<crate::WorkspaceLease>,
    work: crate::Workspace,
}

impl<K, V> std::ops::Deref for SearchMap<K, V> {
    type Target = ahash::AHashMap<K, V>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<K: Eq + std::hash::Hash, V> SearchMap<K, V> {
    pub fn new(work: &crate::Workspace) -> Self {
        Self {
            values: ahash::AHashMap::new(),
            lease: None,
            work: work.clone(),
        }
    }

    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.values.get_mut(key)
    }

    #[cold]
    fn reserve_to(&mut self, required: usize) -> Result<()> {
        // Hash tables keep at least one empty bucket, then 1/8 slack.
        // Reserve for a power-of-two group including the control tail.
        if required <= self.values.capacity() {
            return Ok(());
        }
        self.work.check_cancelled()?;
        let additional = required - self.values.len();
        let bytes = table_bytes::<K, V>(required)?;
        let mut next = self.work.lease_bytes(bytes)?;
        self.values
            .try_reserve(additional)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        next.quota
            .resize_host_to(table_bytes::<K, V>(self.values.capacity())?)?;
        self.lease = Some(next);
        Ok(())
    }

    pub fn entry(&mut self, key: K) -> Result<std::collections::hash_map::Entry<'_, K, V>> {
        if self.values.len() == self.values.capacity() && !self.values.contains_key(&key) {
            self.reserve_to(self.values.len().checked_add(1).ok_or_else(overflow)?)?;
        }
        Ok(self.values.entry(key))
    }

    pub fn insert(&mut self, key: K, value: V) -> Result<()> {
        match self.entry(key)? {
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                slot.insert(value);
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(value);
            }
        }
        Ok(())
    }
}

impl<K: Eq + std::hash::Hash> SearchMap<K, ()> {
    pub fn mark(&mut self, key: K) -> Result<bool> {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.entry(key)? {
            slot.insert(());
            return Ok(true);
        }
        Ok(false)
    }
}
