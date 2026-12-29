//! One permutation of global IDs for exact buckets and closed time windows.
//! The same lookup is used by resident and streamed requests. No per-key
//! vectors or per-row allocations, even if every vertex has a different key.
use rayon::prelude::*;
use tg_backend::{CandidateBlocking, EdgeDirectionMode, EdgeKernelSpec, NodeFeatureTable};
use tg_core::{Error, Result};

enum Keys<'a> {
    Integer(&'a [i64]),
    Float(&'a [f32]),
}

pub(super) struct OrderedIndex<'a> {
    order: Vec<u32>,
    lookup: Lookup<'a>,
}

pub(super) struct Lookup<'a> {
    keys: Keys<'a>,
    window: Option<f64>,
    forward: bool,
    backward: bool,
}

impl<'a> OrderedIndex<'a> {
    pub(super) fn build(nodes: &'a NodeFeatureTable, spec: &EdgeKernelSpec) -> Result<Self> {
        let mut order = Vec::new();
        order
            .try_reserve_exact(nodes.num_nodes)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        order.resize(nodes.num_nodes, 0);
        let lookup = Lookup::new(nodes, spec)?;
        lookup.sort(&mut order);
        Ok(Self { order, lookup })
    }

    pub(super) fn neighbors(&self, u: usize) -> &[u32] {
        self.lookup.candidates(&self.order, u, 0, 0, 0)
    }
}

impl<'a> Lookup<'a> {
    pub(super) fn new(nodes: &'a NodeFeatureTable, spec: &EdgeKernelSpec) -> Result<Self> {
        let (col, window, directed) = match &spec.blocking {
            CandidateBlocking::BucketBy { col } => (col, None, false),
            CandidateBlocking::WindowBy {
                col,
                window,
                forward_only,
            } => (col, Some(*window), *forward_only),
            _ => {
                return Err(Error::InvalidArgument(
                    "expected a bucket or window rule".into(),
                ));
            }
        };
        let keys = if let Some((_, values)) = nodes.find_i64_col(col) {
            Keys::Integer(values)
        } else {
            let (_, values) = nodes.find_f32_col(col).ok_or_else(|| {
                Error::InvalidArgument(format!("missing candidate column '{col}'"))
            })?;
            if window.is_some() && values.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidArgument("nonfinite window coordinate".into()));
            }
            Keys::Float(values)
        };
        Ok(Self {
            keys,
            window,
            forward: directed && spec.direction == EdgeDirectionMode::Forward,
            backward: directed && spec.direction == EdgeDirectionMode::Reverse,
        })
    }

    pub(super) fn sort(&self, order: &mut [u32]) {
        for (id, slot) in order.iter_mut().enumerate() {
            *slot = id as u32;
        }
        match (&self.keys, self.window) {
            (Keys::Integer(values), _) => {
                order.par_sort_unstable_by_key(|&v| (values[v as usize], v))
            }
            (Keys::Float(values), Some(_)) => {
                // Numeric windows tie signed zero. Buckets use raw bits.
                order.par_sort_unstable_by(|&a, &b| {
                    values[a as usize]
                        .partial_cmp(&values[b as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
            }
            (Keys::Float(values), None) => {
                order.par_sort_unstable_by_key(|&v| (values[v as usize].to_bits(), v))
            }
        }
    }

    pub(super) fn span(&self, first: usize, last: usize) -> tg_backend::RuleSpan {
        use tg_backend::RuleSpan;
        match (&self.keys, self.window) {
            (Keys::Integer(values), _) => RuleSpan::Integer(values[first], values[last]),
            (Keys::Float(values), Some(_)) => RuleSpan::Float(values[first], values[last]),
            (Keys::Float(values), None) => RuleSpan::Integer(
                values[first].to_bits().into(),
                values[last].to_bits().into(),
            ),
        }
    }

    pub(super) fn candidates<'b>(
        &self,
        order: &'b [u32],
        u: usize,
        source_start: usize,
        target_start: usize,
        target_row: usize,
    ) -> &'b [u32] {
        let global_u = source_start + u;
        let select = |v: u32| (target_row + v as usize, target_start + v as usize);
        match (&self.keys, self.window) {
            (Keys::Integer(values), None) => {
                let key = values[u];
                let start = order.partition_point(|&v| values[select(v).0] < key);
                let end = order.partition_point(|&v| values[select(v).0] <= key);
                &order[start..end]
            }
            (Keys::Float(values), None) => {
                let key = values[u].to_bits();
                let start = order.partition_point(|&v| values[select(v).0].to_bits() < key);
                let end = order.partition_point(|&v| values[select(v).0].to_bits() <= key);
                &order[start..end]
            }
            (Keys::Integer(values), Some(width)) => {
                let key = i128::from(values[u]);
                self.range(
                    order,
                    |v| {
                        let (row, id) = select(v);
                        (i128::from(values[row]), id)
                    },
                    (key, global_u),
                    key.saturating_sub(width as i128),
                    key.saturating_add(width as i128),
                )
            }
            (Keys::Float(values), Some(width)) => {
                let key = f64::from(values[u]);
                self.range(
                    order,
                    |v| {
                        let (row, id) = select(v);
                        (f64::from(values[row]), id)
                    },
                    (key, global_u),
                    key - width,
                    key + width,
                )
            }
        }
    }

    #[inline]
    fn range<'b, T: PartialOrd + Copy>(
        &self,
        order: &'b [u32],
        key: impl Fn(u32) -> (T, usize),
        root: (T, usize),
        low: T,
        high: T,
    ) -> &'b [u32] {
        let start = order.partition_point(|&id| {
            if self.forward {
                key(id) < root
            } else {
                key(id).0 < low
            }
        });
        let end = order.partition_point(|&id| {
            if self.backward {
                key(id) <= root
            } else {
                key(id).0 <= high
            }
        });
        &order[start..end]
    }
}
