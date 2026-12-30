//! A bipartite owner keeps node scores across both phases. Only feature
//! contributions and scaled feature scores cross the worker boundary.
use crate::{device::Device, memory::reserve};
use rayon::prelude::*;
use tg_backend::{BipartiteShardView, Engine, symmetric::column};
use tg_core::workspace::staging;
use tg_core::{EntityTileShard, Error, Resident, Result};

pub(crate) mod flight;

pub(crate) fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("implicit_ppr: {reason}"))
}

pub(crate) struct Input {
    pub tile: EntityTileShard,
    pub idf: Vec<f32>,
    pub seed: Vec<f32>,
}

impl Input {
    /// Frequencies count incidence in the original table. Remapping preserves
    /// the row order and the precomputed sum, including zero-weight rows.
    pub fn project(
        mut tile: EntityTileShard,
        idf: &[f32],
        seed: &[f32],
        df: &mut [u32],
    ) -> Result<(Self, Vec<u32>)> {
        if tile.num_entities != idf.len() || df.len() != idf.len() || seed.len() != tile.num_nodes {
            return Err(invalid("input dimensions"));
        }
        let mut keys = tile.indices.clone();
        keys.sort_unstable();
        keys.dedup();
        let mut weights = staging::column(keys.len())?;
        for &k in &keys {
            weights.push(
                *idf.get(k as usize)
                    .ok_or_else(|| invalid("unknown feature"))?,
            );
        }
        for k in &mut tile.indices {
            let count = &mut df[*k as usize];
            *count = count
                .checked_add(1)
                .ok_or_else(|| invalid("feature frequency overflow"))?;
            *k = keys
                .binary_search(k)
                .map_err(|_| invalid("missing feature"))? as u32;
        }
        tile.num_entities = keys.len();
        keys.shrink_to_fit();
        Ok((
            Self {
                tile,
                idf: weights,
                seed: staging::copy(seed)?,
            },
            keys,
        ))
    }
}

pub(crate) struct Owner {
    input: Input,
    device: Option<Device>,
    pub current: Vec<f32>,
    next: Vec<f32>,
    _memory: Resident,
}

impl Owner {
    pub fn bind(engine: &Engine, input: Input, mut grant: tg_core::Reservation) -> Result<Self> {
        let tile = &input.tile;
        let n = tile.num_nodes;
        let k = tile.num_entities;
        if tile.indptr.len() != n + 1
            || tile.node_weight_sums.len() != n
            || tile.degrees.len() != n
            || input.seed.len() != n
            || input.idf.len() != k
            || tile.indptr.first() != Some(&0)
            || tile.indptr.last() != Some(&(tile.indices.len() as i64))
            || tile
                .indptr
                .windows(2)
                .zip(&tile.degrees)
                .any(|(pair, &degree)| pair[0].checked_add(i64::from(degree)) != Some(pair[1]))
            || tile.indices.iter().any(|&e| e as usize >= k)
        {
            return Err(invalid("invalid owner CSR or state shape"));
        }
        let bytes = 4
            * (2 * tile.indptr.capacity()
                + tile.indices.capacity()
                + tile.node_weight_sums.capacity()
                + tile.degrees.capacity()
                + input.seed.capacity()
                + input.idf.capacity()
                + 2 * n);
        // The tile was admitted before decoding. Only the two independent
        // node generations need additional live capacity here.
        grant.grow_measured(
            &[(tg_core::Resource::Host, 8 * n)],
            tg_core::Headroom::measure_host,
        )?;
        let memory = grant.into_resident(bytes)?;
        let device = if let Some(plugin) =
            tg_runtime::global_registry().resolve_shard_plugin(engine, tile.indices.len())?
        {
            let handle = plugin.upload_bipartite_shard(&BipartiteShardView {
                tile,
                idf_weights: &input.idf,
                seed_slice: &input.seed,
            })?;
            Some((plugin, handle))
        } else {
            None
        };
        Ok(Self {
            current: input.seed.clone(),
            next: column(n, 0.)?,
            input,
            device,
            _memory: memory,
        })
    }

    pub fn scatter(&self, z: &mut [f32]) -> Result<f32> {
        if z.len() != self.input.tile.num_entities {
            return Err(invalid("scatter dimensions"));
        }
        if let Some((plugin, dev)) = &self.device {
            let _scratch = reserve(size_of_val(z))?;
            let (values, dangling) = plugin.bipartite_scatter(dev, &self.current)?;
            if values.len() != z.len() {
                return Err(invalid("device scatter dimensions"));
            }
            z.copy_from_slice(&values);
            return Ok(dangling);
        }
        Ok(self.scatter_cpu(z))
    }

    fn scatter_cpu(&self, z: &mut [f32]) -> f32 {
        z.fill(0.);
        let mut dangling = 0.;
        let tile = &self.input.tile;
        for (u, &x) in self.current.iter().enumerate() {
            if x == 0. {
                continue;
            }
            let weight = tile.node_weight_sums[u];
            if weight <= 0. {
                dangling += x;
                continue;
            }
            let scaled = x / weight;
            for &e in &tile.indices[tile.indptr[u] as usize..tile.indptr[u + 1] as usize] {
                z[e as usize] += scaled * self.input.idf[e as usize];
            }
        }
        dangling
    }

    pub fn advance(&mut self, restart: f32, alpha: f32, scaled: &[f32]) -> Result<f32> {
        if scaled.len() != self.input.tile.num_entities
            || !restart.is_finite()
            || restart < 0.
            || !(0.0..1.0).contains(&alpha)
        {
            return Err(invalid("gather parameters"));
        }
        let diff = if let Some((plugin, dev)) = &self.device {
            let _scratch = reserve(self.current.len() * 4)?;
            let (values, diff) =
                plugin.bipartite_gather(dev, restart, alpha, &self.current, scaled)?;
            if values.len() != self.next.len() {
                return Err(invalid("device gather dimensions"));
            }
            self.next.copy_from_slice(&values);
            diff
        } else {
            self.gather_cpu_rayon(restart, alpha, scaled)
        };
        if !diff.is_finite() || diff < 0. {
            return Err(invalid("invalid gather residual"));
        }
        std::mem::swap(&mut self.next, &mut self.current);
        Ok(diff)
    }

    fn gather_cpu_rayon(&mut self, restart: f32, alpha: f32, scaled: &[f32]) -> f32 {
        let tile = &self.input.tile;
        self.next
            .par_iter_mut()
            .enumerate()
            .map(|(u, out)| {
                let row = &tile.indices[tile.indptr[u] as usize..tile.indptr[u + 1] as usize];
                let walk = row.iter().fold(0.0f32, |v, &k| v + scaled[k as usize]);
                *out = restart * self.input.seed[u] + alpha * walk;
                (*out - self.current[u]).abs()
            })
            .sum()
    }
}
