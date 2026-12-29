//! A single-layer CPU Pull membership probe. No graph I/O or end-to-end BFS timing.
use fixedbitset::FixedBitSet;
use roaring::RoaringBitmap;
use std::hint::black_box;
use std::time::Instant;

const DEGREE: usize = 8;
const ROWS: usize = 131_072;
const CURRENT: u32 = 5;
const SAMPLES: usize = 15;
const WARMUPS: usize = 3;

fn random(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as u32
}

// Each row stands for one unvisited target. Only its predecessors are probed.
// Returning a flag for every row lets us verify that early exits are identical.
#[inline(never)]
fn scan(rows: &[[u32; DEGREE]], flags: &mut [bool], has: impl Fn(u32) -> bool) {
    for (row, flag) in rows.iter().zip(flags) {
        *flag = row.iter().copied().any(&has);
    }
}

fn run(n: usize, divisor: usize) {
    let mut seed = 0xd8ad_2d15_763a_f093;
    let mut dist = vec![u32::MAX; n];
    let mut active = Vec::with_capacity(n / divisor);
    while active.len() < n / divisor {
        let v = random(&mut seed) as usize % n;
        if dist[v] != CURRENT {
            active.push(v as u32);
            dist[v] = CURRENT;
        }
    }
    active.sort_unstable();
    for v in &mut dist {
        if *v != CURRENT && random(&mut seed).is_multiple_of(4) {
            *v = CURRENT - 1;
        }
    }
    let mut rows = vec![[0; DEGREE]; ROWS];
    for row in &mut rows {
        for x in row {
            *x = random(&mut seed) % n as u32;
        }
    }
    let mut expected = vec![false; ROWS];
    scan(&rows, &mut expected, |u| active.binary_search(&u).is_ok());
    let hits = expected.iter().filter(|&&b| b).count();
    let mut flags = vec![false; ROWS];
    let mut byte_mask = vec![false; n];
    let mut words = vec![0_u64; n.div_ceil(64)];
    let mut bits = FixedBitSet::with_capacity(n);
    let mut compressed = RoaringBitmap::new();

    let names = [
        "dist",
        "bool_new",
        "bool_reuse",
        "u64_reuse",
        "fixed",
        "roaring",
    ];
    for trial in 0..SAMPLES + WARMUPS {
        for offset in 0..names.len() {
            let method = names[(offset + trial) % names.len()];
            // Avoid recording formatting and checking work in the measured interval.
            let start = Instant::now();
            let ready;
            match method {
                "dist" => {
                    ready = start;
                    scan(&rows, &mut flags, |u| dist[u as usize] == CURRENT);
                }
                "bool_new" => {
                    let mut fresh = vec![false; n];
                    for &v in &active {
                        fresh[v as usize] = true;
                    }
                    ready = Instant::now();
                    scan(&rows, &mut flags, |u| fresh[u as usize]);
                }
                "bool_reuse" => {
                    byte_mask.fill(false);
                    for &v in &active {
                        byte_mask[v as usize] = true;
                    }
                    ready = Instant::now();
                    scan(&rows, &mut flags, |u| byte_mask[u as usize]);
                }
                // Model the word layout of TG BitVisitMap on validated local IDs.
                // This omits its grow-on-demand branch and is not a call into TG.
                "u64_reuse" => {
                    words.fill(0);
                    for &v in &active {
                        words[v as usize >> 6] |= 1_u64 << (v & 63);
                    }
                    ready = Instant::now();
                    scan(&rows, &mut flags, |u| {
                        words[u as usize >> 6] & (1_u64 << (u & 63)) != 0
                    });
                }
                "fixed" => {
                    bits.clear();
                    for &v in &active {
                        bits.insert(v as usize);
                    }
                    ready = Instant::now();
                    scan(&rows, &mut flags, |u| bits.contains(u as usize));
                }
                "roaring" => {
                    compressed.clear();
                    for &v in &active {
                        compressed.insert(v);
                    }
                    ready = Instant::now();
                    scan(&rows, &mut flags, |u| compressed.contains(u));
                }
                _ => unreachable!(),
            }
            black_box(&flags);
            let end = Instant::now();
            assert_eq!(flags, expected);
            if trial >= WARMUPS {
                let sample = trial - WARMUPS + 1;
                let k = active.len();
                let prep_ns = (ready - start).as_nanos();
                let scan_ns = (end - ready).as_nanos();
                let total_ns = (end - start).as_nanos();
                println!(
                    "{n},{k},{ROWS},{DEGREE},{hits},{method},{sample},{prep_ns},{scan_ns},{total_ns}"
                );
            }
        }
    }
}

fn main() {
    println!("nodes,active,rows,degree,hits,method,sample,prep_ns,scan_ns,total_ns");
    for n in [262_144, 8_388_608] {
        for divisor in [1024, 8, 2] {
            run(n, divisor);
        }
    }
}
