use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn main() {
    let mut outputs = vec![0_usize; 262_144];
    println!("sample,items,init_calls");
    for run in 1..=20 {
        let calls = AtomicUsize::new(0);
        outputs.par_iter_mut().enumerate().for_each_init(
            || calls.fetch_add(1, Ordering::Relaxed) + 1,
            |job_id, (i, output)| {
                *output = std::hint::black_box(*job_id) + i;
            },
        );
        let total = calls.load(Ordering::Relaxed);
        assert!(
            outputs
                .iter()
                .enumerate()
                .all(|(i, &v)| v > i && v <= i + total)
        );
        println!("{run},{},{total}", outputs.len());
    }
}
