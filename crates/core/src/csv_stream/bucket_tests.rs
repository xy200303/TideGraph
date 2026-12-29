use std::fs;

use super::{
    BUCKET_FLUSH_THRESHOLD_BYTES, BoundedBucketWriter, STAGING_CAPACITY_BYTES, SourceStats,
};
use crate::error::Result;

#[test]
fn small_catalog_flushes_at_its_planned_capacity() -> Result<()> {
    let dir = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let mut writer = BoundedBucketWriter::new(dir.clone())?;
    let stats = SourceStats {
        nodes: 16,
        entries: 200_000,
        temporal: true,
        ..Default::default()
    };
    let (cap, growth) = stats.bucket_staging_bytes(8);
    assert_eq!(cap, 2 * growth);
    assert!(cap < STAGING_CAPACITY_BYTES);
    writer.staging_limit_bytes = cap;
    for row in 0..stats.entries {
        writer.push(row % 2, 1, 2, 1., Some(row as i64))?;
        assert!(writer.retained_bytes < cap);
    }
    writer.flush_all()?;
    for bucket in 0..2 {
        assert_eq!(
            fs::metadata(dir.join(format!("bucket_{bucket}.bin")))?.len(),
            2_000_000
        );
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn rotating_hot_buckets_count_retained_capacity() -> Result<()> {
    let dir = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let mut writer = BoundedBucketWriter::new(dir.clone())?;
    let per_bucket = BUCKET_FLUSH_THRESHOLD_BYTES.div_ceil(20);
    for bucket in 0..140 {
        for row in 0..per_bucket {
            writer.push(bucket, 1, 2, 1., Some(row as i64))?;
        }
        let allocated: usize = writer.buffers.iter().map(Vec::capacity).sum();
        assert_eq!(writer.retained_bytes, allocated);
        assert!(allocated < STAGING_CAPACITY_BYTES);
    }
    writer.flush_all()?;
    assert_eq!(writer.retained_bytes, 0);
    for bucket in 0..140 {
        let path = dir.join(format!("bucket_{bucket}.bin"));
        assert_eq!(fs::metadata(path)?.len() as usize, 20 * per_bucket);
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}
