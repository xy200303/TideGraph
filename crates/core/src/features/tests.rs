use super::*;
use arrow_array::{ListArray, RecordBatch, StringArray};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use std::fs::{self, File};

fn worker(host_bytes: usize) -> Arc<ResourceBudget> {
    ResourceBudget::new(
        "feature-test",
        [
            (Resource::Host, host_bytes),
            (Resource::Scratch(0), 64 << 20),
        ],
    )
}

fn parquet(path: &Path) -> Result<()> {
    let child = Arc::new(Field::new("item", DataType::Utf8, true));
    let items = ListArray::try_new(
        Arc::clone(&child),
        OffsetBuffer::new(vec![0, 4, 4, 6, 7, 8].into()),
        Arc::new(StringArray::from(vec![
            Some("x|y"),
            Some("b"),
            None,
            Some("b"),
            Some("b"),
            Some("a\nz"),
            Some("b"),
            Some("x|y"),
        ])),
        None,
    )?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("tags", DataType::List(child), false),
        Field::new("ignored", DataType::Utf8, false),
        Field::new("user", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(items),
            Arc::new(StringArray::from(vec!["z"; 5])),
            Arc::new(StringArray::from(vec!["0", "1", "2", "3", "4"])),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(File::create(path)?, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

#[test]
fn projected_parquet_matches_independent_encoding_and_preserves_dictionary() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let file = root.join("features.parquet");
    parquet(&file)?;
    let budget = worker(32 << 20);
    let opts = FeatureLoadOpts::new()
        .with_columns("user", "tags")
        .with_cache_dir(&root)
        .with_tile_nodes(2);
    let load = |mode| {
        read_features(
            &file,
            FeatureFormat::Parquet,
            &opts.clone().with_mode(mode),
            &budget,
        )
    };
    let LoadedFeatures::Full(full) = load(LoadMode::Full)? else {
        panic!()
    };
    assert_eq!(full.indptr, [0, 2, 2, 4, 5, 6]);
    assert_eq!(full.indices, [1, 2, 0, 2, 2, 1]);
    let names: Vec<String> = ["a\nz", "x|y", "b"].into_iter().map(String::from).collect();
    assert_eq!(full.entity_names.as_ref(), Some(&names));
    assert_eq!(
        full.idf_weights,
        [3f32, 2., 1.5].map(|v| ((v as f64).ln() + 0.1) as f32)
    );
    let LoadedFeatures::Lazy(disk) = load(LoadMode::Lazy)? else {
        panic!()
    };
    assert_eq!(disk.num_tiles, 3);
    // Compare the bytes sent to the Worker. Materializing would recompute them.
    let first = disk.load_shard(0)?;
    assert_eq!(first.node_weight_sums[1].to_bits(), 0f32.to_bits());
    for (disk_sum, full_sum) in first.node_weight_sums.iter().zip(&full.node_weight_sums) {
        assert_eq!(disk_sum.to_bits(), full_sum.to_bits());
    }
    assert_eq!(disk.slice_tile(1, usize::MAX)?.indices, [0, 2, 2, 1]);
    let restored = disk.materialize_in_memory()?;
    assert_eq!(restored.node_names, full.node_names);
    assert_eq!(restored.entity_names, full.entity_names);
    assert_eq!(restored.indptr, full.indptr);
    assert_eq!(restored.indices, full.indices);
    assert_eq!(restored.idf_weights, full.idf_weights);
    assert_eq!(restored.node_weight_sums, full.node_weight_sums);
    let LoadedFeatures::Lazy(warm) = load(LoadMode::Lazy)? else {
        panic!()
    };
    assert_eq!(warm.cache_dir, disk.cache_dir);
    let unweighted = opts
        .clone()
        .with_mode(LoadMode::Lazy)
        .with_weighted_idf(false);
    let LoadedFeatures::Lazy(unit) =
        read_features(&file, FeatureFormat::Parquet, &unweighted, &budget)?
    else {
        panic!()
    };
    assert_ne!(unit.cache_dir, disk.cache_dir);
    assert_eq!(unit.idf_weights.as_slice(), [1.; 3]);
    // A swapped tail shard is detected on access, without decoding other shards.
    let shards = disk.cache_dir.join("shards");
    fs::copy(
        shards.join("shard_2.nodes.arrow"),
        shards.join("shard_1.nodes.arrow"),
    )?;
    assert!(disk.load_shard(1).is_err());
    assert_eq!(disk.load_shard(0)?.indices, [1, 2]);
    drop((full, disk, warm, restored, unit));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn auto_uses_measured_rows_and_releases_quota_on_failure() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let file = root.join("features.csv");
    let mut input = String::from("id,tags\n");
    for i in 0..12_000 {
        input.push_str(&format!("n{i},a|b|a\n"));
    }
    fs::write(&file, input)?;
    let budget = worker(512 << 10);
    let opts = FeatureLoadOpts::new().with_cache_dir(&root);
    let load = |opts: &FeatureLoadOpts| read_features(&file, FeatureFormat::Csv, opts, &budget);
    assert!(matches!(
        load(&opts.clone().with_mode(LoadMode::Full)),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    let LoadedFeatures::Lazy(disk) = load(&opts)? else {
        panic!()
    };
    assert_eq!(disk.num_nodes, 12_000);
    assert!(disk.num_tiles > 1);
    assert_eq!(disk.load_shard(0)?.indices.len(), disk.tile_nodes * 2);
    assert!(matches!(
        disk.materialize_in_memory(),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    drop(disk);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    let mut limited = opts.clone();
    limited.host_limit_bytes = Some(0);
    for mode in [LoadMode::Lazy, LoadMode::Full, LoadMode::Auto] {
        limited.mode = mode;
        assert!(matches!(load(&limited), Err(Error::BudgetExceeded { .. })));
    }
    budget.set_limit(Resource::Host, Some(8 << 20))?;
    let LoadedFeatures::Full(full) = load(&opts)? else {
        panic!()
    };
    assert!(budget.usage(Resource::Host)?.resident_bytes > 500_000);
    drop(full);
    opts.cancellation.cancel();
    assert!(matches!(load(&opts), Err(Error::Cancelled)));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn modified_second_pass_never_publishes_catalog() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let file = root.join("features.csv");
    let opts = FeatureLoadOpts::new()
        .with_cache_dir(&root)
        .with_tile_nodes(2);
    let source = Source {
        path: &file,
        opts: &opts,
        format: FeatureFormat::Csv,
    };
    let budget = worker(8 << 20);
    fs::write(&file, "id,tags\n0,a\n1,b\n")?;
    let first = source.count(&budget)?;
    fs::write(&file, "id,tags\n0,b\n1,a\n")?;
    assert!(matches!(
        catalog::load(&source, &budget, Some(first)),
        Err(Error::InvalidArgument(_))
    ));
    budget.set_limit(Resource::Scratch(0), Some(0))?;
    assert!(matches!(
        catalog::load(&source, &budget, None),
        Err(Error::BudgetExceeded {
            resource: Resource::Scratch(0),
            ..
        })
    ));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}
