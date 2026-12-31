use super::*;
use Resource::{Device, Host, Scratch};
use std::sync::{
    Barrier,
    atomic::{AtomicUsize, Ordering},
};

const MIB: usize = 1 << 20;

#[test]
fn plugin_capacity_is_charged_only_when_each_column_arrives() -> Result<()> {
    let budget = ResourceBudget::new("plugin", [(Host, 40)]);
    let mut values = Vec::with_capacity(5);
    values.extend([1_u32, 2, 3]);
    let ptr = values.as_ptr();
    let first = budget.adopt_column(3, values)?;
    assert_eq!(first.as_ptr(), ptr);
    assert_eq!(budget.usage(Host)?.resident_bytes, 20);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 20);
    assert!(matches!(
        budget.adopt_column(3, vec![1_u32; 2]),
        Err(Error::InvalidArgument(_))
    ));
    let mut excess = Vec::with_capacity(4);
    excess.extend([1_u32, 2, 3]);
    assert!(matches!(
        budget.adopt_column(3, excess),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, 20);
    let second = budget.adopt_column(3, vec![0_u32; 3])?;
    drop((first, second));
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn decoded_capacity_grows_or_releases_only_the_difference() -> Result<()> {
    let budget = ResourceBudget::new("import", [(Host, 20)]);
    let data = budget.reserve(&[(Host, 8)])?.retain_decoded(12)?;
    assert_eq!(budget.usage(Host)?.resident_bytes, 12);
    assert!(matches!(
        budget.reserve(&[(Host, 4)])?.retain_decoded(8),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, 12);
    drop(data);
    let small = budget.reserve(&[(Host, 16)])?.retain_decoded(4)?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, 4);
    drop(small);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn empty_columns_need_no_host_credit() -> Result<()> {
    let budget = ResourceBudget::new("empty", [(Host, 128)]);
    let empty = budget.reserve(&[(Host, 0)])?.into_resident(0)?;
    assert!(budget.reserve(&[(Host, 0)])?.into_resident(1).is_err());
    let discarded = budget.reserve(&[(Host, 32)])?.into_resident(0)?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    drop((empty, discarded));
    assert_eq!(budget.usage(Host)?.resident_bytes, 0);
    Ok(())
}

#[test]
fn concurrent_requests_share_one_worker_quota() -> Result<()> {
    for (resource, cap, size, workers, accepted) in
        [(Host, 1024, 700, 2, 1), (Scratch(0), 256, 80, 8, 3)]
    {
        let budget = ResourceBudget::new("worker-1", [(resource, cap * MIB)]);
        let barrier = Barrier::new(workers);
        let granted = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    barrier.wait();
                    let reservation = budget.reserve(&[(resource, size * MIB)]);
                    if reservation.is_ok() {
                        granted.fetch_add(1, Ordering::Relaxed);
                    }
                    barrier.wait();
                    drop(reservation);
                });
            }
        });
        assert_eq!(granted.into_inner(), accepted);
        let state = budget.usage(resource)?;
        assert_eq!(state.peak_bytes, accepted * size * MIB);
        assert_eq!(state.reserved_bytes, 0);
    }
    Ok(())
}

#[test]
fn shared_layout_and_result_outlive_their_producer() -> Result<()> {
    let budget = ResourceBudget::new("local", [(Host, 1024 * MIB)]);
    let layout = Arc::new(budget.reserve(&[(Host, 600 * MIB)])?);
    let view = Arc::clone(&layout);
    let mut first = budget.reserve(&[(Host, 180 * MIB)])?;
    assert!(budget.reserve(&[(Host, 180 * MIB)]).is_err());
    let result = Arc::new(first.split(Host, 32 * MIB)?);
    let inflight = Arc::clone(&result);
    drop(first);
    drop(layout);
    let second = budget.reserve(&[(Host, 180 * MIB)])?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, 812 * MIB);
    drop(result);
    drop(second);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 632 * MIB);
    drop(inflight);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 600 * MIB);
    drop(view);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn device_registration_never_relaxes_an_existing_policy() -> Result<()> {
    let budget = ResourceBudget::new("worker-7", [(Device(1), 10)]);
    budget.set_limit(Device(2), None)?;
    for id in 0..=2 {
        budget.register_device_limit(id, 100)?;
        budget.register_device_limit(id, 1000)?;
    }
    assert_eq!(budget.usage(Device(0))?.limit_bytes, Some(100));
    assert_eq!(budget.usage(Device(1))?.limit_bytes, Some(10));
    assert_eq!(budget.usage(Device(2))?.limit_bytes, None);
    let _held = budget.reserve(&[(Device(0), 80), (Device(1), 8)])?;
    for (id, expected) in [(0, Some(0)), (1, Some(0)), (2, None)] {
        assert!(matches!(budget.reserve(&[(Device(id), 1)]),
            Err(Error::BudgetExceeded { worker, resource: Device(slot), available_bytes, .. })
                if worker == "worker-7" && slot == id && available_bytes == expected));
    }
    Ok(())
}

#[test]
fn failure_leaves_every_resource_unchanged() -> Result<()> {
    let budget = ResourceBudget::new("worker-2", [(Host, 100), (Device(1), 50)]);
    assert!(matches!(budget.reserve(&[(Host, 40), (Device(1), 51)]),
        Err(Error::BudgetExceeded { worker, resource: Device(1), available_bytes: Some(40), .. }) if worker=="worker-2"));
    assert_eq!(budget.usage(Host)?.peak_bytes, 0);
    assert!(matches!(
        budget.reserve(&[(Scratch(2), 1)]),
        Err(Error::BudgetExceeded {
            available_bytes: None,
            ..
        })
    ));
    assert!(budget.reserve(&[(Host, usize::MAX), (Host, 1)]).is_err());
    let mut exact = budget.reserve(&[(Host, 40), (Host, 40)])?;
    assert!(budget.set_limit(Host, Some(99)).is_err());
    assert!(exact.grow(&[(Device(1), 10), (Host, 1)]).is_err());
    assert_eq!(budget.usage(Device(1))?.reserved_bytes, 0);
    drop(exact);

    let fail = || -> Result<()> {
        let _quota = budget.reserve(&[(Host, 80), (Device(1), 40)])?;
        let mut buffer = Vec::<u64>::new();
        buffer
            .try_reserve(usize::MAX)
            .map_err(|e| Error::Runtime(e.to_string()))
    };
    assert!(fail().is_err());
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Device(1))?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn watermark_survives_growth_residency_and_concurrent_promises() -> Result<()> {
    let budget = ResourceBudget::new("local", [(Host, 10_000), (Scratch(0), 101)]);
    let raw = budget.usage(Host)?;
    assert_eq!(raw.watermark_pct, 80);
    assert_eq!(raw.available_bytes(None), None);
    assert_eq!(raw.available_bytes(Some(1_001)), Some(800));
    assert_eq!(
        raw.usable_bytes(usize::MAX),
        usize::MAX - usize::MAX.div_ceil(5)
    );
    assert_eq!(
        budget.usage(Scratch(0))?.available_bytes(Some(101)),
        Some(101)
    );
    let mut first = budget.reserve_measured(&[(Host, 600)], || [(Host, 1_000)])?;
    assert!(
        first
            .grow_measured(&[(Host, 201)], || [(Host, 1_000)])
            .is_err()
    );
    first.grow_measured(&[(Host, 100)], || [(Host, 1_000)])?;
    let resident = first.into_resident(700)?;
    assert_eq!(budget.usage(Host)?.available_bytes(Some(300)), Some(100));
    let pending = budget.reserve_measured(&[(Host, 100)], || [(Host, 300)])?;
    assert!(
        budget
            .reserve_measured(&[(Host, 1)], || [(Host, 300)])
            .is_err()
    );
    assert_eq!(budget.usage(Host)?.peak_bytes, 800);
    drop(pending);
    drop(resident);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn custom_worker_watermark_applies_to_new_limits_and_rejects_unsafe_values() -> Result<()> {
    for pct in [0, 100, 255] {
        assert!(ResourceBudget::with_memory_watermark("bad", [], pct).is_err());
    }
    let budget = ResourceBudget::with_memory_watermark("worker", [(Host, 101)], 65)?;
    budget.set_limit(Device(0), Some(101))?;
    let token = budget.reserve(&[(Host, 65), (Device(0), 65)])?;
    assert!(budget.set_limit(Host, Some(99)).is_err());
    assert!(budget.reserve(&[(Device(0), 1)]).is_err());
    drop(token);
    assert_eq!(budget.usage(Host)?.available_bytes(Some(101)), Some(65));
    Ok(())
}

#[test]
fn retained_result_moves_only_its_capacity_without_another_admission() -> Result<()> {
    let budget = ResourceBudget::new("owner", [(Host, 100)]);
    let mut state = budget.reserve(&[(Host, 80)])?.into_resident(80)?;
    let mut data = Vec::with_capacity(8);
    data.extend([1.0_f32, 2., 3.]);
    let original = data.as_ptr();
    let result = state.take_buffer(data)?;
    assert_eq!(result.as_ptr(), original);
    assert_eq!(budget.usage(Host)?.resident_bytes, 80);
    assert!(state.take_buffer(vec![0u8; 49]).is_err());
    assert_eq!(budget.usage(Host)?.reserved_bytes, 80);
    drop(state);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 32);
    let mut iter = result.into_iter();
    assert_eq!(iter.next(), Some(1.));
    assert_eq!(budget.usage(Host)?.resident_bytes, 32);
    drop(iter);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Host)?.peak_bytes, 80);
    assert!(budget.reserve_output::<f32>(usize::MAX).is_err());
    assert!(
        budget
            .reserve_output::<f32>(2)?
            .into_buffer(vec![0f32; 3])
            .is_err()
    );
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    let empty = budget
        .reserve_output::<f32>(0)?
        .into_buffer(Vec::<f32>::new())?;
    assert!(empty.is_empty());
    Ok(())
}

#[test]
fn arrow_slices_keep_the_original_column_and_quota() -> Result<()> {
    let budget = ResourceBudget::new("arrow", [(Host, 20)]);
    let data = vec![7_u32, 11, 13, 17];
    let original = data.as_ptr();
    let labels = budget
        .reserve_output::<u32>(4)?
        .into_buffer(data)?
        .into_arrow();
    assert_eq!(labels.values().as_ptr(), original);
    let part = labels.slice(1, 2);
    drop(labels);
    assert_eq!(part.values().as_ref(), &[11, 13]);
    assert_eq!(budget.usage(Host)?.resident_bytes, 16);
    assert!(budget.reserve_output::<u32>(1).is_err());
    drop(part);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}
