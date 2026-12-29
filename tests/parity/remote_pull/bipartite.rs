use super::{Engine, Mesh, Result, tg};

fn fixture(d: usize) -> Result<tg::FeatureSet> {
    let mut idf = vec![1.; d];
    idf[1] = 2.;
    idf[d - 1] = 3.;
    Ok(tg::FeatureSet::from_raw(tg::BipartiteFeatureSet::new(
        6,
        d,
        vec![0, 2, 3, 5, 6, 6, 6],
        vec![0, 1, 1, 1, d as u32 - 1, d as u32 - 1],
        idf,
        None,
        None,
    )?))
}

// Enumerate incidences directly in f64. Third owner has two dangling
// nodes and one of them carries half of the restart probability.
fn verify(got: &tg::ImplicitPprResult, steps: usize) {
    let seeds = [0.25, 0., 0.25, 0., 0.5, 0.];
    let mut x = seeds;
    let mut z = [0.; 3];
    let mut diff = 0.;
    for _ in 0..steps {
        z = [
            x[0] / 3.,
            x[0] * 2. / 3. + x[1] + x[2] * 2. / 5.,
            x[2] * 3. / 5. + x[3],
        ];
        let restart = 0.25 + 0.75 * (x[4] + x[5]);
        let walk = [
            z[0] + z[1] / 3.,
            z[1] / 3.,
            z[1] / 3. + z[2] / 2.,
            z[2] / 2.,
            0.,
            0.,
        ];
        let next = std::array::from_fn(|i| restart * seeds[i] + 0.75 * walk[i]);
        diff = x
            .iter()
            .zip(next)
            .map(|(&a, b): (&f64, f64)| (a - b).abs())
            .sum::<f64>();
        x = next;
    }
    assert_eq!(got.iterations as usize, steps);
    assert_eq!(got.node_scores.len(), x.len());
    let close = |v: f32, target: f64| assert!((v as f64 - target).abs() < 2e-6, "{v} != {target}");
    close(got.residual_l1, diff);
    close(got.node_scores.iter().sum(), 1.);
    for (&v, s) in got.node_scores.iter().zip(x) {
        close(v, s);
    }
    let entities = &got.entity_scores;
    let end = entities.len() - 1;
    for (i, s) in [0, 1, end].into_iter().zip(z) {
        close(entities[i], s);
    }
    assert!(entities[2..end].iter().all(|&v| v == 0.));
}

pub(super) fn check(cluster: &tg::ClusterHandle) -> Result<()> {
    let mut sizes = Vec::new();
    for d in [3, 65536] {
        let fs = fixture(d)?;
        let before = cluster.stats();
        let out = fs.implicit_ppr_on(&[0, 2, 4, 4], 0.75, 5, 0., cluster.engine())?;
        let after = cluster.stats();
        assert_eq!(out.entity_scores.len(), d);
        verify(&out, 5);
        let delta = (
            after.tx_bytes - before.tx_bytes,
            after.rx_bytes - before.rx_bytes,
        );
        // Probe, install, five scatter/gather pairs, export and release per owner.
        assert_eq!(after.messages_sent - before.messages_sent, 3 * (4 + 2 * 5));
        sizes.push(delta);
        eprintln!(
            "implicit_ppr d={d}, 4 active owner-feature pairs, 5 rounds: tx={} rx={}",
            delta.0, delta.1
        );
    }
    // A global array would add at least 262,132 bytes per transmission.
    // Decimal job IDs in IPC metadata may change a few padding blocks.
    assert!(sizes[0].0.abs_diff(sizes[1].0) < 4096);
    assert!(sizes[0].1.abs_diff(sizes[1].1) < 4096);
    Ok(())
}

#[test]
fn implicit_ppr_checks_device_capacity_for_each_phase() -> Result<()> {
    const CHILD: &str = "TG_TEST_IMPLICIT_PPR_DEVICE";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "remote_pull::bipartite::implicit_ppr_checks_device_capacity_for_each_phase",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    if !tg::has_wgpu_backend() {
        eprintln!("no physical wgpu adapter, implicit_ppr device quotas unmeasured");
        return Ok(());
    }
    let device = tg::Resource::Device(0);
    let budget = tg_core::process_budget();
    let cluster = tg::register_inproc_cluster_with_engine(1, Some("ippr-quota"), Engine::GpuWgpu)?;
    let fs = fixture(65536)?;
    let run = || fs.implicit_ppr_on(&[0, 2, 4, 4], 0.75, 5, 0., cluster.engine());
    // 32 resident words. Scatter adds 16 words. Gather adds 19 instead.
    for (limit, stage) in [
        (159, "implicit_ppr_shard"),
        (239, "implicit_ppr_scatter"),
        (254, "implicit_ppr_gather"),
    ] {
        budget.set_limit(device, Some(limit))?;
        let result = run();
        assert!(
            matches!(&result,Err(tg::Error::BackendUnsupported{algorithm,..}) if algorithm==stage),
            "{result:?}"
        );
        assert_eq!(budget.usage(device)?.reserved_bytes, 0);
    }
    budget.set_limit(device, Some(255))?;
    verify(&run()?, 5);
    assert_eq!(budget.usage(device)?.peak_bytes, 204);
    assert_eq!(budget.usage(device)?.reserved_bytes, 0);
    assert!(cluster.unregister());
    eprintln!("physical implicit_ppr device bytes: 128 resident, 192 scatter, 204 gather peak");
    Ok(())
}

#[test]
fn implicit_ppr_scales_with_subscriptions_and_preserves_dangling_mass() -> Result<()> {
    let mesh = Mesh::new("ippr-sparse", false)?;
    check(&mesh.cluster)?;
    mesh.verify_traffic();
    let cpu = tg::register_inproc_cluster_with_engine(3, Some("ippr-cpu"), Engine::Cpu)?;
    let fs = fixture(65536)?;
    for engine in [Engine::Cpu, cpu.engine()] {
        verify(&fs.implicit_ppr_on(&[0, 2, 4, 4], 0.75, 5, 0., engine)?, 5);
    }
    assert_eq!(cpu.stats().messages_sent, 0);
    assert!(cpu.unregister());
    if tg::has_wgpu_backend() {
        let mixed = Mesh::with_engines(
            "ippr-mixed",
            false,
            [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
        )?;
        check(&mixed.cluster)?;
        mixed.verify_traffic();
    }
    Ok(())
}
