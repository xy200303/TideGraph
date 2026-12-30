use super::super::terms::prepare_terms;
use super::*;
use tg_core::process_budget;
use tg_statistics::ErgmTerm;

fn terms_for(directed: bool) -> Vec<ErgmTerm> {
    let values = vec![0.25, 1.25, 1.5, 2.0];
    let mut raw = vec![
        ErgmTerm::Edges,
        ErgmTerm::Triangles,
        ErgmTerm::Gwdegree { decay: 0.5 },
        ErgmTerm::Gwesp { decay: 0.5 },
        ErgmTerm::NodeMatch {
            name: None,
            values: Some(vec![0, 1, 1, 0]),
        },
        ErgmTerm::NodeCov {
            name: None,
            values: values.clone(),
        },
        ErgmTerm::AbsDiff {
            name: None,
            values: values.clone(),
        },
    ];
    if directed {
        raw.extend([
            ErgmTerm::Mutual,
            ErgmTerm::OutStar2,
            ErgmTerm::InStar2,
            ErgmTerm::TwoPath,
            ErgmTerm::CyclicTriads,
            ErgmTerm::NodeOutCov {
                name: None,
                values: values.clone(),
            },
            ErgmTerm::NodeInCov { name: None, values },
        ]);
    } else {
        raw.push(ErgmTerm::TwoStar);
    }
    raw
}

#[test]
fn every_toggle_matches_recount_and_preserves_active_edges() -> Result<()> {
    let ws = Workspace::new(process_budget());
    for directed in [false, true] {
        let raw = terms_for(directed);
        let (terms, _) = prepare_terms(&ws, &raw, 4, directed, None)?;
        let mut chain = DynamicErgmGraph::empty(&ws, 4, directed, 0)?;
        let mut delta = vec![0.; terms.len()];
        let pairs: Vec<_> = (0u32..4)
            .flat_map(|u| (0u32..4).map(move |v| (u, v)))
            .filter(|&(u, v)| u != v && (directed || u < v))
            .collect();
        for step in 1..=(1usize << pairs.len()) {
            let index = if step == 1usize << pairs.len() {
                pairs.len() - 1
            } else {
                step.trailing_zeros() as usize
            };
            let (u, v) = pairs[index];
            let remove = chain.has_canonical_edge(u, v);
            let before = chain.compute_full_stats(&ws, &terms)?;
            chain.eval_change_stats(&terms, u as usize, v as usize, remove, &mut delta);
            if remove {
                let idx = chain
                    .active_edges
                    .iter()
                    .position(|&e| e == (u, v))
                    .ok_or_else(|| Error::Internal("missing active edge".into()))?;
                chain.remove_canonical_edge(idx);
            } else {
                chain.insert_canonical_edge(u, v)?;
            }
            let after = chain.compute_full_stats(&ws, &terms)?;
            for (k, term) in raw.iter().enumerate() {
                let expected = if remove {
                    before[k] - after[k]
                } else {
                    after[k] - before[k]
                };
                assert!(
                    (expected - delta[k]).abs() < 1e-10,
                    "{term:?} directed={directed}, step={step}, expected={expected}, delta={}",
                    delta[k]
                );
            }
            let mut actual = chain.active_edges.to_vec();
            actual.sort_unstable();
            let expected: Vec<_> = pairs
                .iter()
                .copied()
                .filter(|&(a, b)| chain.has_canonical_edge(a, b))
                .collect();
            assert_eq!(actual, expected);
        }
        assert!(chain.active_edges.is_empty());
    }
    Ok(())
}

#[test]
fn rejected_additions_and_deletions_do_not_mutate_the_chain() -> Result<()> {
    let ws = Workspace::new(process_budget());
    for directed in [false, true] {
        for dense in [false, true] {
            let mut chain = DynamicErgmGraph::empty(&ws, 4, directed, 0)?;
            if dense {
                for u in 0..4 {
                    for v in 0..4 {
                        if u != v && (directed || u < v) {
                            chain.insert_canonical_edge(u, v)?;
                        }
                    }
                }
            }
            let terms = [PreparedTerm::Edges];
            let mut stats = chain.compute_full_stats(&ws, &terms)?;
            let before = stats.to_vec();
            let out = chain.out_nbrs.to_vec();
            let incoming = chain.in_nbrs.to_vec();
            let active = chain.active_edges.as_slice().to_vec();
            let theta = if dense { 1e6 } else { -1e6 };
            chain.run_tnt_steps(
                &ws,
                &terms,
                &[theta],
                128,
                &mut stats,
                &mut [0.],
                &mut FastRng::from_seed(77, 1),
            )?;
            assert_eq!(stats.as_slice(), before);
            assert_eq!(&*chain.out_nbrs, out);
            assert_eq!(&*chain.in_nbrs, incoming);
            assert_eq!(chain.active_edges.as_slice(), active.as_slice());
        }
    }
    Ok(())
}

#[test]
fn removed_edges_leave_row_capacity_charged_until_drop() -> Result<()> {
    use tg_core::{Resource::Host, ResourceBudget};
    for directed in [false, true] {
        let budget = ResourceBudget::new("retained-rows", [(Host, 1 << 20)]);
        let ws = Workspace::new(&budget);
        let mut graph = DynamicErgmGraph::empty(&ws, 257, directed, 0)?;
        for v in 1..=256 {
            graph.insert_canonical_edge(0, v)?;
        }
        while !graph.active_edges.is_empty() {
            graph.remove_canonical_edge(0);
        }
        graph.shrink_excess_at_boundary()?;
        let rows = graph.out_nbrs.iter().chain(graph.in_nbrs.iter());
        let held: usize = rows
            .map(|row| size_of::<Vec<u32>>() + row.capacity() * size_of::<u32>())
            .sum();
        assert_eq!(budget.usage(Host)?.reserved_bytes, held);
        drop(graph);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    }
    Ok(())
}
