use super::ordered::{Frontier, Layer, State, WORDS};
use tg_core::{CancellationToken, Error, Result, catalog::RowSelection, workspace::PAGE_NODES};

#[test]
fn cancellation_bounds_work_inside_a_hub() -> Result<()> {
    #[derive(Default)]
    struct Counter {
        cancel: CancellationToken,
        examined: usize,
    }
    impl State for Counter {
        fn discover(&mut self, _: u32, _: u32) -> Result<bool> {
            self.examined += 1;
            if self.examined == 2 {
                self.cancel.cancel();
            }
            Ok(false)
        }
        fn values(&mut self, _: usize) -> Result<&[u32]> {
            unreachable!()
        }
    }
    let mut state = Counter::default();
    let cancel = state.cancel.clone();
    let mut lease = tg_core::Workspace::new(tg_core::process_budget()).lease_bytes(16)?;
    let mut frontier = Frontier::new(3 * PAGE_NODES, &mut lease)?;
    let mut active = Frontier::new(3 * PAGE_NODES, &mut lease)?;
    let mut layer = Layer {
        current: &mut active,
        next: &mut frontier,
        state: &mut state,
        depth: 0,
        cancel: &cancel,
        position: 0,
        page: 0,
        word: WORDS,
        mask: [0; WORDS],
        edges: 0,
    };
    let result = layer.accept(0, &[1; 3 * PAGE_NODES], &[]);
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(state.examined, PAGE_NODES);
    Ok(())
}
