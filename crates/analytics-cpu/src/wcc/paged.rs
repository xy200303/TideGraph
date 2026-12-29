//! Unvisited entries are implicit singleton roots. Never retain a page
//! borrow across a fault, including when only one frame fits.
use super::{CancellationToken, EdgeScan, Result, Work};
use tg_core::Error;
use tg_core::workspace::{PAGE_NODES, VertexPages};

#[inline]
fn parent(pages: &mut VertexPages, id: u32) -> Result<u32> {
    let i = id as usize;
    match pages.page(i / PAGE_NODES)?[i % PAGE_NODES] {
        u32::MAX => Ok(id),
        p if p < id => Ok(p),
        _ => Err(Error::InvalidArgument("invalid WCC parent page".into())),
    }
}

#[inline]
fn link(pages: &mut VertexPages, from: u32, to: u32) -> Result<()> {
    let i = from as usize;
    pages.page_mut(i / PAGE_NODES)?[i % PAGE_NODES] = to;
    Ok(())
}

fn root(pages: &mut VertexPages, mut id: u32, cancel: &CancellationToken) -> Result<u32> {
    while id != 0 {
        let p = parent(pages, id)?;
        if p == id || p == 0 {
            return Ok(p);
        }
        let gp = parent(pages, p)?;
        if gp == p {
            return Ok(p);
        }
        cancel.check()?;
        link(pages, id, gp)?;
        id = gp;
    }
    Ok(id)
}

pub(super) fn wcc_ooc_paged(
    scan: EdgeScan<'_>,
    pages: &mut VertexPages,
    cancel: &CancellationToken,
) -> Result<Work> {
    let pages_read = scan.for_each_page(cancel, |chunk| {
        for row in 0..chunk.indptr.len() - 1 {
            if row % PAGE_NODES == 0 {
                cancel.check()?;
            }
            let first = chunk.indptr[row] as usize;
            let end = chunk.indptr[row + 1] as usize;
            if first == end {
                continue;
            }
            let mut a = root(pages, (chunk.start_node + row) as u32, cancel)?;
            for block in chunk.indices[first..end].chunks(PAGE_NODES) {
                if block.len() == PAGE_NODES {
                    cancel.check()?;
                }
                for &v in block {
                    if v == a {
                        continue;
                    }
                    let b = root(pages, v, cancel)?;
                    if a != b {
                        link(pages, a.max(b), a.min(b))?;
                        a = a.min(b);
                    }
                }
            }
        }
        Ok(())
    })?;

    // Copy one page to the pre-accounted buffer so reading an older label
    // never evicts a half-written output page, even with a single frame.
    let mut buffer = [0u32; PAGE_NODES];
    let mut next = 0;
    // A compacted parent can no longer change. A repeated hub must not evict
    // every output page just to look up the same label. Node 0 always maps to 0.
    let mut previous = (0usize, 0u32);
    for page in 0..scan.num_nodes().div_ceil(PAGE_NODES) {
        cancel.check()?;
        let first = page * PAGE_NODES;
        let src = pages.page(page)?;
        let n = src.len();
        buffer[..n].copy_from_slice(src);
        for i in 0..n {
            let p = buffer[i] as usize;
            buffer[i] = if p == u32::MAX as usize {
                next += 1;
                next - 1
            } else if p < first {
                if previous.0 != p {
                    previous = (p, pages.page(p / PAGE_NODES)?[p % PAGE_NODES]);
                }
                previous.1
            } else if p < first + i {
                buffer[p - first]
            } else {
                return Err(Error::InvalidArgument("invalid WCC parent page".into()));
            };
        }
        pages.page_mut(page)?.copy_from_slice(&buffer[..n]);
    }
    Ok(Work {
        components: next as usize,
        entries: scan.num_edges(),
        chunks_read: scan.num_chunks(),
        pages_read,
    })
}
