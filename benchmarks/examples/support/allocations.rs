//! Standalone process counter. Opt-in per executable so non-counting binaries use standard allocators.

macro_rules! install_global_allocator {
    ($track:path, $untrack:path) => {
        mod _tg_tracked_allocator {
            use std::alloc::{GlobalAlloc, Layout, System};

            struct Tracked;

            #[global_allocator]
            static HEAP: Tracked = Tracked;

            // SAFETY: pass every allocation and its original layout unchanged to System.
            // Updating counters does not allocate, panic or touch the payload.
            unsafe impl GlobalAlloc for Tracked {
                unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                    let ptr = unsafe { System.alloc(layout) };
                    if !ptr.is_null() {
                        $track(layout.size());
                    }
                    ptr
                }

                unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                    let ptr = unsafe { System.alloc_zeroed(layout) };
                    if !ptr.is_null() {
                        $track(layout.size());
                    }
                    ptr
                }

                unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                    $untrack(layout.size());
                    unsafe { System.dealloc(ptr, layout) };
                }

                unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
                    let ptr = unsafe { System.realloc(ptr, layout, new_size) };
                    if !ptr.is_null() {
                        $untrack(layout.size());
                        $track(new_size);
                    }
                    ptr
                }
            }
        }
    };
}
