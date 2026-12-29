//! Budget the application body once per allocation, including borrowed
//! Arrow buffers. Cloning Bytes for a retry shares the same charge.
use super::MAX_FLIGHT_WORKER_MSG_BYTES;
use bytes::Bytes;
use std::sync::Arc;
use tg_core::{Error, Reservation, Resident, Resource, ResourceBudget, Result, process_budget};

#[derive(Clone)]
pub(crate) struct Payload(Bytes);

struct Owned {
    bytes: Bytes,
    _host: Resident,
    _flight: Reservation,
}

impl AsRef<[u8]> for Owned {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Payload {
    pub(crate) fn into_bytes(self) -> Bytes {
        self.0
    }

    /// Empty messages (notably job release) retain no variable payload.
    pub(crate) fn admit(body: Bytes) -> Result<Self> {
        Self::with_budget(process_budget(), body.len(), || Ok(body))
    }

    /// Bound the encoder before allocating its destination.
    pub(crate) fn encode(
        capacity_bytes: usize,
        make: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<Self> {
        Self::with_budget(process_budget(), capacity_bytes, || make().map(Bytes::from))
    }

    #[cfg(feature = "flight")]
    pub(super) fn prepare(
        capacity_bytes: usize,
        make: impl FnOnce() -> Result<Bytes>,
    ) -> Result<Self> {
        Self::with_budget(process_budget(), capacity_bytes, make)
    }

    fn with_budget(
        budget: &Arc<ResourceBudget>,
        capacity_bytes: usize,
        make: impl FnOnce() -> Result<Bytes>,
    ) -> Result<Self> {
        if capacity_bytes > MAX_FLIGHT_WORKER_MSG_BYTES {
            return Err(Error::InvalidArgument("oversized Flight payload".into()));
        }
        if capacity_bytes == 0 {
            return match make()? {
                body if body.is_empty() => Ok(Self(Bytes::new())),
                _ => Err(Error::Internal("unexpected nonempty Flight payload".into())),
            };
        }
        let mut reserved = budget.reserve_measured(
            &[
                (Resource::Host, capacity_bytes),
                (Resource::Flight, capacity_bytes),
            ],
            tg_core::Headroom::measure_host,
        )?;
        let bytes = make()?;
        if bytes.len() > capacity_bytes {
            return Err(Error::Internal("Flight encoder exceeded its bound".into()));
        }
        if bytes.is_empty() {
            return Ok(Self(Bytes::new()));
        }
        // Keep encoder slack accounted for until the allocation is gone.
        let flight = reserved.split(Resource::Flight, capacity_bytes)?;
        let host = reserved.into_resident(capacity_bytes)?;
        Ok(Self(Bytes::from_owner(Owned {
            bytes,
            _host: host,
            _flight: flight,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tg_core::Resource::{Flight, Host};

    #[test]
    fn limit_precedes_encode_and_follows_the_last_slice() -> Result<()> {
        let budget = ResourceBudget::new("exchange", [(Host, 1024), (Flight, 128)]);
        let original = Bytes::from(vec![7; 128]);
        let ptr = original.as_ptr();
        let body = Payload::with_budget(&budget, 128, || Ok(original))?.into_bytes();
        assert_eq!(body.as_ptr(), ptr);
        let retry = body.clone();
        let view = retry.slice(1..10);
        drop((body, retry));
        assert_eq!(budget.usage(Host)?.resident_bytes, 128);
        assert_eq!(budget.usage(Flight)?.reserved_bytes, 128);
        assert!(matches!(
            Payload::with_budget(&budget, 1, || panic!("no allocation before admission")),
            Err(Error::BudgetExceeded {
                resource: Flight,
                available_bytes: Some(0),
                ..
            })
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, 128);
        drop(view);
        assert!(Payload::with_budget(&budget, 128, || Err(Error::Cancelled)).is_err());
        assert!(Payload::with_budget(&budget, 1, || Ok(Bytes::from_static(b"long"))).is_err());
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Host)?.resident_bytes, 0);
        assert_eq!(budget.usage(Flight)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Flight)?.peak_bytes, 128);
        Ok(())
    }

    #[test]
    fn streams_contend_for_one_pool_and_never_oversubscribe() -> Result<()> {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };
        // Host uses an 80% watermark. Flight is a payload sublimit. If both
        // fail, reject on Flight without first evicting another job's pages.
        for (host_bytes, flight_bytes, failed, remaining) in [
            (1000, 1200, Host, 0),
            (1500, 1000, Flight, 200),
            (1000, 1000, Flight, 200),
        ] {
            let budget =
                ResourceBudget::new("worker", [(Host, host_bytes), (Flight, flight_bytes)]);
            let ready = Barrier::new(8);
            let finish = Barrier::new(8);
            let encoded = AtomicUsize::new(0);
            let accepted = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        ready.wait();
                        let permit = Payload::with_budget(&budget, 400, || {
                            encoded.fetch_add(1, Ordering::Relaxed);
                            Ok(Bytes::from(vec![1; 400]))
                        });
                        finish.wait();
                        if permit.is_ok() {
                            accepted.fetch_add(1, Ordering::Relaxed);
                        } else {
                            assert!(matches!(permit,
                                Err(Error::BudgetExceeded {
                                    worker, resource, requested_bytes:400, available_bytes:Some(bytes)
                                }) if worker=="worker" && resource==failed && bytes==remaining
                            ));
                        }
                    });
                }
            });
            assert_eq!(encoded.into_inner(), 2);
            assert_eq!(accepted.into_inner(), 2);
            for kind in [Host, Flight] {
                let usage = budget.usage(kind)?;
                assert_eq!(usage.peak_bytes, 800);
                assert_eq!(usage.reserved_bytes, 0);
                assert_eq!(usage.resident_bytes, 0);
            }
        }
        Ok(())
    }
}
