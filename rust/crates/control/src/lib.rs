//! Control-plane admission primitives delegated to the shared
//! `mega-cp-router::admission` crate.

pub use mega_cp_router::admission::{
    AsyncPacer, LedgerError, SlotLease, StalenessBudget, TokenBucketRateLimiter,
    TokenSlotSemaphore, VersionLedger,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_follows_inequality() {
        let budget = StalenessBudget {
            max_staleness: 4,
            consumer_batch_size: 8,
            concurrency: 32,
        };
        assert_eq!(budget.capacity(7, 10, 6), 32);
        assert_eq!(budget.capacity(0, 0, 0), 32);
        assert_eq!(budget.capacity(0, 40, 0), 0);
        assert_eq!(budget.capacity(0, 100, 0), 0);
    }

    #[test]
    fn pacer_wakes_in_batches_without_stampede() {
        let mut pacer = AsyncPacer::new(100.0, 3);
        assert_eq!(pacer.wake_at(10, 0), 0);
        assert_eq!(pacer.wake_at(10, 20), 2);
        assert_eq!(pacer.wake_at(10, 20), 0);
        assert_eq!(pacer.wake_at(10, 50), 3);
        assert_eq!(pacer.wake_at(2, 80), 2);
        assert_eq!(pacer.retry_after_ms_at(80), 0);
    }

    #[test]
    fn token_slots_are_bounded_reusable_and_lease_guarded() {
        let mut sem = TokenSlotSemaphore::new(2, 1.0);
        let a = sem.try_acquire_at(0).unwrap();
        let b = sem.try_acquire_at(0).unwrap();
        assert_ne!(a.index, b.index);
        assert_eq!(sem.try_acquire_at(0), None);
        assert_eq!(sem.available(0), 0);
        assert_eq!(sem.in_use(0), 2);

        assert!(!sem.release(SlotLease {
            index: a.index,
            token: a.token + 100,
        }));
        assert!(sem.release(a));
        assert_eq!(sem.available(0), 1);
        let c = sem.try_acquire_at(0).unwrap();
        assert_eq!(c.index, a.index);

        assert_eq!(sem.reap(2_000), 2);
        assert_eq!(sem.available(2_000), 2);
        assert!(!sem.release(b));
        assert!(!sem.release(c));
    }

    #[test]
    fn token_bucket_shapes_rate_and_refills() {
        let mut limiter = TokenBucketRateLimiter::new(10.0, 2);
        assert!(limiter.try_acquire_at(2, 0));
        assert!(!limiter.try_acquire_at(1, 0));
        assert_eq!(limiter.retry_after_ms_at(1, 0), 100);
        assert!(limiter.try_acquire_at(1, 100));
        assert!(limiter.available() <= 2.0);
        assert!(!limiter.try_acquire_at(3, 100_000));
    }

    #[test]
    fn recovery_rebase_bounds_next_admission_window() {
        let budget = StalenessBudget {
            max_staleness: 4,
            consumer_batch_size: 8,
            concurrency: 32,
        };
        let rebased = budget.rebase_after_recovery(7);
        assert_eq!(rebased, 56);
        assert_eq!(budget.capacity(7, rebased, 0), 32);

        let wide = StalenessBudget {
            max_staleness: 0,
            consumer_batch_size: 8,
            concurrency: 100,
        };
        assert_eq!(wide.capacity(7, 0, 0), 64);
        assert_eq!(wide.capacity(7, wide.rebase_after_recovery(7), 0), 8);
    }

    #[test]
    fn staleness_is_per_version() {
        let budget = StalenessBudget {
            max_staleness: 2,
            consumer_batch_size: 1,
            concurrency: 1,
        };
        assert!(!budget.is_stale(7, 5));
        assert!(budget.is_stale(7, 4));
    }

    #[test]
    fn ledger_rejects_misaligned_versions() {
        let mut ledger = VersionLedger::new();
        assert_eq!(
            ledger.record(1, 3, vec![1, 2]),
            Err(LedgerError::LengthMismatch {
                tokens: 3,
                versions: 2
            })
        );
        assert!(ledger.record(2, 2, vec![1, 2]).is_ok());
        assert_eq!(ledger.token_count(), 2);
    }

    #[test]
    fn mixed_version_trajectory_is_counted_correctly() {
        let mut ledger = VersionLedger::new();
        ledger.record(1, 4, vec![3, 3, 5, 5]).unwrap();
        let budget = StalenessBudget {
            max_staleness: 1,
            consumer_batch_size: 8,
            concurrency: 32,
        };
        assert_eq!(ledger.stale_tokens(&budget, 5), 2);
        assert_eq!(ledger.versions(1), Some(&[3, 3, 5, 5][..]));
    }
}
