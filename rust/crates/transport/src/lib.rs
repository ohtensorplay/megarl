//! Data-plane lease bookkeeping and remote weight-write primitives delegated
//! to the shared `mega-cp-router::lease` crate.

pub use mega_cp_router::lease::{
    map_range_to_shards, plan_tp_shards, write_shard, Lease, LeaseTable, LocalRdmaProvider,
    MemoryRegion, RdmaProvider, TensorShard,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn acquire_release_roundtrip() {
        let mut table = LeaseTable::new();
        let id = table.acquire(0xABCD, Duration::from_secs(30));
        assert_eq!(table.get(id).map(|l| l.handle), Some(0xABCD));
        assert_eq!(table.release(id), Some(0xABCD));
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn reclaims_only_expired_leases() {
        let now = Instant::now();
        let mut table = LeaseTable::new();
        let old = table.acquire_at(11, Duration::from_secs(1), now);
        let fresh = table.acquire_at(22, Duration::from_secs(10), now);

        let reclaimed = table.reclaim_expired_at(now + Duration::from_secs(2));
        assert_eq!(reclaimed, vec![11]);
        assert_eq!(table.get(old), None);
        assert_eq!(table.get(fresh).map(|l| l.handle), Some(22));
    }

    #[test]
    fn renew_extends_expiry() {
        let now = Instant::now();
        let mut table = LeaseTable::new();
        let id = table.acquire_at(99, Duration::from_secs(1), now);
        assert!(table.renew_at(id, Duration::from_secs(10), now + Duration::from_millis(500)));
        assert!(table
            .reclaim_expired_at(now + Duration::from_secs(2))
            .is_empty());
        assert!(!table.renew_at(u64::MAX, Duration::from_secs(1), now));
    }

    #[test]
    fn rdma_register_write_read_roundtrip() {
        let mut provider = LocalRdmaProvider::default();
        let region = provider.register(&[0u8; 16]).unwrap();
        provider.write(&region, 4, &[1, 2, 3, 4]).unwrap();
        let data = provider.read(&region).unwrap();
        assert_eq!(&data[4..8], &[1, 2, 3, 4]);
        assert!(provider.write(&region, 14, &[1, 2, 3]).is_err());
        provider.deregister(&region);
        assert!(provider.read(&region).is_err());
    }

    #[test]
    fn tp_shards_are_disjoint_and_complete() {
        let shards = plan_tp_shards("w", &[8, 4], 4, 0);
        assert_eq!(shards.len(), 4);
        assert_eq!(shards[0].global_offset, 0);
        assert_eq!(shards[3].global_offset, 24);
        assert_eq!(shards.iter().map(|s| s.length).sum::<u64>(), 32);
        let mapped = map_range_to_shards(&shards, 7, 4);
        assert_eq!(mapped, vec![(0, 7, 7, 1), (1, 8, 0, 3)]);
    }

    #[test]
    fn shard_local_write_updates_only_own_rank() {
        let mut provider = LocalRdmaProvider::default();
        let shards = plan_tp_shards("w", &[8], 4, 0);
        let regions: Vec<MemoryRegion> = shards
            .iter()
            .map(|_| provider.register(&[0u8; 2]).unwrap())
            .collect();
        for (rank, _, local_offset, length) in map_range_to_shards(&shards, 3, 3) {
            write_shard(
                &mut provider,
                &regions[rank as usize],
                local_offset,
                &vec![9; length as usize],
            )
            .unwrap();
        }
        assert_eq!(provider.read(&regions[1]).unwrap(), vec![0, 9]);
        assert_eq!(provider.read(&regions[2]).unwrap(), vec![9, 9]);
        assert_eq!(provider.read(&regions[0]).unwrap(), vec![0, 0]);
    }
}
