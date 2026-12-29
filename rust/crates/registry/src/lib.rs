//! Model-version registry delegated to the shared `mega-cp-router::registry` crate.

pub use mega_cp_router::registry::{
    CommitResult, ModelRegistry, RegistryError, VersionEntry, VersionState,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(n: u8) -> String {
        format!("{:02x}", n).repeat(32)
    }

    #[test]
    fn publish_commit_keeps_monotonic_active_version() {
        let reg = ModelRegistry::new();
        assert_eq!(reg.active_version("policy"), None);
        reg.publish("policy", 3, &digest(1), vec!["w1".into(), "w2".into()])
            .unwrap();
        assert_eq!(reg.active_version("policy"), None);
        assert_eq!(
            reg.commit("policy", 3).unwrap(),
            CommitResult {
                committed: 3,
                retired: None
            }
        );
        assert_eq!(reg.active_version("policy"), Some(3));
        assert_eq!(reg.active_workers("policy").unwrap(), vec!["w1", "w2"]);

        reg.publish("policy", 4, &digest(2), vec!["w2".into()])
            .unwrap();
        let result = reg.commit("policy", 4).unwrap();
        assert_eq!(
            result,
            CommitResult {
                committed: 4,
                retired: Some(3)
            }
        );
        assert_eq!(reg.active_workers("policy").unwrap(), vec!["w2"]);
    }

    #[test]
    fn abort_does_not_disturb_active_version() {
        let reg = ModelRegistry::new();
        reg.publish("p", 1, &digest(1), vec!["a".into()]).unwrap();
        reg.commit("p", 1).unwrap();
        reg.publish("p", 2, &digest(2), vec!["b".into()]).unwrap();
        assert_eq!(reg.abort("p", 2), Ok(()));
        assert_eq!(reg.active_version("p"), Some(1));
        assert_eq!(reg.active_workers("p").unwrap(), vec!["a"]);
        assert_eq!(reg.commit("p", 2), Err(RegistryError::NotStaged(2)));
        assert_eq!(reg.commit("p", 1), Err(RegistryError::NotStaged(1)));
    }

    #[test]
    fn stale_and_duplicate_publishes_are_rejected() {
        let reg = ModelRegistry::new();
        reg.publish("p", 5, &digest(1), vec!["a".into()]).unwrap();
        assert_eq!(
            reg.publish("p", 4, &digest(2), vec!["b".into()]),
            Err(RegistryError::StaleVersion { got: 4, highest: 5 })
        );
        assert_eq!(
            reg.publish("p", 5, &digest(3), vec!["c".into()]),
            Err(RegistryError::DuplicateVersion(5))
        );
        assert_eq!(reg.active_workers("p"), None);
    }

    #[test]
    fn invalid_publishes_are_rejected() {
        let reg = ModelRegistry::new();
        assert_eq!(
            reg.publish("p", 1, "not-a-sha256", vec!["a".into()]),
            Err(RegistryError::BadDigest)
        );
        assert_eq!(
            reg.publish("p", 1, &digest(1), vec![]),
            Err(RegistryError::NoWorkers)
        );
    }

    #[test]
    fn list_does_not_deadlock_and_reports_all_models() {
        let reg = ModelRegistry::new();
        reg.publish("a", 1, &digest(1), vec!["w1".into()]).unwrap();
        reg.commit("a", 1).unwrap();
        reg.publish("b", 1, &digest(2), vec!["w2".into()]).unwrap();
        let all = reg.list();
        let arr = all.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["model"], "a");
        assert_eq!(arr[1]["model"], "b");
    }

    #[test]
    fn snapshot_reports_lifecycle_and_gc_bounds_history() {
        let reg = ModelRegistry::new();
        for v in 1..=4 {
            reg.publish("p", v, &digest(v as u8), vec![format!("w{v}")])
                .unwrap();
            if v != 2 {
                reg.commit("p", v).unwrap();
            } else {
                reg.abort("p", v).unwrap();
            }
        }
        let snap = reg.snapshot("p").unwrap();
        assert_eq!(snap["active"], 4);
        let states: Vec<_> = snap["versions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["state"].as_str().unwrap())
            .collect();
        assert_eq!(states, vec!["retired", "aborted", "retired", "committed"]);
        assert_eq!(reg.gc("p", 1), 2);
        let snap = reg.snapshot("p").unwrap();
        assert_eq!(snap["versions"].as_array().unwrap().len(), 2);
    }
}
