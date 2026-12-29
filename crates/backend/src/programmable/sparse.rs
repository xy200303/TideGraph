//! JSON borrows the canonical CSR on write and moves decoded arrays into it on read.
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::sync::Arc;
use tg_core::BipartiteFeatureSet;

#[derive(Serialize, Deserialize)]
struct Columns<P, I, W> {
    num_entities: usize,
    indptr: P,
    indices: I,
    idf_weights: W,
}

pub(super) fn serialize<S: Serializer>(
    value: &Option<Arc<BipartiteFeatureSet>>,
    output: S,
) -> Result<S::Ok, S::Error> {
    value
        .as_ref()
        .map(|s| Columns {
            num_entities: s.num_entities,
            indptr: &s.indptr,
            indices: &s.indices,
            idf_weights: &s.idf_weights,
        })
        .serialize(output)
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(
    input: D,
) -> Result<Option<Arc<BipartiteFeatureSet>>, D::Error> {
    type Owned = Columns<Vec<i64>, Vec<u32>, Vec<f32>>;
    Option::<Owned>::deserialize(input)?
        .map(|s| {
            BipartiteFeatureSet::new(
                s.indptr.len().saturating_sub(1),
                s.num_entities,
                s.indptr,
                s.indices,
                s.idf_weights,
                None,
                None,
            )
            .map(Arc::new)
            .map_err(serde::de::Error::custom)
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NodeFeatureTable;
    #[test]
    fn sparse_input_shares_one_owner_and_projects_exact_rows() -> tg_core::Result<()> {
        let features = Arc::new(BipartiteFeatureSet::new(
            3,
            2,
            vec![0, 1, 1, 3],
            vec![0, 0, 1],
            vec![1., 2.],
            None,
            None,
        )?);
        let table = NodeFeatureTable::new(3).with_sparse_feature_set(features.clone())?;
        let copy = table.clone();
        assert!(
            copy.sparse_features
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(s, &features))
        );
        assert!(matches!(table.prepared()?, std::borrow::Cow::Borrowed(_)));
        let json = serde_json::to_string(&table)?;
        let mut wire: serde_json::Value = serde_json::from_str(&json)?;
        assert_eq!(wire["raw_sparse"]["indices"], serde_json::json!([0, 0, 1]));
        assert!(wire.get("sparse_features").is_none());
        let decoded = NodeFeatureTable::from_json(&json)?;
        let projection = decoded.select_rows(&[2, 1, 0])?;
        let f = projection.sparse_features.ok_or_else(|| {
            tg_core::Error::InvalidArgument("row projection lost its sparse features".into())
        })?;
        assert_eq!(f.indptr, [0, 2, 2, 3]);
        assert_eq!(f.indices, [0, 1, 0]);
        assert_eq!(f.node_weight_sums, [3., 0., 1.]);
        wire["num_nodes"] = serde_json::json!(2);
        assert!(NodeFeatureTable::from_json(&wire.to_string()).is_err());
        wire["num_nodes"] = serde_json::json!(3);
        wire["raw_sparse"]["indices"] = serde_json::json!([0, 1, 0]);
        assert!(NodeFeatureTable::from_json(&wire.to_string()).is_err());
        Ok(())
    }
}
