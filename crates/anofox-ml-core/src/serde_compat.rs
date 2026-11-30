//! Loading binary-v1 (positional bincode) files of fitted types that gained
//! trailing fields since.
//!
//! Format v2 (MessagePack with field names) fills a missing field from its
//! `#[serde(default)]`, but a positional reader fails at the end of input
//! instead. Used by the fitted types of the other crates; not a public API. A type derives `serde(remote = "Self")`, implements [`Remote`]
//! with its derived deserializer, and deserializes through
//! [`with_trailing_defaults`], which ends the sequence after the fields
//! every v1 file has once the input runs out (as `FittedLgbmClassifier`
//! does by hand).

use serde::de::value::{MapAccessDeserializer, SeqAccessDeserializer};
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use std::marker::PhantomData;

/// The derived (`remote = "Self"`) deserializer of a type.
pub trait Remote<'de>: Sized {
    fn derived<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error>;
}

/// Ends the sequence instead of failing when a positional reader runs out
/// of input after the first `v1_fields` fields.
struct TrailingDefaults<A> {
    seq: A,
    read: usize,
    v1_fields: usize,
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for TrailingDefaults<A> {
    type Error = A::Error;
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, A::Error> {
        self.read += 1;
        match self.seq.next_element_seed(seed) {
            Err(_) if self.read > self.v1_fields => Ok(None),
            other => other,
        }
    }
    fn size_hint(&self) -> Option<usize> {
        self.seq.size_hint()
    }
}

struct CompatVisitor<T> {
    name: &'static str,
    v1_fields: usize,
    marker: PhantomData<T>,
}

impl<'de, T: Remote<'de>> Visitor<'de> for CompatVisitor<T> {
    type Value = T;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "struct {}", self.name)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<T, A::Error> {
        let seq = TrailingDefaults {
            seq,
            read: 0,
            v1_fields: self.v1_fields,
        };
        T::derived(SeqAccessDeserializer::new(seq))
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        T::derived(MapAccessDeserializer::new(map))
    }
}

/// Deserialize `T` (struct `name` with `fields`), accepting v1 files that
/// stop after the first `v1_fields` fields.
pub fn with_trailing_defaults<'de, T: Remote<'de>, D: Deserializer<'de>>(
    d: D,
    name: &'static str,
    fields: &'static [&'static str],
    v1_fields: usize,
) -> Result<T, D::Error> {
    d.deserialize_struct(
        name,
        fields,
        CompatVisitor {
            name,
            v1_fields,
            marker: PhantomData,
        },
    )
}
