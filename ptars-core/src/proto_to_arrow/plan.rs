use std::sync::{Arc, OnceLock};

use arrow_schema::Fields;
use prost_reflect::{FieldDescriptor, Kind, MessageDescriptor};

use super::{build_field_decoder, DecoderState, EnumNames, FieldFlags, MessageDecoder, WireTypes};
use crate::config::{EnumRepr, PtarsConfig};

/// Reads a [`MessageDescriptor`] and config once, so building a
/// [`MessageDecoder`] from it is cheap. Its decoders share one [`Fields`]
/// for their batches' schema, built by the first of them to finish.
///
/// A plan holds no builders between batches,
/// unlike reusing a decoder with [`MessageDecoder::finish_batch`].
#[derive(Debug, Clone)]
pub struct MessagePlan {
    pub(super) parts: Arc<PlanParts>,
}

#[derive(Debug)]
pub(super) struct PlanParts {
    /// One per field that gets a column, in field order.
    pub(super) fields: Vec<FieldPlan>,
    pub(super) tag_map: Vec<Option<usize>>,
    pub(super) config: PtarsConfig,
    /// The fields of the decoded batches, built by the first of the plan's
    /// decoders to finish.
    pub(super) schema: OnceLock<Fields>,
}

impl MessagePlan {
    /// The plan for messages of type `descriptor`.
    ///
    /// A field whose message type contains it, directly or through a cycle
    /// (`Tree.children`, `google.protobuf.Struct` → `Value` → `Struct`), is a
    /// back-edge of a recursive proto. Planning it would never terminate; it
    /// decodes as the raw protobuf bytes of the nested message instead
    /// (`Binary`, or `List<Binary>` when repeated).
    pub fn new(descriptor: &MessageDescriptor, config: &PtarsConfig) -> Self {
        Self::new_inner(descriptor, config, None)
    }

    /// `parent`: the message types being planned around this one.
    fn new_inner(
        descriptor: &MessageDescriptor,
        config: &PtarsConfig,
        parent: Option<&Ancestors<'_>>,
    ) -> Self {
        let ancestors = Ancestors {
            message: descriptor,
            parent,
        };
        // Sized up front: `filter_map` would make `collect` grow it.
        let mut fields = Vec::with_capacity(descriptor.fields().len());
        fields.extend(
            descriptor
                .fields()
                .filter_map(|field| FieldPlan::resolve(field, config, &ancestors)),
        );
        let max_field_number = fields.iter().map(|plan| plan.field.number()).max();
        let mut tag_map = vec![None; max_field_number.map_or(0, |n| n as usize + 1)];
        for (idx, plan) in fields.iter().enumerate() {
            tag_map[plan.field.number() as usize] = Some(idx);
        }
        Self {
            parts: Arc::new(PlanParts {
                fields,
                tag_map,
                config: config.clone(),
                schema: OnceLock::new(),
            }),
        }
    }

    /// Create a decoder for this message plan, see [`MessageDecoder::with_capacity`].
    pub fn build_decoder(&self, capacity: usize) -> MessageDecoder {
        let parts = &*self.parts;
        let decoders = parts
            .fields
            .iter()
            .map(|plan| {
                let (decoder, mut flags) = build_field_decoder(plan, &parts.config, capacity);
                flags.set(FieldFlags::HAS_PRESENCE, plan.has_presence);
                DecoderState {
                    decoder,
                    flags,
                    wire_types: plan.wire_types,
                }
            })
            .collect();
        MessageDecoder {
            decoders,
            plan: self.clone(),
            num_rows: 0,
            capacity,
        }
    }
}

/// The message types being planned, innermost first.
/// Each [`MessagePlan::new_inner`] call keeps its link on its own stack frame.
struct Ancestors<'a> {
    message: &'a MessageDescriptor,
    parent: Option<&'a Ancestors<'a>>,
}

impl Ancestors<'_> {
    fn contains(&self, message: &MessageDescriptor) -> bool {
        std::iter::successors(Some(self), |link| link.parent).any(|link| link.message == message)
    }
}

/// What [`build_field_decoder`] needs from one field's descriptor.
#[derive(Debug)]
pub(super) struct FieldPlan {
    pub(super) field: FieldDescriptor,
    pub(super) kind: Kind,
    pub(super) shape: FieldShape,
    /// How a singular or repeated message field decodes; `None` for other fields and maps.
    message: Option<NestedMessage>,
    /// The names of an enum field's values, shared by the plan's decoders;
    /// `None` when [`EnumRepr::Int32`] doesn't need them.
    enum_names: Option<Arc<EnumNames>>,
    /// [`FieldDescriptor::supports_presence`].
    pub(super) has_presence: bool,
    /// See [`DecoderState::wire_types`].
    pub(super) wire_types: WireTypes,
}

#[derive(Debug)]
pub(super) enum FieldShape {
    Singular,
    List,
    /// A map field, with its entries' key and value fields.
    Map {
        key: Box<FieldPlan>,
        value: Box<FieldPlan>,
    },
}

/// How a message field decodes.
#[derive(Debug)]
pub(super) enum NestedMessage {
    /// A type with its own decoder.
    WellKnown(WellKnown),
    /// A struct of the message's fields.
    Planned(MessagePlan),
    /// A back-edge of a recursive message (see [`MessagePlan::new`]).
    Raw,
}

/// The message types that decode to an Arrow type.
#[derive(Debug, Clone, Copy)]
pub(super) enum WellKnown {
    Timestamp,
    Duration,
    Date,
    TimeOfDay,
    DoubleValue,
    FloatValue,
    Int64Value,
    UInt64Value,
    Int32Value,
    UInt32Value,
    BoolValue,
    StringValue,
    BytesValue,
}

impl WellKnown {
    fn from_name(full_name: &str) -> Option<Self> {
        Some(match full_name {
            "google.protobuf.Timestamp" => Self::Timestamp,
            "google.protobuf.Duration" => Self::Duration,
            "google.type.Date" => Self::Date,
            "google.type.TimeOfDay" => Self::TimeOfDay,
            "google.protobuf.DoubleValue" => Self::DoubleValue,
            "google.protobuf.FloatValue" => Self::FloatValue,
            "google.protobuf.Int64Value" => Self::Int64Value,
            "google.protobuf.UInt64Value" => Self::UInt64Value,
            "google.protobuf.Int32Value" => Self::Int32Value,
            "google.protobuf.UInt32Value" => Self::UInt32Value,
            "google.protobuf.BoolValue" => Self::BoolValue,
            "google.protobuf.StringValue" => Self::StringValue,
            "google.protobuf.BytesValue" => Self::BytesValue,
            _ => return None,
        })
    }
}

impl FieldPlan {
    /// The plan of `field`, unless it's a map whose entry lacks a key or value.
    fn resolve(
        field: FieldDescriptor,
        config: &PtarsConfig,
        ancestors: &Ancestors<'_>,
    ) -> Option<Self> {
        let kind = field.kind();
        let shape = if field.is_map() {
            let Kind::Message(entry) = &kind else {
                return None;
            };
            let key = Self::resolve(entry.get_field_by_name("key")?, config, ancestors)?;
            let value = Self::resolve(entry.get_field_by_name("value")?, config, ancestors)?;
            FieldShape::Map {
                key: Box::new(key),
                value: Box::new(value),
            }
        } else if field.is_list() {
            FieldShape::List
        } else {
            FieldShape::Singular
        };
        let message = match &kind {
            Kind::Message(message) if !matches!(shape, FieldShape::Map { .. }) => {
                Some(match WellKnown::from_name(message.full_name()) {
                    Some(well_known) => NestedMessage::WellKnown(well_known),
                    None if ancestors.contains(message) => NestedMessage::Raw,
                    None => NestedMessage::Planned(MessagePlan::new_inner(
                        message,
                        config,
                        Some(ancestors),
                    )),
                })
            }
            _ => None,
        };
        let enum_names = match &kind {
            Kind::Enum(descriptor) if config.enum_repr != EnumRepr::Int32 => {
                Some(Arc::new(EnumNames::new(descriptor)))
            }
            _ => None,
        };
        Some(Self {
            wire_types: if config.strict_wire_types {
                WireTypes::of(&field)
            } else {
                WireTypes::ALL
            },
            has_presence: field.supports_presence(),
            field,
            kind,
            shape,
            message,
            enum_names,
        })
    }

    /// How this message field decodes.
    pub(super) fn message(&self) -> &NestedMessage {
        let message = self.message.as_ref();
        message.expect("resolve sets message for every message field but a map")
    }

    /// The names of this enum field's values, for [`EnumRepr::String`] and [`EnumRepr::Binary`].
    pub(super) fn enum_names(&self) -> Arc<EnumNames> {
        let names = self.enum_names.as_ref();
        Arc::clone(names.expect("resolve sets enum_names unless EnumRepr::Int32"))
    }
}
