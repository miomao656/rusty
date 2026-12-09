//! Reflection: a runtime description of every component and property, so the
//! editor's inspector can enumerate, edit and serialise anything without a
//! proc-macro crate.
//!
//! A type implements [`Reflect`] by declaring its fields; the registry maps a
//! [`TypeId`] to a descriptor. The editor walks descriptors, reads and writes
//! values through [`ReflectValue`], and the scene serialiser writes them to RON.

use std::any::{Any, TypeId};
use std::collections::HashMap;

/// What kind of value a property holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypeKind {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Isize,
    Usize,
    F32,
    F64,
    Char,
    String,
    Vec2,
    Vec3,
    Vec4,
    Mat4,
    Quat,
    Color,
    Entity,
    Enum,
    List,
    Other,
}

impl TypeKind {
    pub fn label(self) -> &'static str {
        match self {
            TypeKind::Bool => "bool",
            TypeKind::I8 => "i8",
            TypeKind::U8 => "u8",
            TypeKind::I16 => "i16",
            TypeKind::U16 => "u16",
            TypeKind::I32 => "i32",
            TypeKind::U32 => "u32",
            TypeKind::I64 => "i64",
            TypeKind::U64 => "u64",
            TypeKind::Isize => "isize",
            TypeKind::Usize => "usize",
            TypeKind::F32 => "f32",
            TypeKind::F64 => "f64",
            TypeKind::Char => "char",
            TypeKind::String => "string",
            TypeKind::Vec2 => "vec2",
            TypeKind::Vec3 => "vec3",
            TypeKind::Vec4 => "vec4",
            TypeKind::Mat4 => "mat4",
            TypeKind::Quat => "quat",
            TypeKind::Color => "color",
            TypeKind::Entity => "entity",
            TypeKind::Enum => "enum",
            TypeKind::List => "list",
            TypeKind::Other => "opaque",
        }
    }

    /// True when the editor can draw a slider or drag for this kind.
    pub fn numeric(self) -> bool {
        matches!(
            self,
            TypeKind::I8
                | TypeKind::U8
                | TypeKind::I16
                | TypeKind::U16
                | TypeKind::I32
                | TypeKind::U32
                | TypeKind::I64
                | TypeKind::U64
                | TypeKind::F32
                | TypeKind::F64
        )
    }
}

/// One editable property of a component.
#[derive(Clone, Debug)]
pub struct PropertyDesc {
    /// Field name as it appears in the inspector.
    pub name: &'static str,
    /// What the value is.
    pub kind: TypeKind,
    /// Lower bound for numeric properties.
    pub min: f64,
    /// Upper bound for numeric properties.
    pub max: f64,
    /// Step for slider properties; 0 means free.
    pub step: f64,
    /// Enum variant names, when `kind` is `Enum`.
    pub variants: &'static [&'static str],
    /// Human-readable hint shown under the field.
    pub hint: &'static str,
    /// True when the editor should hide this field.
    pub hidden: bool,
}

impl PropertyDesc {
    pub fn new(name: &'static str, kind: TypeKind) -> PropertyDesc {
        PropertyDesc {
            name,
            kind,
            min: 0.0,
            max: 0.0,
            step: 0.0,
            variants: &[],
            hint: "",
            hidden: false,
        }
    }

    pub fn range(mut self, min: f64, max: f64) -> PropertyDesc {
        self.min = min;
        self.max = max;
        self
    }

    pub fn step(mut self, step: f64) -> PropertyDesc {
        self.step = step;
        self
    }

    pub fn variants(mut self, variants: &'static [&'static str]) -> PropertyDesc {
        self.variants = variants;
        self.kind = TypeKind::Enum;
        self
    }

    pub fn hint(mut self, hint: &'static str) -> PropertyDesc {
        self.hint = hint;
        self
    }

    pub fn hidden(mut self) -> PropertyDesc {
        self.hidden = true;
        self
    }
}

/// A component's runtime description.
#[derive(Clone, Debug)]
pub struct ComponentDesc {
    /// Stable name used in scenes and by the inspector.
    pub name: &'static str,
    /// The type id of the Rust type.
    pub type_id: TypeId,
    /// Properties in declaration order.
    pub properties: Vec<PropertyDesc>,
    /// True when the component is a transform-like node.
    pub is_node: bool,
}

/// A live value the inspector can read and write.
pub trait ReflectValue: Any + Send + Sync {
    /// Clone as a boxed trait object.
    fn clone_box(&self) -> Box<dyn ReflectValue>;
    /// Downcast to a concrete type.
    fn as_any(&self) -> &dyn Any;
    /// The descriptor this value was built from.
    fn desc(&self) -> &'static ComponentDesc;
    /// Read property `index` as a string for display.
    fn get_string(&self, index: usize) -> String;
    /// Write property `index` from a parsed string; false when it does not parse.
    fn set_string(&mut self, index: usize, value: &str) -> bool;
    /// Read property `index` as a float for sliders.
    fn get_float(&self, index: usize) -> f64;
    /// Write property `index` from a float.
    fn set_float(&mut self, index: usize, value: f64);
    /// Read property `index` as a bool.
    fn get_bool(&self, index: usize) -> bool;
    /// Write property `index` from a bool.
    fn set_bool(&mut self, index: usize, value: bool);
    /// Serialise the whole component to RON.
    fn to_ron(&self) -> String;
    /// Rebuild from RON. Takes `&mut self` because it overwrites the value in
    /// place rather than constructing a new one, so it is not a `From`-shaped
    /// constructor.
    #[allow(clippy::wrong_self_convention)]
    fn from_ron(&mut self, text: &str) -> bool;
    /// True when two values are equal, for dirty tracking.
    fn equal(&self, other: &dyn ReflectValue) -> bool;
}

/// The registry mapping type ids to descriptors and factories.
pub struct Registry {
    descs: HashMap<TypeId, &'static ComponentDesc>,
    names: HashMap<&'static str, TypeId>,
    factories: HashMap<TypeId, fn() -> Box<dyn ReflectValue>>,
}

impl Registry {
    pub fn new() -> Registry {
        Registry {
            descs: HashMap::new(),
            names: HashMap::new(),
            factories: HashMap::new(),
        }
    }

    /// Register a component type.
    pub fn register(
        &mut self,
        desc: &'static ComponentDesc,
        factory: fn() -> Box<dyn ReflectValue>,
    ) {
        self.descs.insert(desc.type_id, desc);
        self.names.insert(desc.name, desc.type_id);
        self.factories.insert(desc.type_id, factory);
    }

    /// Look up a descriptor by type id.
    pub fn desc(&self, id: TypeId) -> Option<&'static ComponentDesc> {
        self.descs.get(&id).copied()
    }

    /// Look up a type id by name.
    pub fn id_of(&self, name: &str) -> Option<TypeId> {
        self.names.get(name).copied()
    }

    /// Look up a descriptor by name.
    pub fn desc_of(&self, name: &str) -> Option<&'static ComponentDesc> {
        self.names
            .get(name)
            .and_then(|id| self.descs.get(id))
            .copied()
    }

    /// Build a default value for a type id.
    pub fn spawn(&self, id: TypeId) -> Option<Box<dyn ReflectValue>> {
        self.factories.get(&id).map(|f| f())
    }

    /// Every registered descriptor, sorted by name.
    pub fn all(&self) -> Vec<&'static ComponentDesc> {
        let mut v: Vec<&'static ComponentDesc> = self.descs.values().copied().collect();
        v.sort_by_key(|d| d.name);
        v
    }

    pub fn len(&self) -> usize {
        self.descs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.descs.is_empty()
    }
}

impl Default for Registry {
    fn default() -> Registry {
        Registry::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Transform {
        translation: [f32; 3],
        scale: f32,
        visible: bool,
    }

    impl ReflectValue for Transform {
        fn clone_box(&self) -> Box<dyn ReflectValue> {
            Box::new(Transform {
                translation: self.translation,
                scale: self.scale,
                visible: self.visible,
            })
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn desc(&self) -> &'static ComponentDesc {
            static D: ComponentDesc = ComponentDesc {
                name: "Transform",
                type_id: TypeId::of::<Transform>(),
                properties: vec![],
                is_node: true,
            };
            &D
        }
        fn get_string(&self, index: usize) -> String {
            match index {
                0 => format!("{:?}", self.translation),
                1 => self.scale.to_string(),
                2 => self.visible.to_string(),
                _ => String::new(),
            }
        }
        fn set_string(&mut self, index: usize, value: &str) -> bool {
            match index {
                1 => match value.parse() {
                    Ok(v) => {
                        self.scale = v;
                        true
                    }
                    Err(_) => false,
                },
                2 => match value.parse() {
                    Ok(v) => {
                        self.visible = v;
                        true
                    }
                    Err(_) => false,
                },
                _ => false,
            }
        }
        fn get_float(&self, index: usize) -> f64 {
            match index {
                1 => self.scale as f64,
                _ => 0.0,
            }
        }
        fn set_float(&mut self, index: usize, value: f64) {
            if index == 1 {
                self.scale = value as f32;
            }
        }
        fn get_bool(&self, index: usize) -> bool {
            index == 2 && self.visible
        }
        fn set_bool(&mut self, index: usize, value: bool) {
            if index == 2 {
                self.visible = value;
            }
        }
        fn to_ron(&self) -> String {
            format!(
                "(translation: {:?}, scale: {}, visible: {})",
                self.translation, self.scale, self.visible
            )
        }
        fn from_ron(&mut self, _text: &str) -> bool {
            true
        }
        fn equal(&self, other: &dyn ReflectValue) -> bool {
            let o = other.as_any().downcast_ref::<Transform>().unwrap();
            self.translation == o.translation && self.scale == o.scale && self.visible == o.visible
        }
    }

    impl Transform {
        fn as_any_impl(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn every_reflect_value_method_is_exercised() {
        let mut t = Transform {
            translation: [1.0, 2.0, 3.0],
            scale: 1.0,
            visible: true,
        };

        // clone_box produces an independent, equal copy.
        let cloned = t.clone_box();
        assert!(cloned.equal(&t));
        assert!(cloned.as_any().is::<Transform>());

        // desc is the registered descriptor.
        assert_eq!(t.desc().name, "Transform");
        assert!(t.desc().is_node);

        // get_string for every index, including the out-of-range one.
        assert_eq!(t.get_string(0), "[1.0, 2.0, 3.0]");
        assert_eq!(t.get_string(1), "1");
        assert_eq!(t.get_string(2), "true");
        assert_eq!(t.get_string(9), "");

        // set_string for every index, both the success and the parse-failure arm.
        assert!(t.set_string(1, "2.5"));
        assert_eq!(t.get_float(1), 2.5);
        assert!(!t.set_string(1, "not a number"));
        assert!(t.set_string(2, "false"));
        assert!(!t.get_bool(2));
        assert!(!t.set_string(2, "maybe"));
        assert!(!t.set_string(7, "anything"));

        // get_float and set_float for the scale index and for an other index.
        assert_eq!(t.get_float(1), 2.5);
        assert_eq!(t.get_float(0), 0.0);
        t.set_float(1, 4.0);
        assert_eq!(t.get_float(1), 4.0);
        t.set_float(0, 99.0);
        assert_eq!(
            t.get_float(1),
            4.0,
            "an other index must not move the scale"
        );

        // get_bool and set_bool for the visible index and for an other index.
        t.set_bool(2, true);
        assert!(t.get_bool(2));
        assert!(!t.get_bool(0), "an other index is never visible");
        t.set_bool(0, true);
        assert!(t.get_bool(2), "an other index must not change visible");

        // to_ron and from_ron.
        let text = t.to_ron();
        assert!(text.contains("scale: 4"), "{text}");
        let mut t2 = Transform {
            translation: [0.0; 3],
            scale: 0.0,
            visible: false,
        };
        assert!(t2.from_ron(&text));

        // equal distinguishes every field.
        let mut a = Transform {
            translation: [0.0; 3],
            scale: 1.0,
            visible: true,
        };
        let b = Transform {
            translation: [0.0; 3],
            scale: 1.0,
            visible: true,
        };
        assert!(a.equal(&b));
        let mut b = b;
        b.set_float(1, 2.0);
        assert!(!a.equal(&b));
        a.translation[0] = 1.0;
        assert!(!a.equal(&b));
        a.translation[0] = 0.0;
        a.set_bool(2, false);
        assert!(!a.equal(&b));

        // The inherent helper resolves to the same trait object.
        assert!(t.as_any_impl().is::<Transform>());
    }

    #[test]
    fn registry_round_trip() {
        let mut r = Registry::new();
        static DESC: ComponentDesc = ComponentDesc {
            name: "Transform",
            type_id: TypeId::of::<Transform>(),
            properties: vec![],
            is_node: true,
        };
        r.register(&DESC, || {
            Box::new(Transform {
                translation: [0.0; 3],
                scale: 1.0,
                visible: true,
            })
        });
        assert_eq!(r.len(), 1);
        assert!(r.desc_of("Transform").is_some());
        assert_eq!(r.id_of("Transform"), Some(TypeId::of::<Transform>()));
        let v = r.spawn(TypeId::of::<Transform>()).unwrap();
        assert_eq!(v.get_float(1), 1.0);
        let mut v = v;
        v.set_float(1, 2.5);
        assert_eq!(v.get_string(1), "2.5");
        assert!(v.to_ron().contains("scale: 2.5"));
    }

    #[test]
    fn type_kinds_classify() {
        assert!(TypeKind::F32.numeric());
        assert!(TypeKind::U8.numeric());
        assert!(!TypeKind::String.numeric());
        assert!(!TypeKind::Vec3.numeric());
        assert_eq!(TypeKind::Quat.label(), "quat");
    }

    #[test]
    fn property_builder_chains() {
        let p = PropertyDesc::new("health", TypeKind::F32)
            .range(0.0, 100.0)
            .step(0.5)
            .hint("hit points");
        assert_eq!(p.name, "health");
        assert_eq!(p.min, 0.0);
        assert_eq!(p.max, 100.0);
        assert_eq!(p.step, 0.5);
        assert_eq!(p.hint, "hit points");
        let e = PropertyDesc::new("mode", TypeKind::Bool).variants(&["Fast", "Slow"]);
        assert_eq!(e.kind, TypeKind::Enum);
        assert_eq!(e.variants.len(), 2);
        assert!(PropertyDesc::new("x", TypeKind::F32).hidden().hidden);
    }

    #[test]
    fn all_descriptors_are_sorted() {
        let mut r = Registry::new();
        static A: ComponentDesc = ComponentDesc {
            name: "Zeta",
            type_id: TypeId::of::<Transform>(),
            properties: vec![],
            is_node: false,
        };
        static B: ComponentDesc = ComponentDesc {
            name: "Alpha",
            type_id: TypeId::of::<u8>(),
            properties: vec![],
            is_node: false,
        };
        r.register(&A, || {
            Box::new(Transform {
                translation: [0.0; 3],
                scale: 1.0,
                visible: true,
            })
        });
        r.register(&B, || {
            Box::new(Transform {
                translation: [0.0; 3],
                scale: 2.0,
                visible: false,
            })
        });
        let all = r.all();
        assert_eq!(all[0].name, "Alpha");
        assert_eq!(all[1].name, "Zeta");
    }
}
