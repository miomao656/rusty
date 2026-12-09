fn main() {
    let path = std::env::args().nth(1).unwrap();
    let src = std::fs::read_to_string(&path).unwrap();
    let module = naga::front::wgsl::parse_str(&src).expect("parse");
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
    let info = validator.validate(&module).expect("validate");
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(naga::proc::GlobalCtx {
            types: &module.types,
            overrides: &module.overrides,
            global_expressions: &module.global_expressions,
            constants: &module.constants,
        })
        .expect("layout");

    for (handle, ty) in module.types.iter() {
        if let naga::TypeInner::Struct { members, span } = &ty.inner {
            let layout = &layouter[handle];
            println!(
                "struct @{handle:?} span={span} size={} align={:?}",
                layout.size, layout.alignment
            );
            for (i, m) in members.iter().enumerate() {
                println!("  [{}] {:?}", i, m.name);
            }
        }
    }
}