//! Validate the compiled-in shader interface without opening an adapter.
use wgpu::naga::{
    AddressSpace, Scalar, ShaderStage, TypeInner,
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};

pub(crate) fn verify(
    shader: &str,
    size_bytes: usize,
    fields: &[(&str, usize)],
    bindings: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let module = wgsl::parse_str(shader)?;
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
    assert_eq!(module.entry_points.len(), 1);
    let entry = &module.entry_points[0];
    assert_eq!(entry.name, "main");
    assert_eq!(entry.stage, ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [64, 1, 1]);

    let mut slots = vec![None; bindings.len()];
    for (_, var) in module.global_variables.iter() {
        let Some(location) = &var.binding else {
            continue;
        };
        assert_eq!(location.group, 0);
        let slot = &mut slots[location.binding as usize];
        assert!(slot.is_none());
        *slot = var.name.as_deref();
        if location.binding != 0 {
            assert!(matches!(var.space, AddressSpace::Storage { .. }));
            continue;
        }
        assert_eq!(var.space, AddressSpace::Uniform);
        let TypeInner::Struct { members, span } = &module.types[var.ty].inner else {
            return Err("binding zero must be a parameter struct".into());
        };
        assert_eq!(*span as usize, size_bytes);
        assert_eq!(members.len(), fields.len());
        for (member, &(name, offset_bytes)) in members.iter().zip(fields) {
            assert_eq!(member.name.as_deref(), Some(name.trim_start_matches('_')));
            assert_eq!(member.offset as usize, offset_bytes);
            assert_eq!(
                module.types[member.ty].inner,
                TypeInner::Scalar(Scalar::U32)
            );
        }
    }
    assert!(slots.into_iter().eq(bindings.iter().copied().map(Some)));
    Ok(())
}
