//! Physical wgpu kernels grouped by the layout consumed by each dispatch.
#[cfg(test)]
pub(crate) mod contracts;

#[cfg(test)]
macro_rules! shader_contract {
    ($name:ident, $params:ident { $($field:ident),+ }, [ $($binding:ident),+ ]) => {
        #[test]
        fn $name() -> std::result::Result<(), Box<dyn std::error::Error>> {
            super::contracts::verify(
                include_str!(concat!("shaders/", stringify!($name), ".wgsl")),
                std::mem::size_of::<$params>(),
                &[$((stringify!($field), std::mem::offset_of!($params, $field))),+],
                &[$(stringify!($binding)),+],
            )
        }
    };
}

pub(super) mod bipartite;
pub(super) mod buffers;
pub(super) mod community;
pub(super) mod frontier;
pub(super) mod pipeline;
pub(super) mod propagate;
pub(super) mod spmv;
