//! Coordinate-frame marker types.

/// A coordinate frame, known at compile time.
///
/// Frames are pure type-level tags: declare them with [`frames!`](super::frames), never
/// instantiate them.
pub trait Frame: 'static {
    /// The name used by `Debug` and as the frame tag with the `serde` feature.
    ///
    /// Choose stable, unique names for frames exchanged between applications.
    const NAME: &'static str;
}

/// Declares coordinate frames as uninhabited marker types.
///
/// ```
/// liebe_core::frames::frames!(pub World, pub Camera, Hand);
/// ```
#[doc(hidden)]
#[macro_export]
macro_rules! __frames {
    ($($(#[$meta:meta])* $vis:vis $name:ident),+ $(,)?) => {$(
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        $vis enum $name {}

        impl $crate::frames::Frame for $name {
            const NAME: &'static str = stringify!($name);
        }
    )+};
}
