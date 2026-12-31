//! Coordinate-frame marker types.

/// A coordinate frame, known at compile time.
///
/// Frames are pure type-level tags: declare them with [`frames!`](crate::frames), never
/// instantiate them.
pub trait Frame: 'static {
    /// Human-readable name, used by `Debug` output.
    const NAME: &'static str;
}

/// Declares coordinate frames as uninhabited marker types.
///
/// ```
/// liebe_frames::frames!(pub World, pub Camera, Hand);
/// ```
#[macro_export]
macro_rules! frames {
    ($($(#[$meta:meta])* $vis:vis $name:ident),+ $(,)?) => {$(
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        $vis enum $name {}

        impl $crate::Frame for $name {
            const NAME: &'static str = stringify!($name);
        }
    )+};
}
