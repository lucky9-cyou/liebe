//! XML fields shared by the robot description readers.

use alloc::format;
use core::fmt;

use roxmltree::{Document, Node};

use super::{LinkInertia, ModelError};
use crate::dynamics::multibody::SpatialInertia;
use crate::{Mat3, Scalar, Se3, Vec3, Vector};

pub(super) fn parse(source: &str) -> Result<Document<'_>, ModelError> {
    Document::parse(source).map_err(|e| ModelError::new(format!("invalid XML: {e}")))
}

pub(super) fn error(node: Node<'_, '_>, message: impl fmt::Display) -> ModelError {
    let position = node.document().text_pos_at(node.range().start);
    ModelError::new(format!("<{}> at {position}: {message}", node.tag_name().name()))
}

pub(super) fn child<'a, 'input>(
    node: Node<'a, 'input>,
    tag: &str,
) -> Result<Option<Node<'a, 'input>>, ModelError> {
    let mut children = node.children().filter(|child| child.has_tag_name(tag));
    let first = children.next();
    if let Some(duplicate) = children.next() {
        return Err(error(duplicate, "duplicate element"));
    }
    Ok(first)
}

pub(super) fn required_child<'a, 'input>(
    node: Node<'a, 'input>,
    tag: &str,
) -> Result<Node<'a, 'input>, ModelError> {
    child(node, tag)?.ok_or_else(|| error(node, format_args!("missing <{tag}>")))
}

/// Reject unknown fields on physical quantities to avoid silently using defaults.
pub(super) fn check(
    node: Node<'_, '_>,
    attributes: &[&str],
    children: &[&str],
) -> Result<(), ModelError> {
    if node.tag_name().namespace().is_some() {
        return Err(error(node, "unsupported namespace"));
    }
    for attr in node.attributes() {
        if attr.namespace().is_some() || !attributes.contains(&attr.name()) {
            return Err(error(node, format_args!("unsupported attribute '{}'", attr.name())));
        }
    }
    for child in node.children() {
        if child.is_text() && child.text().is_some_and(|text| !text.trim().is_empty()) {
            return Err(error(node, "unexpected text"));
        }
        if child.is_element()
            && (child.tag_name().namespace().is_some()
                || !children.contains(&child.tag_name().name()))
        {
            return Err(error(child, "unsupported element"));
        }
    }
    Ok(())
}

pub(super) fn required<'a>(node: Node<'a, '_>, attr: &str) -> Result<&'a str, ModelError> {
    node.attribute(attr)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| error(node, format_args!("missing '{attr}' attribute")))
}

pub(super) fn number<S: Scalar>(node: Node<'_, '_>, attr: &str) -> Result<S, ModelError> {
    let [x] = numbers(node, attr)?.0;
    Ok(x)
}

pub(super) fn numbers<S: Scalar, const N: usize>(
    node: Node<'_, '_>,
    attr: &str,
) -> Result<Vector<S, N>, ModelError> {
    let mut words = required(node, attr)?.split_ascii_whitespace();
    let invalid = || error(node, format_args!("'{attr}' requires {N} finite numbers"));
    let mut values = Vector::zeros();
    for x in &mut values.0 {
        *x = words
            .next()
            .and_then(|word| word.parse::<f64>().ok())
            .map(S::lit)
            .filter(|v| v.is_finite())
            .ok_or_else(invalid)?;
    }
    if words.next().is_some() {
        return Err(invalid());
    }
    Ok(values)
}

/// Scale before squaring to normalize even subnormal axes.
pub(super) fn axis<S: Scalar>(node: Node<'_, '_>, axis: Vec3<S>) -> Result<Vec3<S>, ModelError> {
    if !axis.iter().all(|x| x.is_finite()) {
        return Err(error(node, "non-finite axis"));
    }
    let scale = axis.0.into_iter().map(S::abs).fold(S::ZERO, S::max);
    if scale == S::ZERO {
        return Err(error(node, "zero axis"));
    }
    Ok(axis.map(|x| x / scale).normalized())
}

/// A physically consistent inertia expressed at the center of mass.
pub(super) fn inertia<S: Scalar>(
    node: Node<'_, '_>,
    mass: S,
    link_from_com: Se3<S>,
    tensor: Mat3<S>,
) -> Result<LinkInertia<S>, ModelError> {
    let at_com = SpatialInertia::try_new(mass, Vec3::zeros(), tensor)
        .ok_or_else(|| error(node, "expected positive mass and a finite symmetric inertia"))?;
    // Sylvester's criterion after scaling to keep the principal minors in range.
    let scale = tensor.max_abs();
    if scale == S::ZERO {
        return Err(error(node, "zero inertia tensor"));
    }
    let scaled = tensor.map(|x| x / scale);
    let [[xx, xy, _], [_, yy, _], _] = scaled.0;
    if !(xx > S::ZERO && xx * yy > xy.squared() && scaled.determinant() > S::ZERO) {
        return Err(error(node, "inertia is not positive definite"));
    }
    // A zero determinant can round upward. Require the smallest moment to
    // exceed the same Jacobi roundoff budget used at the planar-body equality.
    let moments = scaled.svd().sigma;
    let [largest, middle, smallest] = moments.0;
    let roundoff = S::lit(16.0) * S::EPSILON * largest;
    if !moments.iter().all(|x| x.is_finite()) || smallest <= roundoff {
        return Err(error(node, "inertia is not positive definite at this precision"));
    }
    if largest > middle + smallest + roundoff {
        return Err(error(node, "principal moments violate the triangle inequality"));
    }
    Ok(LinkInertia { link_from_com, at_com })
}
