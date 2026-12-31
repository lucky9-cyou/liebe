"""Check the installed wheel's PyO3 signatures against its bundled type stubs."""

from __future__ import annotations

import ast
import inspect
from importlib.resources import files
from types import ModuleType


def _assert_signature(native, declaration: ast.FunctionDef) -> None:
    # All native arguments are required and accept keywords, apart from the
    # implicit receiver. inspect.signature(cls) excludes the constructor's self.
    args = declaration.args
    assert not (args.posonlyargs or args.kwonlyargs or args.defaults), declaration.name
    assert args.vararg is None and args.kwarg is None, declaration.name
    expected = [arg.arg for arg in args.args]
    if declaration.name == "__init__":
        assert expected[0] == "self"
        expected = expected[1:]
    parameters = inspect.signature(native).parameters
    assert list(parameters) == expected, native
    for parameter in parameters.values():
        if parameter.name != "self":
            assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD, native
        assert parameter.default is inspect.Parameter.empty, native


def _methods(cls: ast.ClassDef, classes: dict[str, ast.ClassDef]) -> dict[str, ast.FunctionDef]:
    # The spline stubs share methods via private base classes.
    methods = {}
    for base in cls.bases:
        assert isinstance(base, ast.Name)
        methods.update(_methods(classes[base.id], classes))
    methods.update((item.name, item) for item in cls.body if isinstance(item, ast.FunctionDef))
    return methods


def assert_native_stub(module: ModuleType) -> None:
    """Compare functions, classes and inherited members, including PyO3 getters."""
    name = module.__name__.rsplit(".", 1)[-1]
    filename = "_liebe.pyi" if name == "_liebe" else f"{name}_native.pyi"
    stub = ast.parse(files("liebe").joinpath(filename).read_text(encoding="utf-8"))
    classes = {item.name: item for item in stub.body if isinstance(item, ast.ClassDef)}
    functions = {item.name: item for item in stub.body if isinstance(item, ast.FunctionDef)}
    public = {key for key in classes | functions if not key.startswith("_")}
    assert public == {key for key in dir(module) if not key.startswith("_")}

    for key in sorted(public):
        native = getattr(module, key)
        if key in functions:
            _assert_signature(native, functions[key])
            continue
        assert inspect.isclass(native)
        methods = _methods(classes[key], classes)
        assert {m for m in methods if not m.startswith("_")} == {
            m for m in dir(native) if not m.startswith("_")
        }, native
        assert ("__init__" in methods) == (native.__text_signature__ is not None), native
        assert ("__len__" in methods) == hasattr(native, "__len__"), native
        for method, declaration in methods.items():
            if method == "__init__":
                _assert_signature(native, declaration)
                continue
            target = getattr(native, method)
            decorators = {d.id for d in declaration.decorator_list if isinstance(d, ast.Name)}
            if inspect.isgetsetdescriptor(target):
                assert decorators == {"property"}, target
                assert [arg.arg for arg in declaration.args.args] == ["self"], target
                continue
            descriptor = inspect.getattr_static(native, method)
            expected = {"staticmethod"} if isinstance(descriptor, staticmethod) else set()
            assert decorators == expected, target
            _assert_signature(target, declaration)
