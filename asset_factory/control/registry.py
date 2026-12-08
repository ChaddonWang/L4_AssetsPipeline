"""Typed application operations shared by Qt, CLI and MCP."""

import inspect
import types
from dataclasses import dataclass
from ..personal_paths import asset_path as workspace_path  # noqa: F401
from typing import get_args, get_origin

OPERATIONS = {}


class ControlError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def schema(kind):
    if get_origin(kind) is types.UnionType:
        return {"anyOf": [schema(k) for k in get_args(kind)]}
    return {
        "type": {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
            type(None): "null",
        }[kind]
    }


@dataclass
class Operation:
    handler: object
    access: str
    transactional: bool
    arguments: dict
    description: str

    def spec(self, name):
        props = {k: schema(v.annotation) for k, v in self.arguments.items()}
        required = [
            k for k, p in self.arguments.items() if p.default is inspect.Parameter.empty
        ]
        if self.access == "edit":
            props["expected_revision"] = {"type": "string"}
        return {
            "name": name.replace(".", "_"),
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": False,
            },
        }

    def check(self, values):
        signature = inspect.Signature(self.arguments.values())
        bound = signature.bind(**values)
        for key, value in bound.arguments.items():
            kind = self.arguments[key].annotation
            choices = get_args(kind) or (kind,)
            if type(value) not in choices and not (
                type(value) is int and float in choices
            ):
                raise ValueError(f"{key} 参数类型错误，需要 {kind}")


def command(name, access="read", *, graph=False):
    def register(fn):
        args = list(inspect.signature(fn, eval_str=True).parameters.values())[1:]
        OPERATIONS[name] = Operation(
            fn, access, graph, {p.name: p for p in args}, fn.__doc__ or name
        )
        return fn

    return register
