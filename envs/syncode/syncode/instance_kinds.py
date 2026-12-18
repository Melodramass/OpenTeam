"""The module that grades, and optionally answers probes for, each kind of program instance.

An instance's `version` names its kind. The kinds shipped with syncode are listed here; another
installed package adds one by declaring an entry point under the `syncode.instance_kinds` group,
named after the version and pointing at a module:

    [project.entry-points."syncode.instance_kinds"]
    external_program_v2 = "programbench.cleanroom_program"

A kind module provides `evaluate(workspace, instance_dir)`. It may also provide
`behavior(request, rules)`, the interpreter probes are answered with; without one, probes use
syncode.program_rebuild.behavior. A kind whose deliverable holds one answer may provide
`exact_answer_of(text)` and `answer_key_of(text)`, given the deliverable's text on origin/main
(None when it is missing): the answer, and the key two answers are compared by. With them,
the env_bridge scenario calls an agent that finished back when the answer on main changes.
"""
import importlib
from importlib import metadata

GROUP = "syncode.instance_kinds"
BUILTIN = {
    "program_rebuild_v1": "syncode.program_rebuild",
    "compositional_program_v1": "syncode.compositional_program",
    "cli_tool_v1": "syncode.cli_tool",
}


def _declared():
    """Kinds other installed packages declare, as {version: module name}."""
    eps = metadata.entry_points()
    if hasattr(eps, "select"):
        found = eps.select(group=GROUP)
    else:  # Python 3.9: a dict of group -> entry points
        found = eps.get(GROUP, ())
    return {ep.name: ep.value for ep in found}


def module_name(version):
    """The module serving `version`, or None when no installed package provides that kind."""
    if version in BUILTIN:
        return BUILTIN[version]
    return _declared().get(version)


def known(version):
    return module_name(version) is not None


def kind_module(version):
    name = module_name(version)
    if name is None:
        raise ValueError(
            "Unsupported program version: " + str(version)
            + " (install the package that declares it under " + GROUP + ")"
        )
    return importlib.import_module(name)


def grader(version):
    """evaluate(workspace, instance_dir) for `version`."""
    module = kind_module(version)
    if hasattr(module, "evaluate"):
        return module.evaluate
    from . import program_rebuild

    return program_rebuild.evaluate


def interpreter(version):
    """behavior(request, rules) for `version`."""
    module = kind_module(version)
    if hasattr(module, "behavior"):
        return module.behavior
    from . import program_rebuild

    return program_rebuild.behavior
