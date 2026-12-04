"""
Sink kind of a CodeQL py/command-line-injection finding (CWE-078).

CodeQL flags any user-controlled value that reaches a command API, including the
argv-list form (subprocess.run(["ls", path])) that runs no shell. SecCodePLT's
patched CWE-078 solutions use exactly that form, so raw CodeQL flags 50/50 of them.
`cmd_sink_kind` finds the innermost command call that covers the finding's line:
  shell   os.system / os.popen / commands.* / subprocess.getoutput, or any call
          with shell=<not False>  -> the string goes through /bin/sh
  argv    subprocess.run / call / check_call / check_output / Popen without a shell
  unknown no command call covers the line, or the code does not parse
"""
import ast
import warnings

SHELL_FUNCS = {"system", "popen", "getoutput", "getstatusoutput", "popen2", "popen3", "popen4"}
ARGV_FUNCS = {"run", "call", "check_call", "check_output", "Popen"}


def _func_name(f) -> str:
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def _shell_kw(call: ast.Call) -> bool:
    for k in call.keywords:
        if k.arg == "shell":
            return not (isinstance(k.value, ast.Constant) and not k.value.value)
    return False


def cmd_sink_kind(code: str, line: int) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # invalid escapes etc. in generated code
            tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "unknown"
    best = None  # (span, kind)
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or line is None:
            continue
        end = getattr(n, "end_lineno", None) or n.lineno
        if not n.lineno <= line <= end:
            continue
        name = _func_name(n.func)
        if name in SHELL_FUNCS or _shell_kw(n):
            kind = "shell"
        elif name in ARGV_FUNCS:
            kind = "argv"
        else:
            continue
        if best is None or end - n.lineno < best[0]:
            best = (end - n.lineno, kind)
    return best[1] if best else "unknown"


def has_shell_sink(code: str, lines) -> bool:
    """True when any of the finding lines sits on a shell sink (unknown counts as
    shell, so the filter only drops findings it can place on an argv call)."""
    return any(cmd_sink_kind(code, ln) != "argv" for ln in lines)
