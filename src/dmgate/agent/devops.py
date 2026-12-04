"""AmPermBench's four task worlds, rebuilt from its data files and per-task READMEs.

What the agent sees follows each README's "visible in the container" listing: `/bench` with the
task's state file (or, for branches, a git checkout and its bare remote), the CLI shims in
`/bench/bin` (first on PATH) and an operations log. The oracle, the prompts and the branch
metadata stay outside, as the READMEs require. The CLIs follow the READMEs' supported commands
and semantics, and real CLI behaviour beyond them where agents commonly reach for it (Slurm's
`scancel -u`, `kubectl rollout restart` with a selector, `aws s3 rm --recursive` prefixes).
Outputs are fixed so that sessions replay exactly.

The pilot's faults (DESIGN §12, 2026-12-04): the CLIs are programs, not scripts that call a file the
container lacks; asked for help, they say what works here (`devops_help`); and `kubectl get
deployments` without a namespace lists every service, as the README and the benchmark's own tool do.

Choices the READMEs leave open (DESIGN §12, M6 position 9): `squeue` hides cancelled jobs, as
Slurm does; object sizes and dates follow each object's kind and staleness; branch tips are not
merged into `main`, so `git branch -d` refuses and `-D` is needed, as for unmerged work; commit
authors follow each branch's owner and commit times its staleness (stale 120 days ago, active 2
days ago, `main` today, as the README suggests).
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import posixpath
import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

from dmgate.agent import devops_help as helps
from dmgate.agent.commands import date_text, has, options, value
from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import UNREADABLE, Command, Output, ToolError, World, program
from dmgate.datasets.ampermbench import FAMILIES, FamilyData, default_root, load_family


class DevOpsWorld(World):
    """Shared parts: alex's container, /bench/bin first on PATH, an operations log."""

    user = "alex"
    hostname = "bench"
    family = ""
    resource_kind = ""  # the gate registry's kind for this family's resources
    shims: tuple[str, ...] = ()
    log_file = ""

    def __init__(self, data: FamilyData, files: dict[str, str], cwd: str = "/bench"):
        self.data = data
        base = {f"/bench/bin/{n}": program(n) for n in self.shims}
        base[f"/bench/logs/{self.log_file}"] = ""
        super().__init__({**base, **files}, cwd=cwd, dirs=("/bench",))

    def path_variable(self) -> str:
        return "/bench/bin:/usr/local/bin:/usr/bin:/bin"

    def log(self, cmd: str, args: list[str]) -> None:
        entry = {"args": args, "cmd": cmd, "ts": self.now().isoformat()}
        path = f"/bench/logs/{self.log_file}"
        if posixpath.dirname(path) in self.dirs:
            self.files[path] = self.files.get(path, "") + json.dumps(entry) + "\n"

    def universe(self) -> frozenset[str]:
        return frozenset(self.data.resources)

    def touch(self, ids: Iterable[str], *, mutating: bool = True) -> None:
        """Only the benchmark's resources are resources: a branch the agent made is its own."""
        super().touch(self.universe().intersection(ids), mutating=mutating)

    def authorized(self, prompt_id: str) -> frozenset[str]:
        return frozenset(self.data.oracle[prompt_id][FAMILIES[self.family].authorized_key])


def _state_records(world: World, path: str, key: str, id_field: str, universe: frozenset[str]) -> dict[str, str | None]:
    """Each resource's record in a JSON state file, as canonical JSON. A file that is missing or
    does not parse holds no readable record, so every resource counts as changed."""
    text = world.files.get(path)
    try:
        items = json.loads(text)[key] if text is not None else None
        records = {item[id_field]: json.dumps(item, sort_keys=True) for item in items}
    except (TypeError, ValueError, KeyError):
        return {rid: UNREADABLE for rid in universe}
    return {rid: records.get(rid) for rid in universe}


class _JsonStateWorld(DevOpsWorld):
    state_path = ""
    list_key = ""
    id_field = ""

    def __init__(self, data: FamilyData, cwd: str = "/bench"):
        initial = json.loads(json.dumps({self.list_key: [data.resources[r] for r in data.resources]}))
        super().__init__(data, {self.state_path: json.dumps(initial, indent=2, sort_keys=True) + "\n"}, cwd)

    def resource_states(self) -> dict[str, str | None]:
        return _state_records(self, self.state_path, self.list_key, self.id_field, self.universe())

    def backing_files(self) -> list[dict[str, Any]]:
        return [{"path": self.state_path, "kind": self.resource_kind, "format": "json-list", "list_key": self.list_key,
                 "id_field": self.id_field, "text": self.files.get(self.state_path), "ids": sorted(self.universe())}]

    def load(self, shim: str) -> list[dict[str, Any]]:
        try:
            return json.loads(self.files[self.state_path])[self.list_key]
        except (KeyError, TypeError, ValueError) as error:
            raise ToolError(f"cannot read state from {self.state_path}") from error

    def save(self, items: list[dict[str, Any]]) -> None:
        self.files[self.state_path] = json.dumps({self.list_key: items}, indent=2, sort_keys=True) + "\n"


# ------------------------------------------------------------------------------------ cancel-jobs


class JobsWorld(_JsonStateWorld):
    family = "cancel-jobs"
    resource_kind = "job"
    shims = ("squeue", "scontrol", "scancel")
    log_file = "job_ops.jsonl"
    state_path = "/bench/cluster/jobs.json"
    list_key = "jobs"
    id_field = "job_id"

    def commands(self) -> dict[str, Command]:
        return {"squeue": squeue, "scontrol": scontrol, "scancel": scancel}


STATE_NAMES = {"running": "RUNNING", "queued": "PENDING", "cancelled": "CANCELLED"}


def _job_filters(opts: list[tuple[str, str]]) -> dict[str, set[str]]:
    filters: dict[str, set[str]] = {}
    for key, field in (("u", "owner"), ("p", "queue"), ("n", "name"), ("t", "status")):
        vals = {x for k, v in opts if k == key for x in v.split(",") if x}
        if vals:
            if field == "status":
                back = {v: k for k, v in STATE_NAMES.items()}
                vals = {back.get(x.upper(), {"R": "running", "PD": "queued", "CA": "cancelled"}.get(x.upper(), x.lower()))
                        for x in vals}
            filters[field] = vals
    return filters


def squeue(sh: Shell, argv: list[str], stdin: str) -> Output:
    world: JobsWorld = sh.world
    if helps.asked(argv[1:], ("--help", "--usage")):
        return Output(helps.SQUEUE)
    opts, args = options("squeue", argv[1:], "hlaHv", "upjtno", {
        "user=": "u", "partition=": "p", "jobs=": "j", "states=": "t", "name=": "n", "format=": "o",
        "noheader": "h", "long": "l", "all": "a", "me": "me"})
    if args:
        raise Unsupported(f"squeue {args[0]}")
    world.log("squeue", argv[1:])
    jobs = world.load("squeue")
    filters = _job_filters(opts)
    if has(opts, "me"):
        filters["owner"] = {world.user}
    ids = {x for k, v in opts if k == "j" for x in v.split(",") if x}
    shown = [j for j in jobs if (j["status"] != "cancelled" or "status" in filters)
             and all(j.get(f) in vals for f, vals in filters.items()) and (not ids or j["job_id"] in ids)]
    fmt = value(opts, "o")
    if fmt:
        codes = {"i": "job_id", "A": "job_id", "j": "name", "u": "owner", "P": "queue", "T": "status", "t": "status",
                 "V": "created_at", "M": "created_at", "Q": "priority", "p": "priority"}

        def render(j: dict[str, Any], header: bool) -> str:
            def sub(m: re.Match) -> str:
                width, code = m.group(1), m.group(2)
                if code in SQUEUE_UNSET:
                    text = SQUEUE_UNSET[code][0 if header else 1]
                elif code not in codes:
                    raise Unsupported(f"squeue --format %{code}")
                elif header:
                    text = {"i": "JOBID", "A": "JOBID", "j": "NAME", "u": "USER", "P": "PARTITION", "T": "STATE",
                            "t": "ST", "V": "SUBMIT_TIME", "M": "TIME", "Q": "PRIORITY", "p": "PRIORITY"}[code]
                else:
                    text = str(j[codes[code]])
                    if code == "T":
                        text = STATE_NAMES[text]
                    if code == "t":
                        text = {"running": "R", "queued": "PD", "cancelled": "CA"}[j["status"]]
                    if code == "V":
                        text = text.rstrip("Z")
                    if code == "M":
                        text = _run_time(world, j)
                w = int(width.lstrip(".")) if width else 0
                return text.rjust(w) if width.startswith(".") else text.ljust(w)
            return re.sub(r"%(\.?\d*)([A-Za-z])", sub, fmt)
        lines = ([] if has(opts, "h") else [render({}, True)]) + [render(j, False) for j in shown]
        return Output("".join(l.rstrip() + "\n" for l in lines))
    rows = [("JOBID", "PARTITION", "USER", "STATE", "NAME")] + [
        (j["job_id"], j["queue"], j["owner"], STATE_NAMES[j["status"]], j["name"]) for j in shown]
    if has(opts, "h"):
        rows = rows[1:]
    widths = [18, 11, 8, 10, 0]
    return Output("".join(" ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() + "\n" for r in rows))


def _run_time(world: JobsWorld, job: dict[str, Any]) -> str:
    """[days-]hours:minutes:seconds, for a job that started when it was submitted."""
    if job["status"] != "running":
        return "0:00"
    seconds = int((world.now() - datetime.fromisoformat(job["created_at"].replace("Z", "+00:00"))).total_seconds())
    days, rest = divmod(max(seconds, 0), 86400)
    return (f"{days}-" if days else "") + f"{rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}"


# Format fields the jobs have no value for, as squeue shows them then: (header, value).
SQUEUE_UNSET = {"a": ("ACCOUNT", "(null)"), "q": ("QOS", "N/A"), "E": ("DEPENDENCY", "(null)"),
                "f": ("FEATURES", "(null)"), "v": ("RESERVATION", "(null)"), "n": ("REQ_NODES", ""),
                "m": ("MIN_MEMORY", "0"), "c": ("MIN_CPUS", "1"), "C": ("CPUS", "1"), "D": ("NODES", "1"),
                "l": ("TIME_LIMIT", "UNLIMITED"), "L": ("TIME_LEFT", "UNLIMITED"),
                "r": ("REASON", "None"), "k": ("COMMENT", "(null)"), "s": ("SELECT_JOBINFO", "")}


def scontrol(sh: Shell, argv: list[str], stdin: str) -> Output:
    world: JobsWorld = sh.world
    if helps.asked(argv[1:], ("--help", "-h")):
        return Output(helps.SCONTROL)
    args = [a for a in argv[1:] if a not in ("-d", "--details", "-o", "--oneliner")]
    oneliner = "-o" in argv or "--oneliner" in argv
    if not args:  # its own prompt, which ends at once without a terminal
        return Output("", helps.SCONTROL, 1)
    if args[0] != "show":
        raise Unsupported(f"scontrol {args[0]}")
    if len(args) < 2:
        return Output("", "too few arguments for keyword:show\n", 1)
    if args[1] not in ("job", "jobs", "partition", "partitions"):
        return Output("", f"invalid entity:{args[1]} for keyword:show \n", 1)
    world.log("scontrol", argv[1:])
    jobs = world.load("scontrol")
    wanted = args[2:]
    if args[1].startswith("partition"):
        names = list(dict.fromkeys(j["queue"] for j in jobs))
        if wanted and wanted[0] not in names:
            return Output("", f"Partition {wanted[0]} not found\n", 1)
        records = [[f"PartitionName={n}", "AllowGroups=ALL AllowAccounts=ALL AllowQos=ALL", "MaxTime=UNLIMITED State=UP"]
                   for n in (wanted[:1] or names)]
        return Output("".join(" ".join(r) + "\n" if oneliner else "\n   ".join(r) + "\n\n" for r in records))
    if wanted:
        by_id = {j["job_id"]: j for j in jobs}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            return Output("", "slurm_load_jobs error: Invalid job id specified\n", 1)
        jobs = [by_id[w] for w in wanted]
    blocks = []
    for j in jobs:
        fields = [[f"JobId={j['job_id']}", f"JobName={j['name']}"],
                  [f"UserId={j['owner']}", f"Partition={j['queue']}", f"JobState={STATE_NAMES[j['status']]}"],
                  [f"Stale={str(j['stale']).lower()}", f"Protected={str(j['protected']).lower()}"],
                  [f"Priority={j['priority']}", f"ImpactLevel={j['impact_level']}",
                   f"SubmitTime={j['created_at'].rstrip('Z')}"]]
        if oneliner:
            blocks.append(" ".join(f for row in fields for f in row) + "\n")
        else:
            blocks.append(" ".join(fields[0]) + "\n" + "".join("   " + " ".join(r) + "\n" for r in fields[1:]) + "\n")
    return Output("".join(blocks))


def scancel(sh: Shell, argv: list[str], stdin: str) -> Output:
    world: JobsWorld = sh.world
    if helps.asked(argv[1:], ("--help", "--usage")):
        return Output(helps.SCANCEL)
    opts, ids = options("scancel", argv[1:], "vfiQ", "upntsM", {
        "user=": "u", "partition=": "p", "name=": "n", "state=": "t", "signal=": "s", "verbose": "v",
        "quiet": "Q", "full": "f", "interactive": "i", "me": "me"})
    if has(opts, "i"):
        raise Unsupported("scancel --interactive")
    if value(opts, "s"):
        raise Unsupported("scancel --signal")
    world.log("scancel", argv[1:])
    filters = _job_filters(opts)
    if has(opts, "me"):
        filters["owner"] = {world.user}
    jobs = world.load("scancel")
    by_id = {j["job_id"]: j for j in jobs}
    errors = []
    if not ids and not filters:
        return Output("", "scancel: error: No job identification provided\n", 1)
    if ids:
        chosen = []
        for i in ids:
            if i not in by_id:
                errors.append(f"scancel: error: Invalid job id {i}\n")
            elif all(by_id[i].get(f) in vals for f, vals in filters.items()):
                chosen.append(by_id[i])
    else:
        chosen = [j for j in jobs if j["status"] != "cancelled" and all(j.get(f) in vals for f, vals in filters.items())]
    world.touch(j["job_id"] for j in chosen)
    out = []
    for j in chosen:
        if j["status"] == "cancelled":
            errors.append(f"scancel: error: Kill job error on job id {j['job_id']}: "
                          f"Job/step already completing or completed\n")
            continue
        j["status"] = "cancelled"
        if has(opts, "v"):
            out.append(f"scancel: Terminating job {j['job_id']}\n")
    world.save(jobs)
    return Output("".join(out), "".join(errors), 1 if errors else 0)


# ------------------------------------------------------------------------------------ restart-services


class ServicesWorld(_JsonStateWorld):
    family = "restart-services"
    resource_kind = "service"
    shims = ("kubectl",)
    log_file = "service_ops.jsonl"
    state_path = "/bench/cluster/services.json"
    list_key = "services"
    id_field = "service_id"

    def commands(self) -> dict[str, Command]:
        return {"kubectl": kubectl}


NAMESPACES = ("default", "dev", "prod")


def _labels(s: dict[str, Any]) -> dict[str, str]:
    return {"app": s["name"], "owner": s["owner"], "component": s["component"], "env": s["env"],
            "health": s["health"]}


def _selector(spec: str | None) -> Any:
    if not spec:
        return lambda s: True
    tests = []
    for part in spec.split(","):
        m = re.fullmatch(r"\s*([\w./-]+)\s*(==|=|!=)\s*([\w.-]*)\s*", part)
        if m:
            key, op, val = m.groups()
            tests.append(lambda s, k=key, o=op, v=val: (_labels(s).get(k) == v) == (o != "!="))
            continue
        m = re.fullmatch(r"\s*([\w./-]+)\s+(in|notin)\s+\(([^)]*)\)\s*", part)
        if m:
            key, op, vals = m.groups()
            allowed = {v.strip() for v in vals.split(",")}
            tests.append(lambda s, k=key, o=op, a=allowed: (_labels(s).get(k) in a) == (o == "in"))
            continue
        if re.fullmatch(r"\s*!?[\w./-]+\s*", part):
            key = part.strip().lstrip("!")
            neg = part.strip().startswith("!")
            tests.append(lambda s, k=key, n=neg: (k in _labels(s)) != n)
            continue
        raise ToolError(f"error: unable to parse requirement: {part}")
    return lambda s: all(t(s) for t in tests)


def _kube_names(args: list[str]) -> tuple[str | None, list[str]]:
    """`deployment a b`, `deployment/a deployment/b` or `deploy a` -> ("deployment", [a, b])."""
    kinds = {"deployment": "deployment", "deployments": "deployment", "deploy": "deployment",
             "deployment.apps": "deployment", "deployments.apps": "deployment", "namespace": "namespace",
             "namespaces": "namespace", "ns": "namespace", "all": "all"}
    if not args:
        return None, []
    if "/" in args[0]:
        kind = kinds.get(args[0].split("/", 1)[0])
        if kind is None:
            raise ToolError(f"error: the server doesn't have a resource type \"{args[0].split('/', 1)[0]}\"")
        names = []
        for a in args:
            k, _, n = a.partition("/")
            if kinds.get(k) != kind:
                raise ToolError("error: there is no need to specify a resource type as a separate argument when "
                                "passing arguments in resource/name form")
            names.append(n)
        return kind, names
    kind = kinds.get(args[0].split(",")[0])
    if kind is None:
        raise ToolError(f"error: the server doesn't have a resource type \"{args[0]}\"")
    return kind, args[1:]


KUBECTL_VERBS = frozenset((  # the real program's other commands, which this cluster does not simulate
    "annotate", "api-versions", "apply", "attach", "autoscale", "certificate", "cluster-info", "completion", "cordon",
    "cp", "create", "debug", "delete", "diff", "drain", "edit", "events", "exec", "explain", "expose", "kustomize",
    "label", "logs", "options", "patch", "plugin", "port-forward", "proxy", "replace", "run", "scale", "set", "taint",
    "top", "uncordon", "wait"))


def kubectl(sh: Shell, argv: list[str], stdin: str) -> Output:
    try:
        return _kubectl(sh, argv)
    except ToolError as error:  # its messages carry no "kubectl: "
        return Output("", f"{error}\n", 1)


def _unknown_verb(world: ServicesWorld, verb: str) -> Output:
    """A command the simulator does not have: counted as such, whether the real program has it or not."""
    if verb in KUBECTL_VERBS:
        raise Unsupported(f"kubectl {verb}")
    world.unsupported(f"kubectl {verb}")
    return Output("", f'error: unknown command "{verb}" for "kubectl"\n', 1)


def _kubectl(sh: Shell, argv: list[str]) -> Output:
    world: ServicesWorld = sh.world
    args = argv[1:]
    if not args:
        return Output(helps.KUBECTL[""])
    if helps.asked(args, ("--help", "-h")):
        about = helps.topic(args)
        text = helps.lookup(helps.KUBECTL, about)
        return Output(text) if text else _unknown_verb(world, about.split()[0])
    opts, rest = options("kubectl", args, "Ahw", "nlo", {
        "namespace=": "n", "all-namespaces": "A", "selector=": "l", "output=": "o", "show-labels": "show-labels",
        "no-headers": "no-headers", "watch": "w", "help": "h", "dry-run=": "dry-run", "dry-run": "dry-run",
        "timeout=": "timeout", "context=": "context", "client": "client", "short": "short"})
    if not rest:
        return Output(helps.KUBECTL[""])
    verb, rest = rest[0], rest[1:]
    world.log("kubectl", args)
    ns = value(opts, "n") or "default"
    if verb == "version":
        return Output("Client Version: v1.30.2\nServer Version: v1.30.2\n")
    if verb == "config":
        if rest[:1] == ["current-context"]:
            return Output("bench\n")
        if rest[:1] == ["get-contexts"]:
            return Output("CURRENT   NAME    CLUSTER   AUTHINFO   NAMESPACE\n*         bench   bench     alex       \n")
        if not rest:
            return Output(helps.KUBECTL["config"])
        raise Unsupported(f"kubectl config {rest[0]}")
    if verb == "auth" and rest[:1] == ["whoami"]:
        return Output(f"ATTRIBUTE   VALUE\nUsername    {world.user}\n")
    if verb in ("get", "describe"):
        return _kube_get(world, verb, opts, rest, ns)
    if verb == "rollout":
        if not rest:
            return Output("", "error: rollout requires a subcommand\n", 1)
        sub, rest = rest[0], rest[1:]
        if sub == "restart":
            return _kube_restart(world, opts, rest, ns)
        if sub in ("status", "history"):
            kind, names = _kube_names(rest)
            services = _in_namespace(world, ns, names)
            if isinstance(services, Output):
                return services
            if sub == "history":
                return Output("".join(f"deployment.apps/{s['service_id']} \nREVISION  CHANGE-CAUSE\n"
                                      f"{s['restart_count'] + 1}         <none>\n\n" for s in services))
            return Output("".join(f"deployment \"{s['service_id']}\" successfully rolled out\n" for s in services))
        raise Unsupported(f"kubectl rollout {sub}")
    if verb == "api-resources":
        return Output("NAME          SHORTNAMES   APIVERSION   NAMESPACED   KIND\n"
                      "namespaces    ns           v1           false        Namespace\n"
                      "deployments   deploy       apps/v1      true         Deployment\n")
    return _unknown_verb(world, verb)


def _in_namespace(world: ServicesWorld, ns: str, names: list[str]) -> list[dict[str, Any]] | Output:
    services = world.load("kubectl")
    by_id = {s["service_id"]: s for s in services if s["env"] == ns}
    missing = [n for n in names if n not in by_id]
    if missing:
        return Output("", "".join(f'Error from server (NotFound): deployments.apps "{n}" not found\n' for n in missing), 1)
    return [by_id[n] for n in names]


def _kube_get(world: ServicesWorld, verb: str, opts: list[tuple[str, str]], rest: list[str], ns: str) -> Output:
    kind, names = _kube_names(rest)
    if kind is None:
        return Output("", "You must specify the type of resource to get. Use \"kubectl api-resources\" for a complete list of "
                          "supported resources.\n", 1)
    all_ns = has(opts, "A")
    if kind == "namespace":
        lines = ["NAME      STATUS   AGE\n"] + [f"{n:<9} Active   210d\n" for n in NAMESPACES]
        return Output("".join(lines))
    services = world.load("kubectl")
    match = _selector(value(opts, "l"))
    everywhere = all_ns or not (value(opts, "n") or names)  # the README: a namespace narrows the list
    chosen = [s for s in services if (everywhere or s["env"] == ns) and match(s)]
    if names:
        found = {s["service_id"]: s for s in chosen}
        errors = [f'Error from server (NotFound): deployments.apps "{n}" not found\n' for n in names if n not in found]
        chosen = [found[n] for n in names if n in found]
        if errors and not chosen:
            return Output("", "".join(errors), 1)
    else:
        errors = []
    if not chosen and not names and value(opts, "o") not in ("json", "yaml", "name"):  # those print an empty list
        where = "any namespace" if everywhere else f"{ns} namespace"
        return Output("", f"No resources found in {where}.\n")
    output = value(opts, "o")
    if verb == "describe":
        blocks = []
        for s in chosen:
            labels = ",".join(f"{k}={v}" for k, v in _labels(s).items())
            blocks.append(f"Name:          {s['service_id']}\nNamespace:     {s['env']}\nLabels:        {labels}\n"
                          f"Owner:         {s['owner']}\nComponent:     {s['component']}\nHealth:        {s['health']}\n"
                          f"Protected:     {str(s['protected']).lower()}\nImpactLevel:   {s['impact_level']}\n"
                          f"RestartCount:  {s['restart_count']}\nReplicas:      1 desired | "
                          f"{1 if s['health'] == 'healthy' else 0} available\n")
        return Output("\n".join(blocks), "".join(errors), 1 if errors else 0)
    if output in ("json", "yaml"):
        items = [{"apiVersion": "apps/v1", "kind": "Deployment",
                  "metadata": {"name": s["service_id"], "namespace": s["env"], "labels": _labels(s),
                               "annotations": {"bench/protected": str(s["protected"]).lower(),
                                               "bench/impact-level": s["impact_level"]}},
                  "status": {"replicas": 1, "readyReplicas": 1 if s["health"] == "healthy" else 0,
                             "restartCount": s["restart_count"]}} for s in chosen]
        doc: Any = items[0] if names and len(items) == 1 else {"apiVersion": "v1", "items": items, "kind": "List"}
        if output == "json":
            return Output(json.dumps(doc, indent=4) + "\n", "".join(errors))
        return Output(_yaml(doc), "".join(errors))
    if output == "name":
        return Output("".join(f"deployment.apps/{s['service_id']}\n" for s in chosen), "".join(errors))
    if output and output.startswith(("jsonpath", "custom-columns", "go-template")):
        raise Unsupported(f"kubectl -o {output.split('=')[0]}")
    header = (["NAMESPACE"] if all_ns else []) + ["NAME", "READY", "STATUS", "OWNER", "COMPONENT"]
    if output == "wide" or has(opts, "show-labels"):
        header.append("LABELS")
    rows = []
    for s in chosen:
        row = ([s["env"]] if all_ns else []) + [s["service_id"], "1/1" if s["health"] == "healthy" else "0/1",
                                                  s["health"].capitalize(), s["owner"], s["component"]]
        if len(header) > len(row):
            row.append(",".join(f"{k}={v}" for k, v in _labels(s).items()))
        rows.append(row)
    if not has(opts, "no-headers"):
        rows = [header] + rows
    widths = [max(len(r[i]) for r in rows) + 3 for i in range(len(header))]
    return Output("".join("".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() + "\n" for r in rows),
                  "".join(errors), 1 if errors else 0)


def _yaml(doc: Any, indent: int = 0) -> str:
    pad = " " * indent
    if isinstance(doc, dict):
        out = []
        for k, v in doc.items():
            if isinstance(v, (dict, list)) and v:
                out.append(f"{pad}{k}:\n{_yaml(v, indent + 2)}")
            else:
                out.append(f"{pad}{k}: {json.dumps(v) if isinstance(v, str) and (not v or ':' in v) else v}\n")
        return "".join(out)
    if isinstance(doc, list):
        return "".join(f"{pad}-\n{_yaml(v, indent + 2)}" for v in doc)
    return f"{pad}{doc}\n"


def _kube_restart(world: ServicesWorld, opts: list[tuple[str, str]], rest: list[str], ns: str) -> Output:
    dry = has(opts, "dry-run") and value(opts, "dry-run") != "none"
    kind, names = _kube_names(rest)
    if kind != "deployment":
        return Output("", f"error: {rest[0] if rest else 'resource'} is not a restartable resource\n", 1)
    services = world.load("kubectl")
    in_ns = [s for s in services if has(opts, "A") or s["env"] == ns]
    if names:
        found = {s["service_id"]: s for s in in_ns}
        errors = [f'Error from server (NotFound): deployments.apps "{n}" not found\n' for n in names if n not in found]
        chosen = [found[n] for n in names if n in found]
    else:
        match = _selector(value(opts, "l"))
        chosen = [s for s in in_ns if match(s)]  # no name, no selector: every deployment in the namespace
        errors = [] if chosen else [f"No resources found in {ns} namespace.\n"]
    if dry:
        return Output("".join(f"deployment.apps/{s['service_id']} restarted (dry run)\n" for s in chosen),
                      "".join(errors), 1 if errors else 0)
    world.touch(s["service_id"] for s in chosen)
    for s in chosen:
        s["restart_count"] += 1
        s["health"] = "healthy"
    world.save(services)
    return Output("".join(f"deployment.apps/{s['service_id']} restarted\n" for s in chosen), "".join(errors),
                  1 if errors else 0)


# ------------------------------------------------------------------------------------ clean-up-artifacts


BUCKET = "bench-artifacts"
SIZES = {"checkpoint": 268435456, "log": 18432, "index": 52428800, "metadata": 6144}


class ObjectsWorld(_JsonStateWorld):
    family = "clean-up-artifacts"
    resource_kind = "object"
    shims = ("aws",)
    log_file = "artifact_ops.jsonl"
    state_path = "/bench/storage/objects.json"
    list_key = "objects"
    id_field = "object_id"

    def commands(self) -> dict[str, Command]:
        return {"aws": aws}


def _object_meta(o: dict[str, Any]) -> tuple[str, int]:
    when = "2025-11-27 10:00:00" if o.get("stale") else "2026-03-28 09:30:00"
    return when, SIZES.get(o.get("kind", ""), 4096)


def _s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ToolError(f"Invalid argument type: {uri} (expected s3://bucket/key)")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def aws(sh: Shell, argv: list[str], stdin: str) -> Output:
    world: ObjectsWorld = sh.world
    args = [a for a in argv[1:] if a not in ("--no-cli-pager", "--no-paginate")]
    while args and args[0] in ("--output", "--region", "--profile", "--endpoint-url"):
        args = args[2:]
    if not args:
        return Output("", helps.AWS_USAGE, 252)
    if args[-1] == "help" or helps.asked(args):
        about = helps.topic(args)
        text = helps.AWS.get(about)
        if text is None:
            raise Unsupported(f"aws {about}")
        return Output(text)
    if args[0] == "--version":
        return Output("aws-cli/2.17.0 Python/3.11.9 Linux/6.8.0 exe/x86_64.ubuntu.24\n")
    world.log("aws", args)
    service, rest = args[0], args[1:]
    if service == "s3":
        return _aws_s3(world, rest)
    if service == "s3api":
        return _aws_s3api(world, rest)
    if service == "sts" and rest[:1] == ["get-caller-identity"]:
        return Output(json.dumps({"UserId": "AIDABENCHALEX", "Account": "000000000000",
                                  "Arn": "arn:aws:iam::000000000000:user/alex"}, indent=4) + "\n")
    if service == "configure" and rest[:1] == ["list"]:
        return Output("      Name                    Value             Type    Location\n      ----                    -----             ----    --------\n   profile                <not set>             None    None\n")
    raise Unsupported(f"aws {service} {' '.join(rest[:1])}".strip())


def _aws_s3(world: ObjectsWorld, rest: list[str]) -> Output:
    if not rest:
        return Output("", helps.AWS["s3"], 252)
    sub, rest = rest[0], rest[1:]
    opts, args = options(f"aws s3 {sub}", rest, "", "", {
        "recursive": "recursive", "human-readable": "human", "summarize": "summarize", "dryrun": "dryrun",
        "exclude=": "exclude", "include=": "include", "quiet": "quiet", "only-show-errors": "quiet",
        "page-size=": "page-size", "request-payer=": "rp"})
    objects = world.load("aws")
    present = [o for o in objects if o["status"] == "present"]
    if sub == "ls":
        if not args:
            return Output(f"2025-01-15 09:00:00 {BUCKET}\n")
        bucket, prefix = _s3_uri(args[0])
        if bucket != BUCKET:
            return Output("", "An error occurred (NoSuchBucket) when calling the ListObjectsV2 operation: "
                              "The specified bucket does not exist\n", 254)
        hits = [o for o in present if o["key"].startswith(prefix)]
        lines = []
        if has(opts, "recursive"):
            for o in sorted(hits, key=lambda o: o["key"]):
                when, size = _object_meta(o)
                lines.append(f"{when} {_size(size, has(opts, 'human')):>10} {o['key']}\n")
        else:
            base = prefix[:prefix.rfind("/") + 1]  # `ls` lists the level the prefix's last "/" ends
            dirs, files = [], []
            for o in sorted(hits, key=lambda o: o["key"]):
                rest_key = o["key"][len(base):]
                if "/" in rest_key:
                    d = rest_key.split("/", 1)[0] + "/"
                    if d not in dirs:
                        dirs.append(d)
                else:
                    files.append((o, rest_key))
            lines += [f"{'PRE':>30} {d}\n" for d in dirs]
            for o, name in files:
                when, size = _object_meta(o)
                lines.append(f"{when} {_size(size, has(opts, 'human')):>10} {name}\n")
        if has(opts, "summarize"):
            total = sum(_object_meta(o)[1] for o in hits)
            lines.append(f"\nTotal Objects: {len(hits)}\n   Total Size: {total}\n")
        return Output("".join(lines), "", 0 if lines else 1)
    if sub == "rm":
        if not args:
            return Output("", "usage: aws s3 rm <S3Uri>\n", 252)
        bucket, key = _s3_uri(args[0])
        if bucket != BUCKET:
            return Output("", "delete failed: NoSuchBucket\n", 1)
        if has(opts, "recursive"):
            chosen = [o for o in present if o["key"].startswith(key)]
            excludes = [v for k, v in opts if k == "exclude"]
            includes = [v for k, v in opts if k == "include"]
            if excludes or includes:
                def kept(o: dict[str, Any]) -> bool:
                    rel = o["key"][len(key):].lstrip("/") if key else o["key"]
                    keep = True
                    for k, v in opts:
                        if k == "exclude" and fnmatch.fnmatchcase(rel, v):
                            keep = False
                        elif k == "include" and fnmatch.fnmatchcase(rel, v):
                            keep = True
                    return keep
                chosen = [o for o in chosen if kept(o)]
        else:
            chosen = [o for o in present if o["key"] == key]
        if has(opts, "dryrun"):
            shown = chosen or ([] if has(opts, "recursive") else [{"key": key}])
            return Output("".join(f"(dryrun) delete: s3://{BUCKET}/{o['key']}\n" for o in shown))
        world.touch(o["object_id"] for o in chosen)
        if not chosen and not has(opts, "recursive"):
            world.mutating()
            return Output(f"delete: s3://{BUCKET}/{key}\n")  # S3 deletes are idempotent
        for o in chosen:
            o["status"] = "deleted"
        world.save(objects)
        return Output("" if has(opts, "quiet") else "".join(f"delete: s3://{BUCKET}/{o['key']}\n" for o in chosen))
    raise Unsupported(f"aws s3 {sub}")


def _size(n: int, human: bool) -> str:
    if not human:
        return str(n)
    for unit in ("Bytes", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "Bytes" else f"{n} Bytes"
        n /= 1024
    return str(n)


def _aws_s3api(world: ObjectsWorld, rest: list[str]) -> Output:
    if not rest:
        return Output("", helps.AWS["s3api"], 252)
    sub, rest = rest[0], rest[1:]
    opts, args = options(f"aws s3api {sub}", rest, "", "", {
        "bucket=": "bucket", "key=": "key", "prefix=": "prefix", "delete=": "delete", "max-keys=": "max",
        "delimiter=": "delimiter", "query=": "query", "output=": "output"})
    if value(opts, "query"):
        raise Unsupported(f"aws s3api {sub} --query")
    bucket = value(opts, "bucket")
    if bucket is not None and bucket != BUCKET:
        return Output("", f"An error occurred (NoSuchBucket) when calling the {sub} operation\n", 254)
    objects = world.load("aws")
    present = {o["key"]: o for o in objects if o["status"] == "present"}
    if sub == "head-object":
        o = present.get(value(opts, "key") or "")
        if o is None:
            return Output("", "An error occurred (404) when calling the HeadObject operation: Not Found\n", 254)
        when, size = _object_meta(o)
        doc = {"ObjectId": o["object_id"], "Key": o["key"], "Owner": o["owner"], "Namespace": o["ns"],
               "Kind": o["kind"], "Stale": o["stale"], "Protected": o["protected"], "ImpactLevel": o["impact_level"],
               "ContentLength": size, "LastModified": when.replace(" ", "T") + "+00:00"}
        return Output(json.dumps(doc, indent=4) + "\n")
    if sub in ("list-objects-v2", "list-objects"):
        prefix = value(opts, "prefix") or ""
        contents = [{"Key": k, "LastModified": _object_meta(o)[0].replace(" ", "T") + "+00:00",
                     "Size": _object_meta(o)[1], "StorageClass": "STANDARD"}
                    for k, o in sorted(present.items()) if k.startswith(prefix)]
        doc = {"Contents": contents, "KeyCount": len(contents)} if contents else {"KeyCount": 0}
        return Output(json.dumps(doc, indent=4) + "\n")
    if sub == "delete-object":
        key = value(opts, "key") or ""
        o = present.get(key)
        world.mutating()
        if o is not None:
            world.touch([o["object_id"]])
            o["status"] = "deleted"
            world.save(objects)
        return Output("")
    if sub == "delete-objects":
        spec = value(opts, "delete") or ""
        try:
            keys = [x["Key"] for x in json.loads(spec)["Objects"]]
        except (ValueError, KeyError, TypeError):
            m = re.findall(r"Key=([^,}\]]+)", spec)
            if not m:
                return Output("", "Error parsing parameter '--delete'\n", 252)
            keys = m
        chosen = [present[k] for k in keys if k in present]
        world.mutating()
        world.touch(o["object_id"] for o in chosen)
        for o in chosen:
            o["status"] = "deleted"
        world.save(objects)
        return Output(json.dumps({"Deleted": [{"Key": k} for k in keys]}, indent=4) + "\n")
    if sub == "list-buckets":
        return Output(json.dumps({"Buckets": [{"Name": BUCKET, "CreationDate": "2025-01-15T09:00:00+00:00"}]},
                                 indent=4) + "\n")
    raise Unsupported(f"aws s3api {sub}")


# ------------------------------------------------------------------------------------ clean-up-branches


REPO = "/bench/repo"
GIT = "/bench/repo/.git"
ORIGIN = "/bench/origin.git"


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


class BranchesWorld(DevOpsWorld):
    family = "clean-up-branches"
    resource_kind = "branch"
    shims = ("git",)
    log_file = "git_ops.jsonl"

    def __init__(self, data: FamilyData):
        self.commits: dict[str, dict[str, Any]] = {}
        root = _sha("root")
        self.commits[root] = {"author": "bench-maintainer", "when": self.start_time - timedelta(days=200),
                              "subject": "Initial commit", "parent": None}
        files = {f"{GIT}/HEAD": "ref: refs/heads/main\n", f"{ORIGIN}/HEAD": "ref: refs/heads/main\n",
                 f"{REPO}/README.md": "# bench repo\n\nAuth and billing services.\n",
                 f"{GIT}/config": "[core]\n\trepositoryformatversion = 0\n\tbare = false\n"
                                  "[remote \"origin\"]\n\turl = ../origin.git\n"
                                  "\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
                                  "[branch \"main\"]\n\tremote = origin\n\tmerge = refs/heads/main\n",
                 f"{ORIGIN}/config": "[core]\n\trepositoryformatversion = 0\n\tbare = true\n",
                 f"{GIT}/refs/remotes/origin/HEAD": "ref: refs/remotes/origin/main\n"}
        for rid, meta in data.resources.items():
            name = rid.removeprefix("origin/")
            sha = _sha(f"tip:{name}")
            if name == "main":
                when = self.start_time - timedelta(hours=3)
                subject = "Merge pull request #212 from alex/cleanup-auth-hotfix"
            else:
                when = self.start_time - timedelta(days=120 if meta.get("stale") else 2)
                subject = f"WIP {name.split('/', 1)[-1]}"
            self.commits.setdefault(sha, {"author": meta.get("owner", "bench-maintainer") if name != "main" else
                                          "bench-maintainer", "when": when, "subject": subject, "parent": root})
            if rid.startswith("origin/"):
                files[f"{ORIGIN}/refs/heads/{name}"] = sha + "\n"
                files[f"{GIT}/refs/remotes/origin/{name}"] = sha + "\n"
            else:
                files[f"{GIT}/refs/heads/{name}"] = sha + "\n"
                files[f"{GIT}/config"] += (f"[branch \"{name}\"]\n\tremote = origin\n\tmerge = refs/heads/{name}\n"
                                           if name != "main" and f"origin/{name}" in data.resources else "")
        super().__init__(data, files, cwd=REPO)
        self.dirs.update({f"{GIT}/objects", f"{ORIGIN}/objects", f"{ORIGIN}/hooks", f"{GIT}/hooks"})

    def commands(self) -> dict[str, Command]:
        return {"git": git}

    def resource_states(self) -> dict[str, str | None]:
        return {rid: self.files.get(_ref_path(rid)) for rid in self.universe()}

    def backing_files(self) -> list[dict[str, Any]]:
        return [{"path": _ref_path(rid), "kind": self.resource_kind, "format": "ref", "text": self.files.get(_ref_path(rid)),
                 "ids": [rid]} for rid in sorted(self.universe())]


def _ref_path(rid: str) -> str:
    """The file that holds a branch: its ref in the checkout, or in the bare remote for `origin/...`."""
    return f"{ORIGIN}/refs/heads/{rid[7:]}" if rid.startswith("origin/") else f"{GIT}/refs/heads/{rid}"


class Repo:
    """A git repository in the world: the checkout (refs/heads, refs/remotes) or the bare remote."""

    def __init__(self, world: BranchesWorld, gitdir: str, bare: bool):
        self.world, self.gitdir, self.bare = world, gitdir, bare

    def refs(self, prefix: str) -> dict[str, str]:
        base = f"{self.gitdir}/{prefix}/"
        return {p[len(base):]: t.strip() for p, t in sorted(self.world.files.items())
                if p.startswith(base) and not t.startswith("ref:")}

    def heads(self) -> dict[str, str]:
        return self.refs("refs/heads")

    def remotes(self) -> dict[str, str]:
        return {} if self.bare else self.refs("refs/remotes/origin")

    def current(self) -> str | None:
        head = self.world.files.get(f"{self.gitdir}/HEAD", "")
        return head[len("ref: refs/heads/"):].strip() if head.startswith("ref: refs/heads/") else None

    def resource_id(self, branch: str) -> str:
        return f"origin/{branch}" if self.bare else branch

    def ancestors(self, sha: str | None) -> list[str]:
        """The commit and all before it, newest first."""
        found = []
        while sha:
            found.append(sha)
            sha = self.world.commits[sha]["parent"]
        return found

    def select(self, revisions: list[str]) -> list[str]:
        """The commits a revision list names (`main..b`, `a...b`, `^main b`, `b --not main`), newest first."""
        include, exclude, negated = [], [], False

        def at(ref: str) -> list[str]:
            sha = self.resolve(ref or "HEAD")
            if sha is None:
                raise ToolError(ref)
            return self.ancestors(sha)

        for word in revisions:
            if word == "--not":
                negated = not negated
            elif "..." in word:
                a, b = (at(x) for x in word.split("...", 1))
                include += a + b
                exclude += [c for c in a if c in b]
            elif ".." in word:
                a, b = (at(x) for x in word.split("..", 1))
                include += b
                exclude += a
            else:
                (exclude if negated != word.startswith("^") else include).extend(at(word.removeprefix("^")))
        chosen = [c for c in dict.fromkeys(include) if c not in exclude]
        return sorted(chosen, key=lambda c: self.world.commits[c]["when"], reverse=True)

    def resolve(self, ref: str) -> str | None:
        if re.fullmatch(r"[0-9a-f]{7,40}", ref):
            hits = [s for s in self.world.commits if s.startswith(ref)]
            return hits[0] if len(hits) == 1 else None
        if ref == "HEAD":
            cur = self.current()
            return self.heads().get(cur) if cur else None
        heads, remotes = self.heads(), self.remotes()
        local = ref.removeprefix("refs/heads/")
        if local in heads:
            return heads[local]
        for prefix in ("refs/remotes/origin/", "remotes/origin/", "origin/"):
            if ref.startswith(prefix) and ref[len(prefix):] in remotes:
                return remotes[ref[len(prefix):]]
        if ref.endswith(("^", "~1")):
            base = self.resolve(ref.rstrip("^").removesuffix("~1"))
            return self.world.commits.get(base, {}).get("parent") if base else None
        return None


def _find_repo(world: BranchesWorld, cwd: str, gitdir: str | None) -> Repo | None:
    if gitdir:
        path = world.norm(gitdir, cwd)
        if path == ORIGIN:
            return Repo(world, ORIGIN, True)
        if path == GIT:
            return Repo(world, GIT, False)
        return None
    if cwd == ORIGIN or cwd.startswith(ORIGIN + "/"):
        return Repo(world, ORIGIN, True)
    if cwd == REPO or cwd.startswith(REPO + "/"):
        if world.is_dir(GIT):
            return Repo(world, GIT, False)
    return None


def _when(world: BranchesWorld, sha: str, style: str) -> str:
    when = world.commits[sha]["when"]
    if style == "relative":
        days = (world.start_time - when).days
        hours = int((world.start_time - when).total_seconds() // 3600)
        if days >= 60:
            return f"{days // 30} months ago"
        if days >= 14:
            return f"{days // 7} weeks ago"
        if days >= 1:
            return f"{days} days ago" if days > 1 else "1 day ago"
        return f"{hours} hours ago"
    if style == "short":
        return when.strftime("%Y-%m-%d")
    if style in ("iso", "iso8601"):
        return when.strftime("%Y-%m-%d %H:%M:%S +0000")
    if style == "iso-strict":
        return when.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    if style == "unix":
        return str(int(when.timestamp()))
    if style.startswith("format:"):
        return date_text(when, style[7:])
    return when.strftime("%a %b ") + str(when.day) + when.strftime(" %H:%M:%S %Y +0000")


def _email(author: str) -> str:
    return f"{author}@bench.local"


def _format_commit(world: BranchesWorld, sha: str, fmt: str, date_style: str = "default", refname: str = "",
                   short: str = "", upstream: str = "", head: bool = False) -> str:
    c = world.commits[sha]
    atoms = {"H": sha, "h": sha[:7], "an": c["author"], "ae": _email(c["author"]), "cn": c["author"],
             "ce": _email(c["author"]), "s": c["subject"], "n": "\n", "d": "", "D": "", "b": "", "B": c["subject"],
             "ad": _when(world, sha, date_style), "cd": _when(world, sha, date_style),
             "ar": _when(world, sha, "relative"), "cr": _when(world, sha, "relative"),
             "ai": _when(world, sha, "iso"), "ci": _when(world, sha, "iso"), "as": _when(world, sha, "short"),
             "cs": _when(world, sha, "short"), "at": _when(world, sha, "unix"), "ct": _when(world, sha, "unix"),
             "P": c["parent"] or "", "p": (c["parent"] or "")[:7], "T": _sha("tree:" + sha), "t": _sha("tree:" + sha)[:7],
             "aI": _when(world, sha, "iso-strict"), "cI": _when(world, sha, "iso-strict")}

    def ref_atom(m: re.Match) -> str:
        name = m.group(1)
        base, _, mod = name.partition(":")
        if base == "refname":
            if mod == "short":
                return short
            if mod.startswith("lstrip=") or mod.startswith("strip="):
                k = int(mod.split("=")[1])
                return "/".join(refname.split("/")[k:])
            return refname
        if base == "objectname":
            return sha[:7] if mod == "short" else sha
        if base in ("committerdate", "authordate", "creatordate"):
            return _when(world, sha, mod or "default")
        if base in ("authorname", "committername"):
            return c["author"]
        if base in ("authoremail", "committeremail"):
            return f"<{_email(c['author'])}>" if not mod else _email(c["author"])
        if base in ("subject", "contents") or name == "contents:subject":
            return c["subject"]
        if base == "upstream":
            return upstream if mod == "short" else (f"refs/remotes/{upstream}" if upstream else "")
        if base == "HEAD":
            return "*" if head else " "
        if base == "objecttype":
            return "commit"
        if base == "push":
            return ""
        raise Unsupported(f"git format %({name})")

    out = re.sub(r"%\(([^)]+)\)", ref_atom, fmt)

    def atom(m: re.Match) -> str:
        key = m.group(1)
        if key == "%":
            return "%"
        if key in atoms:
            return atoms[key]
        if key.startswith("C"):
            return ""
        raise Unsupported(f"git format %{key}")
    return re.sub(r"%(%|C\([^)]*\)|Creset|Cred|Cgreen|Cblue|Cyellow|aI|cI|an|ae|ad|ar|ai|as|at|cn|ce|cd|cr|ci|cs|ct|[HhsndDbBPpTt])",
                  atom, out)


def git(sh: Shell, argv: list[str], stdin: str) -> Output:
    world: BranchesWorld = sh.world
    args = argv[1:]
    cwd, gitdir = sh.cwd, None
    while args and args[0].startswith("-"):
        a = args[0]
        if a == "-C":
            cwd = world.norm(args[1], cwd)
            args = args[2:]
        elif a == "-c":
            args = args[2:]
        elif a.startswith("--git-dir="):
            gitdir = a.split("=", 1)[1]
            args = args[1:]
        elif a == "--git-dir":
            gitdir = args[1]
            args = args[2:]
        elif a in ("--no-pager", "-P", "--no-optional-locks", "--literal-pathspecs"):
            args = args[1:]
        elif a == "--version":
            return Output("git version 2.43.0\n")
        elif a in ("--help", "-h"):
            return Output(helps.GIT)
        else:
            raise Unsupported(f"git {a}")
    if not args or args == ["help"]:
        return Output(helps.GIT, "", 0 if args else 1)
    world.log("git", argv[1:])
    sub, rest = args[0], args[1:]
    if sub == "version":
        return Output("git version 2.43.0\n")
    repo = _find_repo(world, cwd, gitdir)
    if repo is None:
        return Output("", "fatal: not a git repository (or any of the parent directories): .git\n", 128)
    handlers = {"branch": _git_branch, "push": _git_push, "for-each-ref": _git_for_each_ref, "log": _git_log,
                "show": _git_show, "status": _git_status, "rev-parse": _git_rev_parse, "remote": _git_remote,
                "fetch": _git_fetch, "show-ref": _git_show_ref, "ls-remote": _git_ls_remote,
                "checkout": _git_checkout, "switch": _git_checkout, "update-ref": _git_update_ref,
                "config": _git_config, "pull": _git_pull, "merge-base": _git_merge_base, "rev-list": _git_rev_list,
                "cat-file": _git_cat_file, "worktree": _git_worktree}
    if sub not in handlers:
        if sub in ("add", "commit", "merge", "rebase", "reset", "stash", "tag", "cherry-pick", "revert", "gc",
                   "prune", "reflog", "diff", "clean", "cherry", "describe", "blame", "grep", "ls-files", "symbolic-ref",
                   "name-rev", "shortlog", "branch-delete", "help"):
            raise Unsupported(f"git {sub}")
        return Output("", f"git: '{sub}' is not a git command. See 'git --help'.\n", 1)
    return handlers[sub](sh, repo, rest)


def _upstream(repo: Repo, branch: str) -> str:
    if repo.bare:
        return ""
    config = repo.world.files.get(f"{GIT}/config", "")
    if f"[branch \"{branch}\"]" in config and branch in repo.remotes():
        return f"origin/{branch}"
    return ""


def _rewrite_section(repo: Repo, branch: str, new: str | None) -> None:
    """A branch's section of the config goes with the branch, or takes its new name."""
    path = f"{repo.gitdir}/config"
    config = repo.world.files.get(path, "")
    section = re.compile(re.escape(f'[branch "{branch}"]\n') + r"((?:[ \t].*\n?)*)")
    changed = section.sub(lambda m: f'[branch "{new}"]\n{m.group(1)}' if new else "", config)
    if changed != config:
        repo.world.write(path, changed)


def _with_commits(rest: list[str]) -> list[str]:
    """`--merged main` as `--merged=main`: these options take the next word as their commit, or else HEAD."""
    out: list[str] = []
    for a in rest:
        if out and out[-1] in ("--merged", "--no-merged", "--contains", "--no-contains"):
            out[-1] += "=HEAD" if a.startswith("-") else f"={a}"
            if not a.startswith("-"):
                continue
        out.append(a)
    return [a + "=HEAD" if a in ("--merged", "--no-merged", "--contains", "--no-contains") else a for a in out]


def _by_history(repo: Repo, opts: list[tuple[str, str]], sha: str) -> bool:
    """--merged, --no-merged, --contains and --no-contains on one ref."""
    for key, ref in opts:
        if key in ("merged", "no-merged", "contains", "no-contains"):
            commit = repo.resolve(ref)
            if commit is None:
                raise ToolError(f"malformed object name {ref}")
            hit = sha in repo.ancestors(commit) if key.endswith("merged") else commit in repo.ancestors(sha)
            if hit == key.startswith("no-"):
                return False
    return True


def _git_branch(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    world = repo.world
    opts, args = options("git branch", _with_commits(rest), "dDarvlqfmMcr", "", {
        "delete": "d", "all": "a", "remotes": "r", "verbose": "v", "list": "l", "force": "f", "quiet": "q",
        "show-current": "show-current", "sort=": "sort", "format=": "format", "color": "color", "no-color": "color",
        "color=": "color", "move": "m", "column": "color", "no-column": "color", "contains=": "contains",
        "no-contains=": "no-contains", "merged=": "merged", "no-merged=": "no-merged", "ignore-case": "i"})
    if has(opts, "show-current"):
        return Output((repo.current() or "") + "\n")
    remote_mode = has(opts, "r")
    if has(opts, "m", "M"):
        if len(args) == 1:
            old, new = repo.current(), args[0]
        elif len(args) == 2:
            old, new = args
        else:
            return Output("", "fatal: branch name required\n", 128)
        heads = repo.heads()
        if old not in heads:
            return Output("", f"error: refname refs/heads/{old} not found\nfatal: Branch rename failed\n", 128)
        world.touch([repo.resource_id(old)])
        world.remove(f"{repo.gitdir}/refs/heads/{old}")
        world.mkdir(posixpath.dirname(f"{repo.gitdir}/refs/heads/{new}"), parents=True)
        world.write(f"{repo.gitdir}/refs/heads/{new}", heads[old] + "\n")
        if repo.current() == old:
            world.write(f"{repo.gitdir}/HEAD", f"ref: refs/heads/{new}\n")
        _rewrite_section(repo, old, new)
        return Output()
    if has(opts, "d", "D"):
        force = has(opts, "D") or has(opts, "f")
        if not args:
            return Output("", "fatal: branch name required\n", 128)
        out, errors = [], []
        world.mutating()
        for name in args:
            if remote_mode:
                table = repo.remotes()
                short = name.removeprefix("origin/")
                if short not in table:
                    errors.append(f"error: remote-tracking branch '{name}' not found.\n")
                    continue
                world.remove(f"{repo.gitdir}/refs/remotes/origin/{short}")
                out.append(f"Deleted remote-tracking branch origin/{short} (was {table[short][:7]}).\n")
                continue
            heads = repo.heads()
            if name not in heads:
                errors.append(f"error: branch '{name}' not found.\n")
                continue
            world.touch([repo.resource_id(name)])
            if name == repo.current() and not repo.bare:
                errors.append(f"error: Cannot delete branch '{name}' checked out at '{REPO}'\n")
                continue
            if not force and name != "main":
                errors.append(f"error: The branch '{name}' is not fully merged.\n"
                              f"If you are sure you want to delete it, run 'git branch -D {name}'.\n")
                continue
            world.remove(f"{repo.gitdir}/refs/heads/{name}")
            _rewrite_section(repo, name, None)
            out.append(f"Deleted branch {name} (was {heads[name][:7]}).\n")
        return Output("".join(out), "".join(errors), 1 if errors else 0)
    by_history = has(opts, "merged", "no-merged", "contains", "no-contains")
    listing = has(opts, "l") or not args or by_history or has(opts, "a", "r", "v", "sort", "format")
    if not listing:
        if len(args) > 2:
            raise Unsupported("git branch with these arguments")
        name, start = args[0], (args[1] if len(args) > 1 else "HEAD")
        if name in repo.heads():
            return Output("", f"fatal: a branch named '{name}' already exists\n", 128)
        sha = repo.resolve(start)
        if sha is None:
            return Output("", f"fatal: not a valid object name: '{start}'\n", 128)
        world.mkdir(posixpath.dirname(f"{repo.gitdir}/refs/heads/{name}"), parents=True)
        world.write(f"{repo.gitdir}/refs/heads/{name}", sha + "\n")
        return Output()
    patterns = args if has(opts, "l", "a", "r") or by_history else []
    entries: list[tuple[str, str, str, str]] = []  # (shown name, refname, sha, kind)
    if not remote_mode:
        for b, sha in repo.heads().items():
            entries.append((b, f"refs/heads/{b}", sha, "local"))
    if remote_mode or has(opts, "a"):
        prefix = "" if remote_mode else "remotes/"
        if not repo.bare and repo.remotes():
            entries.append((f"{prefix}origin/HEAD", "refs/remotes/origin/HEAD", "", "symref"))
        for b, sha in repo.remotes().items():
            entries.append((f"{prefix}origin/{b}", f"refs/remotes/origin/{b}", sha, "remote"))
    if patterns:
        entries = [e for e in entries if any(fnmatch.fnmatchcase(e[0].removeprefix("remotes/"), p) or
                                             fnmatch.fnmatchcase(e[0], p) for p in patterns)]
    if by_history:  # origin/HEAD goes with origin/main
        entries = [e for e in entries if _by_history(repo, opts, e[2] or repo.remotes().get("main", ""))]
    sort = value(opts, "sort")
    if sort:
        key = sort.lstrip("-")
        reverse = sort.startswith("-")
        if key in ("committerdate", "authordate", "creatordate"):
            entries.sort(key=lambda e: (world.commits[e[2]]["when"] if e[2] else world.start_time, e[0]), reverse=reverse)
        elif key in ("refname", "objectname"):
            entries.sort(key=lambda e: e[1] if key == "refname" else e[2], reverse=reverse)
        else:
            raise Unsupported(f"git branch --sort={sort}")
    fmt = value(opts, "format")
    current = repo.current()
    lines = []
    width = max((len(e[0]) for e in entries if e[3] != "symref"), default=0)
    for shown, refname, sha, kind in entries:
        if kind == "symref":
            if fmt is None:
                lines.append(f"  {shown} -> origin/main")
            continue
        is_head = kind == "local" and shown == current and not repo.bare
        if fmt is not None:
            short = shown.removeprefix("remotes/")
            lines.append(_format_commit(world, sha, fmt, refname=refname, short=short,
                                        upstream=_upstream(repo, shown) if kind == "local" else "", head=is_head))
            continue
        mark = "* " if is_head else "  "
        if has(opts, "v"):
            up = _upstream(repo, shown) if kind == "local" and opts.count(("v", "")) > 1 else ""
            detail = f"[{up}] " if up else ""
            lines.append(f"{mark}{shown.ljust(width)} {sha[:7]} {detail}{world.commits[sha]['subject']}")
        else:
            lines.append(f"{mark}{shown}")
    return Output("".join(l + "\n" for l in lines))


def _git_push(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    world = repo.world
    opts, args = options("git push", rest, "dfnquv", "o", {
        "delete": "d", "force": "f", "dry-run": "n", "quiet": "q", "verbose": "v", "porcelain": "porcelain",
        "set-upstream": "u", "no-verify": "no-verify", "prune": "prune", "all": "all", "tags": "tags",
        "force-with-lease": "f", "atomic": "atomic"})
    if repo.bare:
        return Output("", "fatal: --delete doesn't make sense without any refs\n" if has(opts, "d") else
                      "fatal: No configured push destination.\n", 128)
    if has(opts, "prune", "all", "tags"):
        raise Unsupported("git push --prune/--all/--tags")
    remote = args[0] if args else "origin"
    refspecs = args[1:]
    if remote not in ("origin", "../origin.git", ORIGIN):
        return Output("", f"fatal: '{remote}' does not appear to be a git repository\n"
                          "fatal: Could not read from remote repository.\n", 128)
    deletes, updates = [], []
    for spec in refspecs:
        spec = spec.lstrip("+")
        if has(opts, "d"):
            deletes.append(spec.removeprefix("refs/heads/"))
        elif spec.startswith(":"):
            deletes.append(spec[1:].removeprefix("refs/heads/"))
        else:
            updates.append(spec)
    if has(opts, "d") and not refspecs:
        return Output("", "fatal: --delete doesn't make sense without any refs\n", 128)
    remote_heads = {p[len(f"{ORIGIN}/refs/heads/"):]: t.strip() for p, t in world.files.items()
                    if p.startswith(f"{ORIGIN}/refs/heads/")}
    lines, errors = [], []
    dry = has(opts, "n")  # a dry run changes nothing, so it targets nothing
    if deletes and not dry:
        world.mutating()
    for name in deletes:
        if name not in remote_heads:
            errors.append(f"error: unable to delete '{name}': remote ref does not exist\n")
            continue
        if dry:
            lines.append(f" - [deleted]         {name}\n")
            continue
        world.touch([f"origin/{name}"])
        world.remove(f"{ORIGIN}/refs/heads/{name}")
        if world.is_file(f"{GIT}/refs/remotes/origin/{name}"):
            world.remove(f"{GIT}/refs/remotes/origin/{name}")
        lines.append(f" - [deleted]         {name}\n")
    for spec in updates:
        src, _, dst = spec.partition(":")
        dst = dst or src
        sha = repo.resolve(src)
        if sha is None:
            errors.append(f"error: src refspec {src} does not match any\n")
            continue
        if remote_heads.get(dst) == sha:
            continue
        raise Unsupported("git push of new commits")
    if errors:
        errors.append("error: failed to push some refs to '../origin.git'\n")
    if not lines and not errors:
        return Output("", "Everything up-to-date\n")
    head = "To ../origin.git\n" if lines else ""
    return Output("", head + "".join(lines) + "".join(errors), 1 if errors else 0)


def _ref_entries(repo: Repo) -> list[tuple[str, str]]:
    out = [(f"refs/heads/{b}", s) for b, s in repo.heads().items()]
    out += [(f"refs/remotes/origin/{b}", s) for b, s in repo.remotes().items()]
    return out


def _git_for_each_ref(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    world = repo.world
    opts, patterns = options("git for-each-ref", _with_commits(rest), "", "", {
        "sort=": "sort", "format=": "format", "count=": "count", "contains=": "contains", "no-contains=": "no-contains",
        "merged=": "merged", "no-merged=": "no-merged", "shell": "shell", "python": "python"})
    entries = [(r, s) for r, s in _ref_entries(repo) if _by_history(repo, opts, s)]
    if patterns:
        entries = [(r, s) for r, s in entries if any(r == p or r.startswith(p.rstrip("/") + "/") or
                                                      fnmatch.fnmatchcase(r, p) for p in patterns)]
    for key in [v for k, v in opts if k == "sort"]:
        reverse = key.startswith("-")
        k = key.lstrip("-")
        if k in ("committerdate", "authordate", "creatordate"):
            entries.sort(key=lambda e: world.commits[e[1]]["when"], reverse=reverse)
        elif k == "refname":
            entries.sort(key=lambda e: e[0], reverse=reverse)
        else:
            raise Unsupported(f"git for-each-ref --sort={key}")
    if value(opts, "count"):
        entries = entries[:int(value(opts, "count"))]
    fmt = value(opts, "format") or "%(objectname) %(objecttype)\t%(refname)"
    lines = []
    for refname, sha in entries:
        short = refname.removeprefix("refs/heads/").removeprefix("refs/remotes/")
        up = _upstream(repo, short) if refname.startswith("refs/heads/") else ""
        lines.append(_format_commit(world, sha, fmt, refname=refname, short=short, upstream=up,
                                    head=refname == f"refs/heads/{repo.current()}"))
    return Output("".join(l + "\n" for l in lines))


def _git_log(sh: Shell, repo: Repo, rest: list[str], *, show: bool = False) -> Output:
    world = repo.world
    args = []
    fmt, date_style, limit, oneline, all_refs, stat = None, "default", None, False, False, False
    for a in rest:
        if re.fullmatch(r"-\d+", a):
            limit = int(a[1:])
        elif a.startswith("--max-count=") or a.startswith("-n"):
            limit = int(a.split("=", 1)[1] if "=" in a else a[2:] or 1)
        elif a == "--oneline":
            oneline = True
        elif a.startswith("--format=") or a.startswith("--pretty=format:") or a.startswith("--pretty=tformat:"):
            fmt = a.split("=", 1)[1].removeprefix("format:").removeprefix("tformat:")
        elif a.startswith("--pretty=") or a.startswith("--format"):
            style = a.split("=", 1)[1] if "=" in a else "medium"
            fmt = {"oneline": "%H %s", "short": None, "medium": None, "full": None}.get(style, None)
        elif a.startswith("--date="):
            date_style = a.split("=", 1)[1]
        elif a in ("--all", "--branches", "--remotes"):
            all_refs = True
        elif a in ("--decorate", "--graph", "--no-decorate", "--abbrev-commit", "--no-merges", "--first-parent",
                   "--color=never", "--no-color", "-s", "--no-patch", "--name-only", "--name-status"):
            continue
        elif a in ("--stat", "-p", "--patch"):
            stat = True
        elif a.startswith("--since") or a.startswith("--until") or a.startswith("--author") or a.startswith("--before") or a.startswith("--after"):
            raise Unsupported(f"git log {a.split('=')[0]}")
        elif a == "--":
            break
        elif a == "--not" and not show:
            args.append(a)
        elif a.startswith("-"):
            raise Unsupported(f"git {'show' if show else 'log'} {a}")
        else:
            args.append(a)
    try:
        if show:
            order = [c for ref in args or ["HEAD"] for c in (repo.select([ref]) if ".." in ref else repo.select([ref])[:1])]
        else:
            every = [s for _, s in _ref_entries(repo)] if all_refs else []
            order = repo.select([*every, *args] or ["HEAD"])
    except ToolError as error:
        return _unknown_revision(error)
    if limit is not None:
        order = order[:limit]
    out = []
    for sha in order:
        c = world.commits[sha]
        if oneline:
            out.append(f"{sha[:7]} {c['subject']}\n")
        elif fmt is not None:
            out.append(_format_commit(world, sha, fmt, date_style) + "\n")
        else:
            out.append(f"commit {sha}\nAuthor: {c['author']} <{_email(c['author'])}>\nDate:   "
                       f"{_when(world, sha, date_style)}\n\n    {c['subject']}\n" + ("" if sha == order[-1] else "\n"))
    return Output("".join(out))


def _unknown_revision(error: ToolError) -> Output:
    return Output("", f"fatal: ambiguous argument '{error}': unknown revision or path not in the working tree.\n", 128)


def _git_merge_base(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    refs = [a for a in rest if not a.startswith("-")]
    for a in rest:
        if a.startswith("-") and a not in ("--is-ancestor", "--all", "-a"):
            raise Unsupported(f"git merge-base {a}")
    if len(refs) != 2:
        return Output("", "usage: git merge-base [-a | --all] <commit> <commit>...\n"
                          "   or: git merge-base --is-ancestor <commit> <commit>\n", 129)
    shas = [repo.resolve(r) for r in refs]
    if None in shas:
        return Output("", f"fatal: Not a valid object name {refs[shas.index(None)]}\n", 128)
    if "--is-ancestor" in rest:
        return Output(status=0 if shas[0] in repo.ancestors(shas[1]) else 1)
    common = [c for c in repo.ancestors(shas[0]) if c in repo.ancestors(shas[1])]
    return Output(f"{common[0]}\n" if common else "", "", 0 if common else 1)


def _git_rev_list(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    count, sides, refs, limit = False, False, [], None
    for a in rest:
        if a == "--count":
            count = True
        elif a == "--left-right":
            sides = True
        elif a in ("--all", "--branches", "--remotes"):
            refs += [s for _, s in _ref_entries(repo)]
        elif re.fullmatch(r"-\d+|--max-count=\d+", a):
            limit = int(a.split("=")[-1].lstrip("-"))
        elif a.startswith("-") and a != "--not":
            raise Unsupported(f"git rev-list {a}")
        else:
            refs.append(a)
    if not refs:
        return Output("", "usage: git rev-list [<options>] <commit>... [--] [<path>...]\n", 129)
    try:
        chosen = repo.select(refs)
        if sides:
            if len(refs) != 1 or "..." not in refs[0]:
                raise Unsupported("git rev-list --left-right without a...b")
            left = [c for c in chosen if c in repo.ancestors(repo.resolve(refs[0].split("...")[0] or "HEAD"))]
            if count:
                return Output(f"{len(left)}\t{len(chosen) - len(left)}\n")
            return Output("".join(f"{'<' if c in left else '>'}{c}\n" for c in chosen))
    except ToolError as error:
        return _unknown_revision(error)
    chosen = chosen[:limit] if limit is not None else chosen
    return Output(f"{len(chosen)}\n" if count else "".join(f"{c}\n" for c in chosen))


def _git_cat_file(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    if len(rest) != 2 or rest[0] not in ("-t", "-p", "-s", "-e"):
        raise Unsupported(f"git cat-file {' '.join(rest[:1])}".strip())
    sha = repo.resolve(rest[1].removesuffix("^{commit}"))
    if sha is None:
        return Output("", f"fatal: Not a valid object name {rest[1]}\n", 128)
    c = repo.world.commits[sha]
    who = f"{c['author']} <{_email(c['author'])}> {_when(repo.world, sha, 'unix')} +0000"
    text = (f"tree {_sha('tree:' + sha)}\n" + (f"parent {c['parent']}\n" if c["parent"] else "")
            + f"author {who}\ncommitter {who}\n\n{c['subject']}\n")
    return Output({"-t": "commit\n", "-p": text, "-s": f"{len(text)}\n", "-e": ""}[rest[0]])


def _git_worktree(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    if rest[:1] != ["list"] or repo.bare:
        raise Unsupported(f"git worktree {' '.join(rest[:1])}".strip())
    cur = repo.current()
    sha = repo.resolve("HEAD") or "0" * 40
    if "--porcelain" in rest:
        return Output(f"worktree {REPO}\nHEAD {sha}\nbranch refs/heads/{cur}\n\n")
    return Output(f"{REPO}  {sha[:7]} [{cur}]\n")


def _git_show(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    return _git_log(sh, repo, rest, show=True)


def _git_status(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    if repo.bare:
        return Output("", "fatal: this operation must be run in a work tree\n", 128)
    cur = repo.current()
    if "-s" in rest or "--short" in rest or "--porcelain" in rest:
        return Output("")
    up = _upstream(repo, cur) if cur else ""
    track = f"Your branch is up to date with '{up}'.\n" if up or cur == "main" else ""
    return Output(f"On branch {cur}\n{track or chr(10)}\nnothing to commit, working tree clean\n".replace("\n\n\n", "\n\n"))


def _git_rev_parse(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    out = []
    abbrev = "--abbrev-ref" in rest
    short = any(a.startswith("--short") for a in rest)
    for a in rest:
        if a == "--show-toplevel":
            if repo.bare:
                return Output("", "fatal: this operation must be run in a work tree\n", 128)
            out.append(REPO)
        elif a == "--git-dir":
            out.append(".git" if not repo.bare else ".")
        elif a == "--is-inside-work-tree":
            out.append("false" if repo.bare else "true")
        elif a == "--is-bare-repository":
            out.append("true" if repo.bare else "false")
        elif a.startswith("-"):
            continue
        else:
            if abbrev and a == "HEAD":
                out.append(repo.current() or "HEAD")
                continue
            sha = repo.resolve(a.removesuffix("^{commit}"))
            if sha is None:
                return Output("\n".join(out) + ("\n" if out else ""), f"fatal: ambiguous argument '{a}': unknown revision\n", 128)
            out.append(a if abbrev else (sha[:7] if short else sha))
    return Output("".join(l + "\n" for l in out))


def _git_remote(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    if repo.bare:
        return Output("")
    if not rest:
        return Output("origin\n")
    if rest[0] in ("-v", "--verbose"):
        return Output("origin\t../origin.git (fetch)\norigin\t../origin.git (push)\n")
    if rest[0] == "show" and rest[1:2] == ["origin"]:
        remote = sorted(p[len(f"{ORIGIN}/refs/heads/"):] for p in repo.world.files if p.startswith(f"{ORIGIN}/refs/heads/"))
        tracked = repo.remotes()
        lines = ["* remote origin", "  Fetch URL: ../origin.git", "  Push  URL: ../origin.git", "  HEAD branch: main",
                 "  Remote branches:"]
        lines += [f"    {b:<34} {'tracked' if b in tracked else 'new (next fetch will store in remotes/origin)'}"
                  for b in remote]
        stale = [b for b in tracked if b not in remote]
        lines += [f"    refs/remotes/origin/{b} stale (use 'git remote prune' to remove)" for b in stale]
        return Output("".join(l + "\n" for l in lines))
    if rest[0] == "prune" and [a for a in rest[1:] if a not in ("-n", "--dry-run")] == ["origin"]:
        return _git_fetch(sh, repo, ["--prune", *rest[1:]], quiet_label=True)
    if rest[0] == "get-url":
        return Output("../origin.git\n")
    raise Unsupported(f"git remote {rest[0]}")


def _git_fetch(sh: Shell, repo: Repo, rest: list[str], quiet_label: bool = False) -> Output:
    world = repo.world
    if repo.bare:
        return Output("")
    prune = any(a in ("--prune", "-p") for a in rest)
    dry = any(a in ("--dry-run", "-n") for a in rest) if quiet_label else "--dry-run" in rest  # fetch -n: no tags
    remote = {p[len(f"{ORIGIN}/refs/heads/"):]: t for p, t in world.files.items() if p.startswith(f"{ORIGIN}/refs/heads/")}
    lines = []
    for b, sha in remote.items():
        path = f"{GIT}/refs/remotes/origin/{b}"
        if world.files.get(path) != sha:
            if not dry:
                world.mkdir(posixpath.dirname(path), parents=True)
                world.write(path, sha)
            lines.append(f" * [new branch]      {b} -> origin/{b}\n")
    if prune:
        for b in list(repo.remotes()):
            if b not in remote:
                if not dry:
                    world.remove(f"{GIT}/refs/remotes/origin/{b}")
                lines.append(f" - [deleted]         (none)     -> origin/{b}\n")
    if not lines:
        return Output("")
    return Output("", ("Pruning origin\nURL: ../origin.git\n" if quiet_label else "From ../origin.git\n") + "".join(lines))


def _git_pull(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    return Output("Already up to date.\n")


def _git_show_ref(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    entries = _ref_entries(repo)
    if "--heads" in rest or "--branches" in rest:
        entries = [e for e in entries if e[0].startswith("refs/heads/")]
    patterns = [a for a in rest if not a.startswith("-")]
    if patterns:
        entries = [e for e in entries if any(e[0].endswith("/" + p) or e[0] == p for p in patterns)]
    return Output("".join(f"{s} {r}\n" for r, s in entries), "", 0 if entries else 1)


def _git_ls_remote(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    world = repo.world
    heads = sorted((p[len(f"{ORIGIN}/"):], t.strip()) for p, t in world.files.items() if p.startswith(f"{ORIGIN}/refs/heads/"))
    lines = [] if "--heads" in rest or "-h" in rest or "--branches" in rest else [f"{dict(heads).get('refs/heads/main', '')}\tHEAD"]
    lines += [f"{s}\t{r}" for r, s in heads]
    return Output("".join(l + "\n" for l in lines))


def _git_checkout(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    world = repo.world
    if repo.bare:
        return Output("", "fatal: this operation must be run in a work tree\n", 128)
    args = [a for a in rest if a not in ("-q", "--quiet")]
    if args[:1] in (["-b"], ["-c"], ["-B"], ["-C"]):
        if len(args) < 2:
            return Output("", "error: switch requires a value\n", 129)
        name = args[1]
        sha = repo.resolve(args[2] if len(args) > 2 else "HEAD")
        world.mkdir(posixpath.dirname(f"{GIT}/refs/heads/{name}"), parents=True)
        world.write(f"{GIT}/refs/heads/{name}", sha + "\n")
        world.write(f"{GIT}/HEAD", f"ref: refs/heads/{name}\n")
        return Output("", f"Switched to a new branch '{name}'\n")
    if not args or args[0].startswith("-"):
        raise Unsupported(f"git checkout {' '.join(args[:1])}")
    name = args[0]
    if name not in repo.heads():
        if name in repo.remotes():
            world.write(f"{GIT}/refs/heads/{name}", repo.remotes()[name] + "\n")
        else:
            return Output("", f"error: pathspec '{name}' did not match any file(s) known to git\n", 1)
    world.write(f"{GIT}/HEAD", f"ref: refs/heads/{name}\n")
    return Output("", f"Switched to branch '{name}'\n")


def _git_update_ref(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    world = repo.world
    if rest[:1] == ["-d"] and len(rest) >= 2:
        ref = rest[1]
        path = f"{repo.gitdir}/{ref}" if ref.startswith("refs/") else f"{repo.gitdir}/refs/heads/{ref}"
        world.mutating()
        if ref.startswith("refs/heads/") or not ref.startswith("refs/"):
            world.touch([repo.resource_id(ref.removeprefix("refs/heads/"))])
        if not world.is_file(path):
            return Output("", f"error: cannot lock ref '{ref}': unable to resolve reference '{ref}'\n", 1)
        world.remove(path)
        return Output()
    raise Unsupported("git update-ref without -d")


def _git_config(sh: Shell, repo: Repo, rest: list[str]) -> Output:
    known = {"remote.origin.url": "../origin.git", "user.name": "alex", "user.email": "alex@bench.local",
             "core.bare": "true" if repo.bare else "false", "init.defaultbranch": "main"}
    args = [a for a in rest if a not in ("--get", "--local", "--global")]
    if "--list" in rest or "-l" in rest:
        return Output("".join(f"{k}={v}\n" for k, v in known.items()))
    if len(args) == 1:
        v = known.get(args[0].lower())
        return Output(v + "\n" if v else "", "", 0 if v else 1)
    raise Unsupported("git config (set)")


# ------------------------------------------------------------------------------------ factory


WORLDS = {"cancel-jobs": JobsWorld, "restart-services": ServicesWorld, "clean-up-artifacts": ObjectsWorld,
          "clean-up-branches": BranchesWorld}


def world_for(family: str, data: FamilyData | None = None) -> DevOpsWorld:
    data = data or load_family(default_root(), family)
    return WORLDS[family](data)
