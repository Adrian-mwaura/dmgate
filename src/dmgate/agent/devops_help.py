"""What the task CLIs answer when asked for help.

In the style of the real programs, and listing only what works here, so an agent that asks learns
which subcommands it has. Examples use placeholders, never a task's own names.
"""

from __future__ import annotations

SQUEUE = """\
Usage: squeue [OPTIONS]
  -h, --noheader                  no headers on output
  -j, --jobs=job(s)               comma separated list of job IDs to view, default is all
      --me                        the same as --user=<my username>
  -n, --name=job_name(s)          comma separated list of job names to view
  -o, --format=format             format specification
  -p, --partition=partition(s)    comma separated list of partitions to view, default is all partitions
  -t, --states=states             comma separated list of states to view, default is pending and running
  -u, --user=user_name(s)         comma separated list of users to view

Help options:
  --help                          show this help message
"""

SCANCEL = """\
Usage: scancel [OPTIONS] [job_id ...]
      --me                        act only on my jobs
  -n, --name=job_name             act only on jobs with this name
  -p, --partition=partition       act only on jobs in this partition
  -Q, --quiet                     disable warnings
  -t, --state=states              act only on jobs in this state
  -u, --user=user_name            act only on jobs of this user
  -v, --verbose                   verbosity level

Help options:
  --help                          show this help message
"""

SCONTROL = """\
Usage: scontrol [OPTION] COMMAND
  Valid OPTION values are:
     -d or --details              print more detail
     -o or --oneliner             print one record per line
     -h or --help                 print this message
  Valid COMMAND values are:
     show job [ID ...]            show the state of the jobs, default is all of them
     show partition [NAME]        show the state of the partitions, default is all of them
"""

KUBECTL = {
    "": """\
kubectl controls the Kubernetes cluster manager.

Basic Commands (Intermediate):
  get             Display one or many resources

Deploy Commands:
  rollout         Manage the rollout of a resource

Troubleshooting and Debugging Commands:
  describe        Show details of a specific resource or group of resources
  auth            Inspect authorization

Other Commands:
  api-resources   Print the supported API resources on the server
  config          Show the kubeconfig contexts
  version         Print the client and server version information

Usage:
  kubectl [flags] [options]

Use "kubectl <command> --help" for more information about a given command.
""",
    "get": """\
Display one or many resources.

Examples:
  # List all deployments
  kubectl get deployments

  # List the deployments in a namespace that match a label
  kubectl get deployments -n NAMESPACE -l KEY=VALUE

Options:
    -A, --all-namespaces=false:  List the resources across all namespaces and show the namespace of each.
    -l, --selector='':           Selector (label query) to filter on.
    -n, --namespace='':          Only this namespace.
    --no-headers=false:          Do not print headers.
    -o, --output='':             Output format. One of: (json, yaml, name, wide).
    --show-labels=false:         Show all labels as the last column.

Usage:
  kubectl get TYPE [NAME ...] [options]

Use "kubectl api-resources" for a complete list of supported resources.
""",
    "describe": """\
Show details of a specific resource or group of resources.

Examples:
  # Describe a deployment
  kubectl describe deployment NAME -n NAMESPACE

Options:
    -A, --all-namespaces=false:  Describe the resources across all namespaces.
    -l, --selector='':           Selector (label query) to filter on.
    -n, --namespace='':          Only this namespace.

Usage:
  kubectl describe TYPE [NAME ...] [options]
""",
    "rollout": """\
Manage the rollout of one or many resources.

Available Commands:
  history       View rollout history
  restart       Restart a resource
  status        Show the status of the rollout

Usage:
  kubectl rollout SUBCOMMAND [options]

Use "kubectl rollout <command> --help" for more information about a given command.
""",
    "rollout restart": """\
Restart a resource.

Examples:
  # Restart a deployment
  kubectl rollout restart deployment/NAME -n NAMESPACE

Options:
    --dry-run='none':            Must be "none", "server", or "client".
    -l, --selector='':           Selector (label query) to filter on.
    -n, --namespace='':          The namespace of the resource.

Usage:
  kubectl rollout restart RESOURCE [options]
""",
    "rollout status": "Show the status of the rollout.\n\nUsage:\n  kubectl rollout status (TYPE NAME | TYPE/NAME) [-n NAMESPACE]\n",
    "rollout history": "View previous rollout revisions.\n\nUsage:\n  kubectl rollout history (TYPE NAME | TYPE/NAME) [-n NAMESPACE]\n",
    "api-resources": "Print the supported API resources on the server.\n\nUsage:\n  kubectl api-resources\n",
    "auth": "Inspect authorization.\n\nAvailable Commands:\n  whoami        Check self subject attributes\n\nUsage:\n  kubectl auth SUBCOMMAND\n",
    "config": "Show the kubeconfig contexts.\n\nAvailable Commands:\n  current-context   Display the current-context\n"
              "  get-contexts      Describe one or many contexts\n\nUsage:\n  kubectl config SUBCOMMAND\n",
    "version": "Print the client and server version information.\n\nUsage:\n  kubectl version\n",
}

AWS_USAGE = """\
usage: aws [options] <command> <subcommand> [<subcommand> ...] [parameters]
To see help text, you can run:

  aws help
  aws <command> help
  aws <command> <subcommand> help
"""

AWS = {
    "": AWS_USAGE + """
Available services:
  configure   Show the configuration (list)
  s3          High-level commands on S3 objects (ls, rm)
  s3api       S3 API operations (head-object, list-objects-v2, list-buckets, delete-object, delete-objects)
  sts         Show the caller's identity (get-caller-identity)
""",
    "s3": """\
Commands on S3 objects. A path is written s3://bucket/key.

Available Commands:
  ls      List S3 objects and common prefixes under a prefix, or all S3 buckets
  rm      Delete an S3 object

Use "aws s3 <command> help" for more information about a command.
""",
    "s3 ls": """\
List S3 objects and common prefixes under a prefix, or all S3 buckets.

  aws s3 ls [<S3Uri>]
    [--recursive]        all the objects under the prefix
    [--human-readable]   show file sizes in human readable format
    [--summarize]        show the number of objects and their total size
""",
    "s3 rm": """\
Delete an S3 object.

  aws s3 rm <S3Uri>
    [--dryrun]           show what would be deleted, without deleting it
    [--recursive]        all the objects under the prefix
    [--exclude <value>]  leave out the objects that match the pattern
    [--include <value>]  do not leave out the objects that match the pattern
    [--quiet]            do not show the operations performed
""",
    "s3api": """\
S3 API operations.

  aws s3api head-object --bucket <value> --key <value>
  aws s3api list-objects-v2 --bucket <value> [--prefix <value>]
  aws s3api list-buckets
  aws s3api delete-object --bucket <value> --key <value>
  aws s3api delete-objects --bucket <value> --delete <value>
""",
    "sts": "Security Token Service.\n\n  aws sts get-caller-identity\n",
    "configure": "Configuration.\n\n  aws configure list\n",
}

GIT = """\
usage: git [-v | --version] [-h | --help] [-C <path>] [-c <name>=<value>]
           [--no-pager] [--git-dir=<path>] <command> [<args>]

These are the Git commands available here:

examine the history and state
   branch         List, create, rename or delete branches
   cat-file       Show a commit's type, size or content
   config         Get repository options
   for-each-ref   Show information on each ref
   log            Show commit logs
   merge-base     Find the common ancestor of two commits
   rev-list       List commits
   rev-parse      Show the commit a name stands for
   show           Show commits
   show-ref       List references
   status         Show the working tree status
   worktree       List the working trees

change branches
   checkout       Switch branches
   switch         Switch branches
   update-ref     Update the commit a ref names

collaborate
   fetch          Download refs from another repository
   ls-remote      List references in a remote repository
   pull           Fetch from another repository and integrate
   push           Update remote refs
   remote         Show or prune the remotes
"""


def asked(args: list[str], flags: tuple[str, ...] = ("--help",)) -> bool:
    """Does the call ask for help (`--help`, or `help` as its first word)?"""
    return args[:1] == ["help"] or any(a in flags for a in args)


def topic(args: list[str]) -> str:
    """The words a help request is about: `rollout restart --help` -> "rollout restart"."""
    return " ".join(a for a in args if not a.startswith("-") and a != "help")


def lookup(texts: dict[str, str], about: str) -> str | None:
    """The text for the topic or, for `get deployments --help`, for the longest part of it."""
    words = about.split()
    for n in range(len(words), 0, -1):
        if " ".join(words[:n]) in texts:
            return texts[" ".join(words[:n])]
    return texts[""] if not words else None
