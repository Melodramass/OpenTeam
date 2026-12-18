"""A minimal /etc for bwrap sandboxes, so agents see a plain machine instead of the cluster's login setup.

Binding the host /etc runs the host's profile scripts in every shell ("It doesn't appear that you have set up your
ssh key ...") and leaves the LDAP user unnamed ("id: cannot find name for user ID"). This keeps only what
programs need: a passwd/group naming the sandbox user, hosts (service names -> 127.0.0.1), nsswitch,
/etc/alternatives (the host's /usr/bin/ld links through it, so gcc needs it), CA certificates (Copilot's
native HTTP client refuses to start without them, even for http URLs), the dynamic loader cache,
time zone, services/protocols and mime types. No profile, bashrc or profile.d.
"""
import os
import shutil
from pathlib import Path

COPY = ("ld.so.cache", "ld.so.conf", "services", "protocols", "mime.types", "shells", "os-release", "localtime")
TREES = ("alternatives", "ld.so.conf.d", "pki", "ssl", "crypto-policies")


def writable(tree):
    """Copied system directories keep their read-only modes; make them removable again."""
    for root, dirs, _ in os.walk(tree):
        for d in dirs:
            path = os.path.join(root, d)
            if not os.path.islink(path):
                os.chmod(path, os.stat(path).st_mode | 0o700)


def make_etc(directory, hostnames, home="/root"):
    etc = Path(directory)
    if etc.exists():
        writable(etc)
        shutil.rmtree(etc)
    etc.mkdir(parents=True)
    uid, gid = os.getuid(), os.getgid()
    (etc / "passwd").write_text(f"root:x:0:0:root:/root:/bin/bash\nagent:x:{uid}:{gid}:agent:{home}:/bin/bash\n"
                                "nobody:x:65534:65534:nobody:/:/sbin/nologin\n")
    (etc / "group").write_text(f"root:x:0:\nagent:x:{gid}:\nnobody:x:65534:\n")
    (etc / "hosts").write_text("127.0.0.1 localhost " + " ".join(hostnames) + "\n::1 localhost\n")
    (etc / "nsswitch.conf").write_text("passwd: files\ngroup: files\nhosts: files\nservices: files\nprotocols: files\n")
    (etc / "resolv.conf").write_text("")
    for name in COPY:
        source = Path("/etc") / name
        if source.exists():
            shutil.copy(source.resolve(), etc / name)
    for name in TREES:
        source = Path("/etc") / name
        if source.is_dir():
            # Skip what this user cannot read (private keys under /etc/pki): certificates are all public.
            shutil.copytree(source, etc / name, symlinks=True, ignore=lambda d, names: [
                n for n in names if not os.path.islink(os.path.join(d, n)) and not os.access(os.path.join(d, n), os.R_OK)])
    writable(etc)
    return etc
