"""HTTPS for the opStudio page on the network.

opStudio makes its own ("self-signed") certificate the first time it's needed and
keeps it in certs/. It covers this computer's names and network addresses, and is
remade when one of those changes or it nears its end date. Browsers can't check a
self-signed certificate against a known authority, so each one warns the first
time ("not private"); the fingerprint printed at start lets you check that the
certificate a browser shows is really opStudio's. Your own certificate (e.g. from
mkcert, or Tailscale) can be set in opstudio.ini instead: then there's no warning.
"""
import datetime
import ipaddress
import os
import socket
from pathlib import Path

from . import paths

CERT = paths.CERTS / "opstudio-cert.pem"
KEY = paths.CERTS / "opstudio-key.pem"
VALID_DAYS = 397          # the longest that Apple and Chrome accept for a server certificate
RENEW_DAYS = 30           # make a new one when fewer days than this are left


class TLSError(Exception):
    """A problem with HTTPS, worded for the person running opStudio."""


def _crypto():
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    except ImportError:
        raise TLSError("HTTPS needs the “cryptography” package, which opStudio added "
                       "recently. Run setup.bat again (or: .venv\\Scripts\\python -m pip "
                       "install -r requirements.txt), then start opStudio again.") from None
    return x509, hashes, serialization, ec, ExtendedKeyUsageOID, NameOID


def local_names():
    """(DNS names, IP addresses) this computer answers to on the network."""
    names = {"localhost"}
    try:
        host = socket.gethostname()
        if host:
            names.add(host)
            if "." not in host:
                names.add(host + ".local")       # how Macs and phones often reach a PC
    except OSError:
        pass
    ips = {"127.0.0.1", "::1"}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))          # picks the outgoing interface; sends nothing
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return sorted(names), sorted(ips)


def _covers(cert, names, ips):
    x509 = _crypto()[0]
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return False
    have_names = set(san.get_values_for_type(x509.DNSName))
    have_ips = {str(a) for a in san.get_values_for_type(x509.IPAddress)}
    return set(names) <= have_names and set(ips) <= have_ips


def _expires(cert):
    try:
        return cert.not_valid_after_utc
    except AttributeError:                        # cryptography < 42
        return cert.not_valid_after.replace(tzinfo=datetime.timezone.utc)


def ensure_cert(cert_path=CERT, key_path=KEY, now=None):
    """The (certificate, key) files for HTTPS, made or remade when needed.
    Returns (cert path, key path, made_new)."""
    x509, hashes, serialization, ec, EKU, NameOID = _crypto()
    names, ips = local_names()
    now = now or datetime.datetime.now(datetime.timezone.utc)
    cert_path, key_path = Path(cert_path), Path(key_path)
    if cert_path.exists() and key_path.exists():
        try:
            cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
            if (_expires(cert) - now).days >= RENEW_DAYS and _covers(cert, names, ips):
                return cert_path, key_path, False
        except ValueError:
            pass                                   # unreadable: make a new one
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "opStudio"),
                         x509.NameAttribute(NameOID.ORGANIZATION_NAME, "opStudio (self-signed)")])
    alt = [x509.DNSName(n) for n in names] + [x509.IPAddress(ipaddress.ip_address(a))
                                              for a in ips]
    cert = (x509.CertificateBuilder()
            .subject_name(subject).issuer_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=VALID_DAYS))
            .add_extension(x509.SubjectAlternativeName(alt), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([EKU.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_bytes = key.private_bytes(serialization.Encoding.PEM,
                                  serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption())
    # the key is a secret: readable only by this user where the system supports it
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key_bytes)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path, True


def fingerprint(cert_path):
    """SHA-256 fingerprint, as browsers show it (AB:CD:…)."""
    x509, hashes = _crypto()[:2]
    cert = x509.load_pem_x509_certificate(Path(cert_path).read_bytes())
    return ":".join(f"{b:02X}" for b in cert.fingerprint(hashes.SHA256()))


def check_files(cert_file, key_file):
    """Your own certificate from opstudio.ini: both files must exist."""
    for label, f in (("cert_file", cert_file), ("key_file", key_file)):
        if not Path(f).is_file():
            raise TLSError(f"opstudio.ini: [ui] {label} = {f}, but there's no such file.")
    return Path(cert_file), Path(key_file)


class Served:
    """The certificate a server uses, and how to tell people about it."""
    def __init__(self, cert, key, own, made_new):
        self.cert, self.key, self.own, self.made_new = Path(cert), Path(key), own, made_new

    def launch_args(self):
        """Extra arguments for Gradio's launch(). ssl_verify=False: Gradio checks its own
        address at start, which a self-signed certificate wouldn't pass."""
        return {"ssl_certfile": str(self.cert), "ssl_keyfile": str(self.key),
                "ssl_verify": False}

    def notes(self):
        """Lines to print at start."""
        if self.own:
            return [f"HTTPS with your certificate ({self.cert.name})."]
        lines = ["HTTPS with opStudio's own certificate"
                 + (" (just made)" if self.made_new else "") + ". Each browser warns the "
                 "first time (“not private”): choose Advanced → Proceed / Visit website.",
                 f"Its fingerprint (SHA-256), to check what the browser shows: "
                 f"{fingerprint(self.cert)}"]
        return lines


def prepare(cert_file="", key_file=""):
    """Your certificate if set, else opStudio's own (made when needed)."""
    if cert_file:
        cert, key = check_files(cert_file, key_file)    # no cryptography package needed
        return Served(cert, key, own=True, made_new=False)
    cert, key, made = ensure_cert()
    return Served(cert, key, own=False, made_new=made)
