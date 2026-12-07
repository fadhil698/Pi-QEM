#!/usr/bin/env python3
"""
sync.py -- pindahkan folder h2_qem/ ke remote server (lewat ProxyJump) dan ambil hasilnya kembali
================================================================================
Letakkan file ini DI DALAM folder h2_qem/. Folder lokal yang di-sync = folder tempat sync.py berada.

Koneksi (dua mode):

  MODE EKSPLISIT (default)  -- tidak butuh ~/.ssh/config. sync.py membuat file config SSH sementara
      dari opsi di bawah (jump host + target + key), lalu memakainya untuk semua perintah:
          --proxy-jump yano001@login2.hpc.brin.go.id     (ProxyJump / "mahameru")
          --remote-user yanoar --remote-host 10.10.240.19 (target / "quasi09")
          --ssh-key ~/.ssh/id_ed25519
      Pakai --proxy-jump none bila server bisa dicapai langsung.

  MODE ALIAS  -- pakai nama Host dari ssh config Anda sendiri:
          python sync.py --ssh-host quasi09 check
      (butuh ssh config yang valid di mesin tempat sync.py dijalankan; IdentityFile bergaya
       "C:\\Users\\..." di config Windows TIDAK terbaca di WSL/Linux -> pakai mode eksplisit.)

Transport:
  --transport tar|rsync|auto     default tar (ssh + tar; server TIDAK perlu rsync)
  rsync butuh rsync terpasang di lokal DAN di server; auto = rsync bila ada di lokal (server tidak dicek).

Tanpa mengetik password berulang (pilih salah satu; urutan yang disarankan):
  python sync.py copy-key     # SEKALI: pasang public key Anda ke ~/.ssh/authorized_keys di server
                              #   (minta password satu kali). Setelah itu login pakai key.
  python sync.py connect      # alternatif: buka koneksi utama sekali (password sekali); semua perintah
                              #   berikutnya memakai ulang koneksi itu selama 2 jam (Linux/WSL/macOS).
  python sync.py disconnect   # tutup koneksi utama

Alur kerja (seluruh pipeline H2 di server):
  python sync.py check                     # tes koneksi (lewat jump host) + isi folder remote
  python sync.py push --dry-run            # lihat dulu apa yang akan dikirim
  python sync.py push                      # kirim kode h2_qem/ ke server
  (di server)  cd <remote-dir> && python selftest_h2.py
  (di server)  nohup python run_h2.py > run_h2.out 2>&1 &
  python sync.py pull-log                  # ambil run_history_h2.log
  python sync.py pull-results              # results/ figures/ diagnostics/ (RINGAN, tanpa pool & model)
  python sync.py pull-results --fingerprint <kode>
  python sync.py pull-all                  # seluruh out_h2/ termasuk pool & model (BESAR)

Menjalankan HANYA levelA/levelB di server (tahap ham/obs/data/train sudah dikerjakan di lokal):
  python sync.py push                                   # kode + config (HARUS identik agar fingerprint sama)
  python sync.py push-artifacts --fingerprint <kode>    # kirim observable_sets.json + models/ (tanpa pool)
  (di server)  nohup python run_h2.py --stage levelA > levelA.log 2>&1 &
  python sync.py pull-results --fingerprint <kode>      # ambil results/ figures/ diagnostics/
  python run_h2.py --stage plots                        # (lokal) gambar grafik dari hasil yang ditarik

Versi folder output (out_h2, out_h2_v2, out_h2_v3, ... dan out_lih, out_lih_v2, out_lih_v3, ...):
  python sync.py --output-dir out_h2_v3 pull-results
  python sync.py --out-version 3 pull-results                       # sama: out_h2 -> out_h2_v3
  python sync.py --output-dir out_lih --out-version 3 pull-results  # out_lih_v3
  Semua folder out_h2*/out_lih* dan run_history_*.log di server tidak disentuh oleh push.
  pull-results / pull-all otomatis mengambil SEMUA versi di server (out_h2, out_h2_v2, out_h2_v3, ...);
  tambahkan --single untuk hanya satu folder (--output-dir / --out-version).
  python sync.py --output-dir out_lih pull-results      # out_lih, out_lih_v2, out_lih_v3, ...

Varian config (mis. config_h2_paper.yaml, output_dir = out_h2_paper):
  python sync.py --output-dir out_h2_paper pull-results
  File config_h2_paper.yaml ikut terkirim oleh push (ia bagian dari folder kode).

Keamanan:
  * push TIDAK menyentuh out_h2/, out_h2_paper/ dan run_history_h2.log di server.
  * push tidak menghapus apa pun di server (--delete hanya didukung oleh transport rsync).
  * hamiltonians/ (cache Hamiltonian) ikut dikirim, jadi server tidak perlu PySCF.
  * --dry-run menampilkan rencana tanpa mengubah apa pun.
  * Private key hanya dipakai lewat path-nya; isinya tidak dibaca atau disalin oleh sync.py.
================================================================================
"""
from __future__ import annotations

import argparse
import atexit
import fnmatch
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ====== KONFIGURASI DEFAULT (ubah di sini, atau pakai opsi CLI) =================
# Profil otomatis: folder berisi run_lih.py -> LiH; run_h2.py -> H2 (bisa dipaksa: SYNC_PROFILE=lih|h2).
_HERE = Path(__file__).resolve().parent
PROFILES = {
    "h2":  dict(run="run_h2.py",  selftest="selftest_h2.py",  remote_dir="/clusterfs/staff/yanoar/ml_qemV3/h2_qem",
                out="out_h2",  log="run_history_h2.log",  name="h2_qem"),
    "lih": dict(run="run_lih.py", selftest="selftest_lih.py", remote_dir="/clusterfs/staff/yanoar/ml_qemV3/lih_qem",
                out="out_lih", log="run_history_lih.log", name="lih_qem"),
}
PROFILE = os.environ.get("SYNC_PROFILE") or ("lih" if (_HERE / "run_lih.py").exists() and not (_HERE / "run_h2.py").exists() else "h2")
if PROFILE not in PROFILES:
    sys.exit(f"SYNC_PROFILE tidak dikenal: {PROFILE!r} (pilih: {', '.join(PROFILES)})")
P = PROFILES[PROFILE]

DEFAULT_PROXY_JUMP = "yano001@login2.hpc.brin.go.id"   # "mahameru"; "none" = tanpa jump host
DEFAULT_REMOTE_USER = "yanoar"                         # "quasi09"
DEFAULT_REMOTE_HOST = "10.10.240.19"
DEFAULT_REMOTE_DIR = P["remote_dir"]      # folder khusus per molekul (h2_qem / lih_qem)
DEFAULT_SSH_KEY_PATH = str(Path.home() / ".ssh" / "id_ed25519")
DEFAULT_TRANSPORT = "tar"                 # server quasi09 tidak punya rsync -> pakai ssh + tar
DEFAULT_OUTPUT_DIR = P["out"]            # = common.DEFAULTS["output_dir"]
DEFAULT_LOG_NAME = P["log"]               # ditulis run_*.py di folder kerja
# ================================================================================

# nama (tanpa slash) yang tidak ikut dikirim saat push
# Semua folder output (out_h2, out_h2_v2, out_h2_v3, out_h2_paper, ... dan out_lih, out_lih_v2, ...) tidak dikirim.
PUSH_EXCLUDES = ["__pycache__", "*.pyc", ".venv", "venv", ".ipynb_checkpoints", ".DS_Store",
                 "*.zip", "*.tar.gz",
                 "out_h2", "out_h2_*", "out_lih", "out_lih_*", DEFAULT_OUTPUT_DIR,
                 "run_history_*.log", DEFAULT_LOG_NAME]
HEAVY_DIRS = ["pool", "models"]          # dilewati oleh pull-results

CONTROL_PERSIST = "2h"                   # lama koneksi utama bertahan setelah perintah terakhir
TARGET_ALIAS = "h2_target"
JUMP_ALIAS = "h2_jump"


# ------------------------------------------------------------------ koneksi
def _q(path: str) -> str:
    return shlex.quote(path)


def _control_dir() -> str:
    """Folder socket multiplexing: pendek (batas path socket ~104 karakter) dan hanya untuk user ini."""
    d = Path(tempfile.gettempdir()) / f"h2_cm_{os.getuid()}"
    d.mkdir(mode=0o700, exist_ok=True)
    return str(d)


def _build_temp_config(args) -> str:
    key = Path(args.ssh_key).expanduser().as_posix()
    jump = args.proxy_jump if args.proxy_jump and args.proxy_jump.lower() != "none" else None
    lines = [
        "Host *",
        "    PubkeyAcceptedKeyTypes=+ssh-rsa",
        "    HostKeyAlgorithms=+ssh-rsa",
        "    ServerAliveInterval 20",
        "    TCPKeepAlive no",
        "",
    ]
    if jump:
        ju, _, jh = jump.rpartition("@")
        lines += [f"Host {JUMP_ALIAS}", f"    HostName {jh}"]
        if ju:
            lines.append(f"    User {ju}")
        lines += [f'    IdentityFile "{key}"', "    IdentitiesOnly yes", ""]
    lines += [f"Host {TARGET_ALIAS}", f"    HostName {args.remote_host}", f"    User {args.remote_user}",
              f"    Port {args.port}", f'    IdentityFile "{key}"', "    IdentitiesOnly yes"]
    if jump:
        lines.append(f"    ProxyJump {JUMP_ALIAS}")
    if os.name != "nt" and not args.no_multiplex:        # password cukup sekali selama koneksi utama hidup
        lines += ["    ControlMaster auto", f"    ControlPath {_control_dir()}/%C", f"    ControlPersist {CONTROL_PERSIST}"]
    fd, path = tempfile.mkstemp(prefix="h2_sshcfg_", suffix=".conf")
    with os.fdopen(fd, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    atexit.register(lambda p=path: os.path.exists(p) and os.remove(p))
    return path


_OUT_RE = re.compile(r"^out_(h2|lih)(_[A-Za-z0-9]+)*$")      # out_h2, out_h2_v2, out_h2_v3, out_lih_v3, out_h2_paper, ...
_VER_RE = re.compile(r"_v\d+$")


def _resolve_output_dir(args):
    """Terapkan --out-version (N>=2 -> <base>_vN, N=1 -> <base>) dan validasi nama folder output."""
    od = args.output_dir.strip().rstrip("/\\")
    if args.out_version is not None:
        if args.out_version < 1:
            sys.exit("--out-version harus >= 1 (1 = tanpa suffix, 2 -> _v2, 3 -> _v3, ...).")
        od = _VER_RE.sub("", od)
        if args.out_version > 1:
            od = f"{od}_v{args.out_version}"
    if not _OUT_RE.match(od):
        sys.exit(f"Nama --output-dir tidak valid: {od!r}. Contoh: out_h2, out_h2_v2, out_h2_v3, out_lih, out_lih_v3.")
    args.output_dir = od


def _prepare(args):
    """Isi args._ssh (list perintah ssh dasar) dan args._target (tujuan)."""
    _resolve_output_dir(args)
    if args.ssh_host:                                   # MODE ALIAS
        base = ["ssh"] + (["-F", args.ssh_config] if args.ssh_config else [])
        args._ssh, args._target = base, args.ssh_host
    else:                                               # MODE EKSPLISIT
        key = Path(args.ssh_key).expanduser()
        if not key.exists():
            sys.exit(f"SSH key tidak ditemukan: {key}\n"
                     "Isi --ssh-key dengan path private key di mesin ini "
                     "(di WSL: salin dulu ke ~/.ssh dan `chmod 600`).")
        cfg = args.ssh_config or _build_temp_config(args)
        args._ssh, args._target = ["ssh", "-F", cfg], TARGET_ALIAS
    return args


def _transport(args) -> str:
    t = args.transport
    if t == "auto":
        t = "rsync" if shutil.which("rsync") else "tar"
    if t == "tar" and not shutil.which("tar"):
        sys.exit("Program 'tar' tidak ditemukan.")
    if t == "rsync" and not shutil.which("rsync"):
        sys.exit("rsync tidak terpasang. Pakai --transport tar (hanya butuh ssh + tar).")
    return t


def _show(cmd):
    print("$ " + " ".join(shlex.quote(c) for c in cmd))


def _run(cmd: list):
    _show(cmd)
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit(f"Program '{cmd[0]}' tidak ditemukan di PATH.")
    except subprocess.CalledProcessError as e:
        sys.exit(f"Perintah gagal (kode {e.returncode}). Baca pesan di atas.")


def _pipe(producer: list, consumer: list):
    """producer | consumer tanpa shell (lintas platform)."""
    _show(producer); _show(consumer)
    env = dict(os.environ, COPYFILE_DISABLE="1")   # macOS: jangan sertakan file ._*
    try:
        p1 = subprocess.Popen(producer, stdout=subprocess.PIPE, env=env)
        p2 = subprocess.Popen(consumer, stdin=p1.stdout, env=env)
    except FileNotFoundError as e:
        sys.exit(f"Program tidak ditemukan: {e.filename}")
    p1.stdout.close()
    r2, r1 = p2.wait(), p1.wait()
    if r1 or r2:
        sys.exit(f"Transfer gagal (producer={r1}, consumer={r2}). Baca pesan di atas.")


# ------------------------------------------------------------------ rsync
def _rsync(src, dest, args, excludes=(), delete=False, remote_mkdir=None):
    cmd = ["rsync", "-avz", "--progress", "-e", shlex.join(args._ssh)]
    if args.dry_run:
        cmd.append("--dry-run")
    if delete:
        cmd.append("--delete")
    if remote_mkdir:
        cmd += ["--rsync-path", f"mkdir -p {_q(remote_mkdir)} && rsync"]
    for e in excludes:
        cmd += ["--exclude", e]
    _run(cmd + [src, dest])


# ------------------------------------------------------------------ tar-lewat-ssh
def _tar_excludes(names):
    return [f"--exclude={n}" for n in names]


def _walk_dry(local: Path, excludes):
    n = 0
    for root, dirs, files in os.walk(local):
        dirs[:] = [d for d in dirs if not any(fnmatch.fnmatch(d, e) for e in excludes)]
        for f in files:
            if any(fnmatch.fnmatch(f, e) for e in excludes):
                continue
            print("  " + os.path.relpath(os.path.join(root, f), local)); n += 1
    print(f"(dry-run) {n} file akan dikirim.")


# ------------------------------------------------------------------ perintah
def gen_key(args):
    key = Path(args.ssh_key).expanduser()
    if key.exists():
        print(f"SSH key sudah ada di {key}, skip."); return
    key.parent.mkdir(parents=True, exist_ok=True)
    _run(["ssh-keygen", "-t", "ed25519", "-f", str(key), "-N", ""])
    print("Key baru harus didaftarkan ke server (authorized_keys) sebelum bisa dipakai.")


def copy_key(args):
    """Pasang public key ke ~/.ssh/authorized_keys di server (minta password SEKALI).
    Hanya menambah satu baris bila belum ada; tidak menghapus key lain."""
    key = Path(args.ssh_key).expanduser()
    pub = key.with_name(key.name + ".pub")
    if pub.exists():
        pubkey = pub.read_text().strip()
    else:   # turunkan public key dari private key (private key tidak dibaca oleh sync.py, hanya oleh ssh-keygen)
        r = subprocess.run(["ssh-keygen", "-y", "-f", str(key)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"Gagal membaca public key dari {key}: {r.stderr.strip()}")
        pubkey = r.stdout.strip()
    if not pubkey.startswith(("ssh-", "ecdsa-", "sk-")):
        sys.exit("Isi public key tidak valid; hentikan.")
    remote_cmd = ('umask 077; mkdir -p ~/.ssh; k="$(cat)"; touch ~/.ssh/authorized_keys; '
                  'grep -qxF "$k" ~/.ssh/authorized_keys || echo "$k" >> ~/.ssh/authorized_keys; '
                  'chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys; echo "public key terpasang di $(hostname)"')
    cmd = args._ssh + [args._target, remote_cmd]
    _show(cmd)
    r = subprocess.run(cmd, input=pubkey + "\n", text=True)
    if r.returncode:
        sys.exit(f"copy-key gagal (kode {r.returncode}).")
    print("Selesai. Coba: python sync.py check  (seharusnya tanpa password lagi).\n"
          "Jika masih minta password, sshd server menolak key ini -> pakai `python sync.py connect`.")


def connect(args):
    """Buka koneksi utama (password sekali); perintah lain memakainya ulang sampai CONTROL_PERSIST habis."""
    if os.name == "nt" or args.no_multiplex or args.ssh_host:
        sys.exit("connect hanya untuk mode eksplisit di Linux/WSL/macOS tanpa --no-multiplex. "
                 "Gunakan `copy-key`, atau atur ControlMaster di ssh config Anda sendiri.")
    chk = subprocess.run(args._ssh + ["-O", "check", args._target], capture_output=True)
    if chk.returncode == 0:
        print("Sudah terhubung; koneksi akan dipakai ulang."); return
    print("Membuka koneksi utama (masukkan password sekali)...")
    _run(args._ssh + ["-fN", args._target])
    print(f"Terhubung. Perintah sync.py berikutnya tidak meminta password selama {CONTROL_PERSIST} setelah perintah terakhir.")


def disconnect(args):
    r = subprocess.run(args._ssh + ["-O", "exit", args._target], capture_output=True, text=True)
    print("Koneksi utama ditutup." if r.returncode == 0 else "Tidak ada koneksi utama yang aktif.")


def check(args):
    """Tes koneksi (termasuk jump host) dan tampilkan isi folder remote; tidak mengubah apa pun."""
    rd = _q(args.remote_dir)
    remote_cmd = (f"echo \"koneksi OK: $(hostname)\"; echo; "
                  f"if [ -d {rd} ]; then echo 'isi {args.remote_dir}:'; ls -la {rd}; "
                  f"else echo 'folder {args.remote_dir} belum ada (dibuat saat push)'; fi")
    _run(args._ssh + ["-o", "ConnectTimeout=30", args._target, remote_cmd])


def push(args):
    local = Path(args.local_dir).expanduser().resolve()
    if not (local / P["run"]).exists():
        sys.exit(f"{local} tidak tampak seperti folder {P['name']}/ ({P['run']} tidak ada). Pakai --local-dir.")
    t = _transport(args)
    print(f"PUSH [{t}]  {local}/  ->  {args._target}:{args.remote_dir}/")
    if t == "rsync":
        _rsync(f"{local}/", f"{args._target}:{args.remote_dir}/", args, excludes=PUSH_EXCLUDES,
               delete=args.delete, remote_mkdir=args.remote_dir)
    else:
        if args.delete:
            print("  Catatan: --delete diabaikan pada transport tar (tidak ada yang dihapus di server).")
        if args.dry_run:
            _walk_dry(local, PUSH_EXCLUDES); return
        _pipe(["tar", "czf", "-", *_tar_excludes(PUSH_EXCLUDES), "-C", str(local), "."],
              args._ssh + [args._target, f"mkdir -p {_q(args.remote_dir)} && tar xzf - -C {_q(args.remote_dir)}"])
    if not args.dry_run:
        print(f"\nSelesai. Di server:\n  cd {args.remote_dir}\n  python {P['selftest']}")


def _fp_dir(fp):
    return "" if not fp else (fp if fp.startswith("fp_") else f"fp_{fp}")


def _local_fp(args, local: Path) -> str:
    """fp_<kode> dari --fingerprint, atau satu-satunya fp_* di out_h2/ lokal."""
    if args.fingerprint:
        return _fp_dir(args.fingerprint)
    found = sorted(p.name for p in (local / args.output_dir).glob("fp_*") if p.is_dir())
    if len(found) == 1:
        return found[0]
    sys.exit("Tentukan --fingerprint. fp_* yang ada di lokal: " + (", ".join(found) or "(tidak ada)"))


def push_artifacts(args):
    """Kirim artefak yang dibutuhkan levelA/levelB: results/observable_sets.json dan models/ (TANPA pool/)."""
    local = Path(args.local_dir).expanduser().resolve()
    fp = _local_fp(args, local)
    base = Path(args.output_dir) / fp
    items = [base / "results" / "observable_sets.json", base / "models"]
    missing = [str(i) for i in items if not (local / i).exists()]
    if missing:
        sys.exit("Belum ada di lokal: " + ", ".join(missing) +
                 "\nJalankan dulu tahap obs dan train (atau jalankan tahap itu di server).")
    files = [f for i in items for f in ((local / i).rglob("*") if (local / i).is_dir() else [local / i]) if f.is_file()]
    mb = sum(f.stat().st_size for f in files) / 1e6
    print(f"PUSH-ARTIFACTS  {fp}: {len(files)} file, {mb:.1f} MB  ->  {args._target}:{args.remote_dir}/{args.output_dir}/{fp}/")
    if args.dry_run:
        for f in files[:15]:
            print("  " + os.path.relpath(f, local))
        print("  ..." if len(files) > 15 else "", "(dry-run)"); return
    _pipe(["tar", "czf", "-", "-C", str(local), *[i.as_posix() for i in items]],
          args._ssh + [args._target, f"mkdir -p {_q(args.remote_dir)} && tar xzf - -C {_q(args.remote_dir)}"])
    print(f"Selesai. Di server jalankan: python {P['run']} --stage levelA\n"
          f"Pastikan baris 'fingerprint=...' di log server sama dengan {fp[3:]}.")


def pull_log(args):
    local = Path(args.local_dir).expanduser().resolve()
    remote_file = f"{args.remote_dir}/{DEFAULT_LOG_NAME}"
    t = _transport(args)
    if t == "rsync":
        _rsync(f"{args._target}:{remote_file}", f"{local}/", args)
    else:
        cmd = args._ssh + [args._target, f"cat {_q(remote_file)}"]
        _show(cmd)
        if args.dry_run:
            return
        with open(local / DEFAULT_LOG_NAME, "wb") as f:
            r = subprocess.run(cmd, stdout=f)
        if r.returncode:
            sys.exit(f"Gagal mengambil {remote_file} (kode {r.returncode}); mungkin belum ada di server.")
    print(f"{DEFAULT_LOG_NAME} -> {local}")


def _remote_output_dirs(args) -> list:
    """Folder output di server satu keluarga dengan --output-dir: <base>, <base>_v2, <base>_v3, ... (urut versi)."""
    base = _VER_RE.sub("", args.output_dir)
    cmd = args._ssh + ["-o", "ConnectTimeout=30", args._target,
                       f"cd {_q(args.remote_dir)} 2>/dev/null && ls -d {_q(base)} {_q(base)}_v[0-9]* 2>/dev/null"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    found = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    found = [x for x in found if x == base or _VER_RE.search(x)]
    ver = lambda d: int(_VER_RE.search(d).group()[2:]) if _VER_RE.search(d) else 1
    return sorted(set(found), key=ver)


def _pull_dir(args, excludes, label):
    if args.single:
        return _pull_one(args, excludes, label, args.output_dir)
    dirs = _remote_output_dirs(args)
    if not dirs:
        sys.exit(f"Tidak ada folder {_VER_RE.sub('', args.output_dir)}[_vN] di server ({args.remote_dir}).")
    print("Folder output di server: " + ", ".join(dirs))
    failed = []
    for d in dirs:
        try:
            _pull_one(args, excludes, label, d)
        except SystemExit as e:        # mis. --fingerprint tidak ada di versi ini -> lanjut ke versi berikutnya
            failed.append(d); print(f"  [lewati {d}] {e}")
    if failed:
        print("Gagal/dilewati: " + ", ".join(failed))


def _pull_one(args, excludes, label, output_dir):
    local = Path(args.local_dir).expanduser().resolve()
    rel = f"{output_dir}/{_fp_dir(args.fingerprint)}".rstrip("/")
    remote_path = f"{args.remote_dir}/{rel}"
    dest = local / rel
    t = _transport(args)
    print(f"PULL ({label}) [{t}]  {args._target}:{remote_path}/  ->  {dest}/")
    if t == "rsync":
        dest.mkdir(parents=True, exist_ok=True)
        _rsync(f"{args._target}:{remote_path}/", f"{dest}/", args, excludes=excludes)
        return
    tar_remote = f"tar czf - {' '.join(_tar_excludes(excludes))} -C {_q(remote_path)} ."
    if args.dry_run:
        _run(args._ssh + [args._target, tar_remote + " | tar tzf - | head -200"])
        return
    dest.mkdir(parents=True, exist_ok=True)
    _pipe(args._ssh + [args._target, tar_remote], ["tar", "xzf", "-", "-C", str(dest)])


def pull_results(args):
    _pull_dir(args, HEAVY_DIRS, "ringan: results/ figures/ diagnostics/")


def pull_all(args):
    print("Peringatan: pool/ dan models/ ikut diambil (bisa besar); cek dulu dengan --dry-run.")
    _pull_dir(args, [], "lengkap")


# ------------------------------------------------------------------ CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("koneksi")
    g.add_argument("--proxy-jump", default=DEFAULT_PROXY_JUMP, help="user@host jump host, atau 'none'")
    g.add_argument("--remote-user", default=DEFAULT_REMOTE_USER)
    g.add_argument("--remote-host", default=DEFAULT_REMOTE_HOST)
    g.add_argument("--port", type=int, default=22)
    g.add_argument("--ssh-key", default=DEFAULT_SSH_KEY_PATH, help="path private key DI MESIN INI")
    g.add_argument("--ssh-host", default=None, help="MODE ALIAS: nama Host di ssh config (mis. quasi09)")
    g.add_argument("--ssh-config", default=None, help="file ssh config alternatif (-F)")
    p.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR, help="folder h2_qem di server")
    p.add_argument("--local-dir", default=str(Path(__file__).resolve().parent),
                   help="folder h2_qem lokal (default: folder sync.py)")
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                   help="out_h2, out_h2_v2, out_h2_v3, ..., out_h2_paper, atau out_lih, out_lih_v2, out_lih_v3, ...")
    p.add_argument("--out-version", type=int, default=None, metavar="N",
                   help="pintasan versi: N=2 -> <output-dir>_v2, N=3 -> _v3, ... (N=1 = tanpa suffix)")
    p.add_argument("--transport", choices=["auto", "rsync", "tar"], default=DEFAULT_TRANSPORT,
                   help="tar = ssh + tar (tidak butuh rsync di server); rsync butuh rsync di KEDUA sisi")
    p.add_argument("--no-multiplex", action="store_true", help="matikan pemakaian ulang koneksi (ControlMaster)")
    p.add_argument("--dry-run", action="store_true", help="tampilkan rencana tanpa memindahkan apa pun")

    dry = argparse.ArgumentParser(add_help=False)      # --dry-run juga boleh ditulis sesudah perintah
    dry.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS,
                     help="tampilkan rencana tanpa memindahkan apa pun")

    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("gen-key", help="buat key ed25519 baru (hanya bila Anda belum punya)")
    sub.add_parser("copy-key", help="pasang public key ke server (password sekali) -> selanjutnya tanpa password")
    sub.add_parser("connect", help="buka koneksi utama sekali (password sekali) dan pakai ulang")
    sub.add_parser("disconnect", help="tutup koneksi utama")
    sub.add_parser("check", help="tes koneksi (lewat jump host) dan lihat isi folder remote")
    sp = sub.add_parser("push", parents=[dry], help="kirim kode h2_qem/ -> server (out_h2/ dan log tidak disentuh)")
    sp.add_argument("--delete", action="store_true", help="(rsync saja) hapus file kode di server yang sudah tidak ada di lokal")
    sp = sub.add_parser("push-artifacts", parents=[dry],
                        help="kirim observable_sets.json + models/ satu run (untuk menjalankan levelA di server)")
    sp.add_argument("--fingerprint", default=None, help="kode fingerprint (default: satu-satunya fp_* di lokal)")
    sub.add_parser("pull-log", parents=[dry], help=f"ambil {DEFAULT_LOG_NAME}")
    for name, h in (("pull-results", "ambil results/ figures/ diagnostics/ (ringan)"),
                    ("pull-all", "ambil seluruh out_h2/ termasuk pool & model (besar)")):
        sp = sub.add_parser(name, parents=[dry], help=h)
        sp.add_argument("--fingerprint", default=None, help="hanya satu run, mis. 0da233708ee2")
        sp.add_argument("--single", action="store_true",
                        help="ambil HANYA folder --output-dir (default: semua versi out_h2, out_h2_v2, out_h2_v3, ...)")
    return p


def main():
    args = build_parser().parse_args()
    if args.command == "gen-key":
        return gen_key(args)
    _prepare(args)
    {"check": check, "push": push, "push-artifacts": push_artifacts, "pull-log": pull_log, "pull-results": pull_results,
     "pull-all": pull_all, "copy-key": copy_key, "connect": connect,
     "disconnect": disconnect}[args.command](args)


if __name__ == "__main__":
    main()