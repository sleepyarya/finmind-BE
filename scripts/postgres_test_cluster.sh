#!/usr/bin/env bash
# ============================================================================
# Sediakan PostgreSQL yang benar-benar terisolasi untuk verifikasi migrasi.
#
# Kenapa begini:
#   - `sudo` tidak tersedia tanpa kata sandi, jadi `apt install` tidak mungkin.
#   - Paket .deb resmi PostgreSQL (apt.postgresql.org) diekstrak ke prefiks
#     milik pengguna, lalu `initdb` membuat klaster baru di direktori sementara.
#     Tidak ada satu pun berkas sistem yang diubah.
#   - Klaster mendengarkan di port 127.0.0.1:55432 dan hanya menerima koneksi
#     lokal dengan autentikasi trust. Bukan database FinMind.
#
# Hasil: mencetak `FINMIND_TEST_DATABASE_URL` ke stdout (satu baris, terakhir).
#
# Pemakaian: bash scripts/postgres_test_cluster.sh <install|start|stop|destroy>
# ============================================================================
set -euo pipefail

PGVER=16
WORK="${FINMIND_PG_WORK:-$HOME/.finmind-pgtest}"
ROOT="$WORK/root"
DATA="$WORK/data"
LOGDIR="$WORK/log"
PORT="${FINMIND_PG_PORT:-55432}"
PGBIN="$ROOT/usr/lib/postgresql/$PGVER/bin"
PGDG=https://apt.postgresql.org/pub/repos/apt

export LD_LIBRARY_PATH="$ROOT/usr/lib/x86_64-linux-gnu:$ROOT/usr/lib/postgresql/$PGVER/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

log() { printf '[pg-cluster] %s\n' "$*" >&2; }

install_binaries() {
  mkdir -p "$WORK/debs" "$ROOT"
  cd "$WORK/debs"
  if [ ! -x "$PGBIN/postgres" ]; then
    log "mengunduh paket PostgreSQL $PGVER dari apt.postgresql.org"
    curl -sSf --max-time 120 "$PGDG/dists/noble-pgdg/main/binary-amd64/Packages.gz" -o Packages.gz
    gunzip -c Packages.gz > Packages
    local pkg file
    for pkg in postgresql-$PGVER postgresql-client-$PGVER libpq5; do
      file=$(python3 - "$pkg" <<'PY'
import sys, re
pkg = sys.argv[1]
blocks = open('Packages', encoding='utf-8', errors='replace').read().split('\n\n')
for b in blocks:
    if re.search(r'^Package: %s$' % re.escape(pkg), b, re.M):
        m = re.search(r'^Filename: (.+)$', b, re.M)
        if m:
            print(m.group(1).strip())
            break
PY
)
      [ -n "$file" ] || { log "paket $pkg tidak ditemukan di indeks"; exit 1; }
      [ -f "$pkg.deb" ] || curl -sSf --max-time 300 "$PGDG/$file" -o "$pkg.deb"
      dpkg-deb -x "$pkg.deb" "$ROOT"
    done
  fi
  "$PGBIN/postgres" --version >&2
}

init_cluster() {
  if [ ! -f "$DATA/PG_VERSION" ]; then
    log "initdb klaster baru di $DATA"
    rm -rf "$DATA"
    mkdir -p "$DATA" "$LOGDIR"
    "$PGBIN/initdb" -D "$DATA" -U postgres --auth-local=trust --auth-host=trust \
      --encoding=UTF8 --locale=C >&2
  fi
}

start_cluster() {
  if "$PGBIN/pg_ctl" -D "$DATA" status >/dev/null 2>&1; then
    log "klaster sudah berjalan"
  else
    log "menjalankan klaster di 127.0.0.1:$PORT"
    "$PGBIN/pg_ctl" -D "$DATA" -l "$LOGDIR/postgres.log" -w -t 60 \
      -o "-p $PORT -c listen_addresses=127.0.0.1 -c unix_socket_directories=''" start >&2
  fi
  # Tunggu benar-benar siap menerima kueri.
  local i
  for i in $(seq 1 40); do
    if "$PGBIN/pg_isready" -h 127.0.0.1 -p "$PORT" -U postgres >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  log "klaster tidak siap setelah 20 detik"; tail -20 "$LOGDIR/postgres.log" >&2; exit 1
}

case "${1:-install}" in
  install)
    install_binaries
    init_cluster
    start_cluster
    echo "postgresql://postgres@127.0.0.1:$PORT/postgres"
    ;;
  start)
    start_cluster
    echo "postgresql://postgres@127.0.0.1:$PORT/postgres"
    ;;
  stop)
    "$PGBIN/pg_ctl" -D "$DATA" -m fast -w stop >&2 || true
    ;;
  destroy)
    "$PGBIN/pg_ctl" -D "$DATA" -m immediate stop >&2 || true
    rm -rf "$WORK"
    log "klaster & berkas dihapus: $WORK"
    ;;
  *)
    log "pemakaian: $0 {install|start|stop|destroy}"; exit 2
    ;;
esac
