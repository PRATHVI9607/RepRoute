#!/usr/bin/env bash
# Private PKI for the mutual-TLS edge link (ADR 0035). Keys stay outside the repo; never commit them.
#   make_certs.sh ca | cloud | device <name>
# Output dir: ${KAI_PKI:-~/.config/kai/pki}: ca.crt ca.key cloud.crt/.key <name>.crt/.key
# ECDSA P-256; CA valid 5 years, leaf certs 1 year. An existing CA is never overwritten.
set -euo pipefail
pki="${KAI_PKI:-$HOME/.config/kai/pki}"
umask 077
mkdir -p "$pki"
cd "$pki"
leaf() { # name usage: serverAuth for the cloud, clientAuth for a device
  local n="$1" eku="$2"
  [ ! -e "$n.key" ] || { echo "$n.key exists: remove it to re-issue"; return 0; }
  [ -f ca.crt ] || { echo "no CA: run '$0 ca' first"; exit 1; }
  openssl ecparam -name prime256v1 -genkey -noout -out "$n.key"
  openssl req -new -key "$n.key" -subj "/CN=$n" -out "$n.csr"
  printf 'basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=%s\nsubjectAltName=DNS:%s\n' "$eku" "$n" > "$n.ext"
  openssl x509 -req -in "$n.csr" -CA ca.crt -CAkey ca.key -CAcreateserial -days 365 \
    -extfile "$n.ext" -out "$n.crt" 2>/dev/null
  rm -f "$n.csr" "$n.ext"
  chmod 600 "$n.key"
  echo "issued $pki/$n.crt (1 year)"
}
case "${1:-}" in
  ca)
    if [ -f ca.key ]; then echo "CA exists in $pki: not overwritten"; exit 0; fi
    openssl ecparam -name prime256v1 -genkey -noout -out ca.key
    openssl req -x509 -new -key ca.key -subj "/CN=kai-ca" -days 1825 -out ca.crt
    chmod 600 ca.key
    echo "CA created in $pki (5 years)" ;;
  cloud) leaf cloud serverAuth ;;
  device)
    [ "${2:-}" != cloud ] || { echo "'cloud' is the cloud's name; pick another device name"; exit 1; }
    leaf "${2:?usage: $0 device <name>}" clientAuth ;;
  *) echo "usage: $0 ca | cloud | device <name>"; exit 1 ;;
esac
