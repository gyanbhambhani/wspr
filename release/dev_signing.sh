#!/usr/bin/env bash
# Create (once) a self-signed code-signing identity for local wspr builds.
#
# Why: ad-hoc builds get a new code signature every time, and macOS ties
# Accessibility / Motion / Microphone grants to that signature, so every rebuild
# silently loses them. Signing with a stable certificate keeps the grants.
#
# The identity lives in its own keychain (not your login keychain), so codesign
# never prompts for your password. It is trusted by nothing; it only gives
# local builds a stable identity. Nothing leaves this machine.
#
#   release/dev_signing.sh          create if missing, unlock, print the identity name
#   release/dev_signing.sh --remove delete the keychain and its secret
set -euo pipefail

NAME="wspr Local Dev"
DIR="$HOME/Library/Application Support/wspr-dev"
KEYCHAIN="$DIR/wspr-dev.keychain-db"
SECRET="$DIR/keychain-password"

if [[ "${1:-}" == "--remove" ]]; then
  security delete-keychain "$KEYCHAIN" 2>/dev/null || true
  rm -rf "$DIR"
  echo "Removed $NAME signing identity." >&2
  exit 0
fi

if [[ ! -f "$KEYCHAIN" ]]; then
  echo "Creating local code-signing identity \"$NAME\" in $KEYCHAIN" >&2
  mkdir -p "$DIR" && chmod 700 "$DIR"
  umask 077
  openssl rand -hex 24 > "$SECRET"
  PASS="$(cat "$SECRET")"
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  cat > "$TMP/cert.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $NAME
[ext]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
EOF
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config "$TMP/cert.cnf" \
    -keyout "$TMP/key.pem" -out "$TMP/cert.pem" 2>/dev/null
  P12_ARGS=()
  openssl pkcs12 -help 2>&1 | grep -q -- "-legacy" && P12_ARGS+=(-legacy)
  openssl pkcs12 -export "${P12_ARGS[@]}" -inkey "$TMP/key.pem" -in "$TMP/cert.pem" \
    -name "$NAME" -out "$TMP/id.p12" -passout pass:"$PASS"
  security create-keychain -p "$PASS" "$KEYCHAIN"
  security set-keychain-settings "$KEYCHAIN"            # no auto-lock
  security import "$TMP/id.p12" -k "$KEYCHAIN" -P "$PASS" -T /usr/bin/codesign >/dev/null
  security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$PASS" "$KEYCHAIN" >/dev/null
fi

security unlock-keychain -p "$(cat "$SECRET")" "$KEYCHAIN"
# codesign looks identities up through the keychain search list.
if ! security list-keychains -d user | grep -q "wspr-dev.keychain-db"; then
  # shellcheck disable=SC2046
  security list-keychains -d user -s $(security list-keychains -d user | tr -d '"') "$KEYCHAIN"
fi
echo "$NAME"
