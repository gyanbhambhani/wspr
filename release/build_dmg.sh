#!/usr/bin/env bash
# Builds wspr-<version>.dmg (+ .sha256) in ./build.
#
# Unsigned by default (ad-hoc signed; users open it once with right-click → Open).
# Signed + notarized when these environment variables are set:
#   SIGN_IDENTITY   "Developer ID Application: Your Name (TEAMID)"  (in the keychain)
#   TEAM_ID         Apple Developer team id
#   ASC_KEY_ID, ASC_ISSUER_ID, ASC_KEY_PATH   App Store Connect API key for notarytool
#
# Usage: release/build_dmg.sh [version]     (default: MARKETING_VERSION from project.yml)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
VERSION="${1:-$(sed -n 's/.*MARKETING_VERSION: "\(.*\)"/\1/p' "$ROOT/mac/project.yml" | head -1)}"
VERSION="${VERSION#v}"
ARCHIVE="$BUILD/wspr.xcarchive"
STAGE="$BUILD/dmg-stage"
DMG="$BUILD/wspr-$VERSION.dmg"
SIGNED=0
if [[ -n "${SIGN_IDENTITY:-}" ]]; then SIGNED=1; fi
NOTARIZE=0
if [[ $SIGNED == 1 && -n "${ASC_KEY_ID:-}" && -n "${ASC_ISSUER_ID:-}" && -n "${ASC_KEY_PATH:-}" ]]; then NOTARIZE=1; fi

log() { printf '\033[1m==> %s\033[0m\n' "$*"; }

log "wspr $VERSION ($([[ $SIGNED == 1 ]] && echo "Developer ID signed" || echo unsigned)$([[ $NOTARIZE == 1 ]] && echo ", notarized"))"
make -C "$ROOT" project >/dev/null

log "Archiving"
rm -rf "$ARCHIVE"
SIGN_ARGS=(CODE_SIGN_IDENTITY=- CODE_SIGN_STYLE=Manual)
if [[ $SIGNED == 1 ]]; then
  SIGN_ARGS=(CODE_SIGN_IDENTITY="$SIGN_IDENTITY" CODE_SIGN_STYLE=Manual DEVELOPMENT_TEAM="${TEAM_ID:-}" OTHER_CODE_SIGN_FLAGS=--timestamp)
fi
xcodebuild -project "$ROOT/mac/wspr.xcodeproj" -scheme Wspr -configuration Release \
  -destination 'generic/platform=macOS' ARCHS=arm64 \
  -archivePath "$ARCHIVE" -derivedDataPath "$BUILD/DerivedData" \
  MARKETING_VERSION="$VERSION" ENABLE_HARDENED_RUNTIME=YES "${SIGN_ARGS[@]}" archive | grep -E "error|warning: |ARCHIVE" || true
APP_SRC="$ARCHIVE/Products/Applications/wspr.app"
[[ -d "$APP_SRC" ]] || { echo "error: archive failed"; exit 1; }

rm -rf "$STAGE" && mkdir -p "$STAGE"
if [[ $SIGNED == 1 ]]; then
  log "Exporting with Developer ID"
  cat > "$BUILD/ExportOptions.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>developer-id</string>
  <key>teamID</key><string>${TEAM_ID:-}</string>
  <key>signingStyle</key><string>manual</string>
  <key>signingCertificate</key><string>Developer ID Application</string>
</dict></plist>
PLIST
  xcodebuild -exportArchive -archivePath "$ARCHIVE" -exportOptionsPlist "$BUILD/ExportOptions.plist" -exportPath "$BUILD/export" | grep -E "error|EXPORT" || true
  cp -R "$BUILD/export/wspr.app" "$STAGE/"
else
  cp -R "$APP_SRC" "$STAGE/"
  codesign --force --deep --sign - --options runtime \
    --entitlements "$ROOT/mac/Wspr/Wspr.entitlements" "$STAGE/wspr.app"
  cat > "$STAGE/If macOS blocks wspr.txt" <<'TXT'
This build of wspr isn't signed with an Apple Developer ID yet, so macOS asks
before opening it the first time:

  1. Drag wspr to Applications.
  2. In Applications, right-click (or Control-click) wspr and choose Open.
  3. Click Open in the dialog.

You only need to do this once. Please don't turn off Gatekeeper.
On macOS 15 and later, if there's no Open button: try to open wspr once, then go to
System Settings > Privacy & Security and click "Open Anyway" next to wspr.
TXT
fi
codesign --verify --deep --strict "$STAGE/wspr.app"

notarize() {
  xcrun notarytool submit "$1" --key "$ASC_KEY_PATH" --key-id "$ASC_KEY_ID" --issuer "$ASC_ISSUER_ID" --wait
}

if [[ $NOTARIZE == 1 ]]; then
  log "Notarizing app"
  ditto -c -k --keepParent "$STAGE/wspr.app" "$BUILD/wspr-notarize.zip"
  notarize "$BUILD/wspr-notarize.zip"
  xcrun stapler staple "$STAGE/wspr.app"
fi

log "Building DMG"
ln -s /Applications "$STAGE/Applications"
mkdir -p "$STAGE/.background"
cp "$ROOT/release/dmg_background.png" "$STAGE/.background/background.png"
cp "$ROOT/release/dmg_background@2x.png" "$STAGE/.background/background@2x.png"
RW="$BUILD/wspr-rw.dmg"
rm -f "$RW" "$DMG"
hdiutil create -quiet -volname "wspr" -srcfolder "$STAGE" -fs HFS+ -format UDRW -ov "$RW"
DEV=$(hdiutil attach -readwrite -noverify -noautoopen "$RW" | awk '/Apple_HFS/ {print $1}')
VOL="/Volumes/wspr"
# Finder layout (best effort: needs a GUI session; CI may skip it).
osascript <<OSA || echo "warning: Finder layout skipped"
tell application "Finder"
  tell disk "wspr"
    open
    set current view of container window to icon view
    set toolbar visible of container window to false
    set statusbar visible of container window to false
    set the bounds of container window to {200, 120, 860, 520}
    set opts to the icon view options of container window
    set arrangement of opts to not arranged
    set icon size of opts to 112
    set background picture of opts to file ".background:background.png"
    set position of item "wspr.app" of container window to {180, 200}
    set position of item "Applications" of container window to {480, 200}
    try
      set position of item "If macOS blocks wspr.txt" of container window to {330, 340}
    end try
    close
    open
    update without registering applications
    delay 1
    close
  end tell
end tell
OSA
sync
hdiutil detach -quiet "$DEV" || hdiutil detach -force -quiet "$DEV"
hdiutil convert -quiet "$RW" -format UDZO -imagekey zlib-level=9 -o "$DMG"
rm -f "$RW"

if [[ $SIGNED == 1 ]]; then
  codesign --force --sign "$SIGN_IDENTITY" --timestamp "$DMG"
fi
if [[ $NOTARIZE == 1 ]]; then
  log "Notarizing DMG"
  notarize "$DMG"
  xcrun stapler staple "$DMG"
fi

(cd "$BUILD" && shasum -a 256 "$(basename "$DMG")" > "$(basename "$DMG").sha256")
log "Done: $DMG"
cat "$DMG.sha256"
