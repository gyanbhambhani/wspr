# Releasing wspr

Push a tag and GitHub Actions builds the DMG and attaches it to a GitHub Release:

```sh
git tag v0.1.0
git push origin v0.1.0
```

`.github/workflows/release.yml` runs `release/build_dmg.sh` on a macOS runner and
uploads `wspr-<version>.dmg` and `wspr-<version>.dmg.sha256`.

Build the same DMG locally with `make dmg` (or `make dmg VERSION=0.1.0`).

## Unsigned releases (current)

With no signing secrets configured, the app is ad-hoc signed with the hardened runtime.
The DMG includes "If macOS blocks wspr.txt", and the README explains the one-time
right-click → Open step. Never tell users to disable Gatekeeper.

## Signed and notarized releases

You need a paid Apple Developer Program membership. Create these **repository secrets**
(Settings → Secrets and variables → Actions):

| Secret | What it is | How to get it |
|---|---|---|
| `MACOS_CERT_P12` | Developer ID Application certificate + private key, base64 | Keychain Access → export the "Developer ID Application" identity as .p12, then `base64 -i cert.p12 \| pbcopy` |
| `MACOS_CERT_PASSWORD` | Password you set when exporting the .p12 | |
| `SIGN_IDENTITY` | Full identity name | `security find-identity -v -p codesigning`, e.g. `Developer ID Application: Jane Doe (ABCDE12345)` |
| `TEAM_ID` | 10-character team id | developer.apple.com → Membership |
| `ASC_KEY_P8` | App Store Connect API key (.p8), base64 | App Store Connect → Users and Access → Integrations → Keys (role: Developer), then `base64 -i AuthKey_XXXX.p8 \| pbcopy` |
| `ASC_KEY_ID` | Key id of that API key | Shown next to the key |
| `ASC_ISSUER_ID` | Issuer id | Shown above the keys list |

When `SIGN_IDENTITY` is set, the script exports with Developer ID. When the three
`ASC_*` values are also set, it notarizes and staples both the app and the DMG.
Locally, export the same variables, with `ASC_KEY_PATH` pointing at the .p8 file.

## Checklist

1. Bump `MARKETING_VERSION` in `mac/project.yml` (the tag also overrides it).
2. `make test`
3. If a motion model is trained, export it into `mac/Models/` (`ml/scripts/export_coreml.py`).
4. Tag and push.
5. On a second Mac: download the DMG, check the SHA-256, install, launch.

Auto-update (Sparkle) is not included yet.
