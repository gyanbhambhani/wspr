# wspr build entry points. Run `make help`.
SHELL := /bin/bash
.DEFAULT_GOAL := help

ROOT        := $(CURDIR)
BUILD       := $(ROOT)/build
DERIVED     := $(BUILD)/DerivedData
PROJECT     := mac/wspr.xcodeproj
LOGGER_ID   := io.github.gyanbhambhani.wspr.logger

XCODEGEN_VERSION := 2.49.0
XCODEGEN_SHA256  := ae5598b33a19ad1e23e775d6648f97375c3529c970905f489358a21055b65e53
XCODEGEN_LOCAL   := $(BUILD)/tools/xcodegen/bin/xcodegen
XCODEGEN         := $(shell command -v xcodegen 2>/dev/null || echo $(XCODEGEN_LOCAL))

.PHONY: help
help:
	@echo "make app          Build wspr.app (the menu-bar dictation app) into ./build"
	@echo "make install      Build wspr.app, install it as /Applications/wspr.app (the one copy to use), reset its Accessibility grant"
	@echo "make run          make install, then open /Applications/wspr.app"
	@echo "make logger       Build the research logger (WsprLogger.app) into ./build"
	@echo "make asr-eval     Build the wspr-asr-eval CLI used by ml/scripts/eval_asr.py"
	@echo "make run-logger   Build, point its data folder at ./data/sessions, and open it"
	@echo "make dev          make app + Python research env (uv) + synthetic-data smoke tests"
	@echo "make test         Swift tests + Python tests"
	@echo "make dmg          Release DMG into ./build (unsigned unless signing env vars are set; see RELEASING.md)"
	@echo "make clean        Remove ./build and the generated Xcode project"

.PHONY: check-xcode
check-xcode:
	@xcode-select -p >/dev/null 2>&1 || { echo "error: Xcode command-line tools not found. Install Xcode from the App Store, then run: xcode-select --install"; exit 1; }
	@xcodebuild -version >/dev/null 2>&1 || { echo "error: xcodebuild is not usable. Open Xcode once to accept the license, or run: sudo xcodebuild -license accept && xcodebuild -runFirstLaunch"; exit 1; }

$(XCODEGEN_LOCAL):
	@echo "XcodeGen not installed; fetching pinned $(XCODEGEN_VERSION) into build/tools"
	@mkdir -p $(BUILD)/tools
	@curl -fsSL -o $(BUILD)/tools/xcodegen.zip https://github.com/yonaskolb/XcodeGen/releases/download/$(XCODEGEN_VERSION)/xcodegen.zip
	@echo "$(XCODEGEN_SHA256)  $(BUILD)/tools/xcodegen.zip" | shasum -a 256 -c - >/dev/null || { echo "error: XcodeGen checksum mismatch"; rm -f $(BUILD)/tools/xcodegen.zip; exit 1; }
	@cd $(BUILD)/tools && unzip -qo xcodegen.zip && rm xcodegen.zip

.PHONY: project
project: check-xcode $(if $(shell command -v xcodegen 2>/dev/null),,$(XCODEGEN_LOCAL))
	@cd mac && $(XCODEGEN) generate --quiet

# Local builds are re-signed with a stable self-signed identity (created once by
# release/dev_signing.sh) so macOS keeps Accessibility/Motion/Mic grants across
# rebuilds. Set ADHOC=1 to skip. Release DMGs are signed by release/build_dmg.sh.
define devsign
if [ -z "$(ADHOC)" ] && ID=$$(release/dev_signing.sh 2>/dev/null); then \
  codesign --force --deep --options runtime --entitlements $(2) -s "$$ID" $(1) 2>/dev/null \
  && echo "Signed with \"$$ID\" (permission grants persist across rebuilds)"; \
else echo "Ad-hoc signed (permission grants reset on every rebuild)"; fi
endef

.PHONY: logger
logger: project
	@set -o pipefail; xcodebuild -project $(PROJECT) -scheme WsprLogger -configuration Release \
		-derivedDataPath $(DERIVED) CODE_SIGN_IDENTITY=- build | grep -E "error|warning: |BUILD" || true
	@test -d "$(DERIVED)/Build/Products/Release/WsprLogger.app" || { echo "error: build failed; rerun without the filter: xcodebuild -project $(PROJECT) -scheme WsprLogger build"; exit 1; }
	@rm -rf $(BUILD)/WsprLogger.app && cp -R "$(DERIVED)/Build/Products/Release/WsprLogger.app" $(BUILD)/
	@$(call devsign,$(BUILD)/WsprLogger.app,mac/WsprLogger/WsprLogger.entitlements)
	@echo "Built $(BUILD)/WsprLogger.app"

.PHONY: app
app: project
	@set -o pipefail; xcodebuild -project $(PROJECT) -scheme Wspr -configuration Release \
		-derivedDataPath $(DERIVED) CODE_SIGN_IDENTITY=- build | grep -E "error|warning: |BUILD" || true
	@test -d "$(DERIVED)/Build/Products/Release/wspr.app" || { echo "error: build failed; rerun without the filter: xcodebuild -project $(PROJECT) -scheme Wspr build"; exit 1; }
	@rm -rf $(BUILD)/wspr.app && cp -R "$(DERIVED)/Build/Products/Release/wspr.app" $(BUILD)/
	@$(call devsign,$(BUILD)/wspr.app,mac/Wspr/Wspr.entitlements)
	@echo "Built $(BUILD)/wspr.app"

APP_ID      := io.github.gyanbhambhani.wspr

# Installs the single copy to use. Ad-hoc builds get a new signature each time, which
# silently voids the old Accessibility grant, so for those the stale entry is cleared.
.PHONY: install
install: app
	@pkill -x wspr 2>/dev/null; sleep 0.5; true
	@rm -rf /Applications/wspr.app && ditto $(BUILD)/wspr.app /Applications/wspr.app
	@if codesign -dv /Applications/wspr.app 2>&1 | grep -q "Signature=adhoc"; then \
	  for s in Accessibility ListenEvent PostEvent; do tccutil reset $$s $(APP_ID) >/dev/null 2>&1; done; \
	  echo "Ad-hoc build: reset the stale Accessibility grant; grant it again on launch."; fi
	@echo "Installed /Applications/wspr.app"

.PHONY: run
run: install
	@open /Applications/wspr.app

.PHONY: asr-eval
asr-eval: check-xcode
	@cd mac/WsprCore && swift build -c release --product wspr-asr-eval
	@echo "Built mac/WsprCore/.build/release/wspr-asr-eval"

.PHONY: run-logger
run-logger: logger
	@mkdir -p $(ROOT)/data/sessions
	@defaults write $(LOGGER_ID) dataDir "$(ROOT)/data/sessions"
	@open $(BUILD)/WsprLogger.app

.PHONY: check-uv
check-uv:
	@command -v uv >/dev/null 2>&1 || { echo "error: uv not found. Install it: brew install uv  (or see https://docs.astral.sh/uv/)"; exit 1; }

.PHONY: dev
dev: app logger check-uv
	@cd ml && uv sync --quiet && uv run --quiet pytest -q

.PHONY: test
test: check-xcode check-uv
	@set -o pipefail; cd mac/WsprCore && swift test 2>&1 | grep -E "error:|failed|Executed [0-9]+ tests" | tail -2
	@cd ml && uv run --quiet pytest -q

.PHONY: dmg
dmg: check-xcode
	@release/build_dmg.sh $(VERSION)

.PHONY: clean
clean:
	rm -rf $(BUILD) $(PROJECT)
