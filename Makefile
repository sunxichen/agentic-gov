SHELL := /bin/bash

PYTHON ?= python3

# Offline sync defaults. Override at invocation time, e.g.:
#   make sync PROFILE=cuda PAIR=dev1-cuda ROLE=dev1 OTHER=cuda \
#     REMOTE_MANIFEST=.sync-inbox/cuda.cuda.manifest.jsonl
PROFILE ?= cuda
PAIR ?= dev1-cuda
ROLE ?= dev1
OTHER ?= cuda

IGNORE_FILES ?= .syncignore.common .syncignore.$(PROFILE)
IGNORE_ARGS := $(foreach f,$(IGNORE_FILES),--ignore $(f))
# Optional repository-relative paths to scan, e.g.:
#   INCLUDE_PATHS="phase6/runs/important_run_20260629"
INCLUDE_PATHS ?=
INCLUDE_ARGS := $(foreach p,$(INCLUDE_PATHS),--include-path $(p))

SYNC_DIR ?= .sync
INBOX_DIR ?= .sync-inbox
STATE_DIR ?= .sync-state
DIFF_ROOT ?= .sync-diff
PACKAGE_ROOT ?= .sync-packages

LOCAL_MANIFEST ?= $(SYNC_DIR)/$(ROLE).$(PROFILE).manifest.jsonl
REMOTE_MANIFEST ?= $(INBOX_DIR)/$(OTHER).$(PROFILE).manifest.jsonl
BASE ?= $(STATE_DIR)/last-sync-$(PAIR).jsonl
DIFF_DIR ?= $(DIFF_ROOT)/$(PAIR)
PACKAGE_DIR ?= $(PACKAGE_ROOT)/$(PAIR)
LIST ?= $(DIFF_DIR)/copy_$(ROLE)_to_$(OTHER).txt
PKG ?= $(PACKAGE_DIR)/$(ROLE)-to-$(OTHER).tgz

.PHONY: help sync-help sync-show sync sync-manifest sync-diff sync-pack-to-other sync-pack-from-list sync-apply-package sync-mark-synced sync-delete-preview sync-clean-generated

help: sync-help

sync-help:
	@echo "Offline sync targets:"
	@echo "  make sync-manifest      Generate this machine's manifest"
	@echo "  make sync               Generate local manifest + compare against REMOTE_MANIFEST"
	@echo "  make sync-diff          Same as sync"
	@echo "  make sync-pack-to-other Package files listed in copy_$(ROLE)_to_$(OTHER).txt"
	@echo "  make sync-pack-from-list LIST=path/to/list.txt PKG=out.tgz"
	@echo "  make sync-apply-package PKG=package.tgz"
	@echo "  make sync-mark-synced   Regenerate BASE after you confirmed sync is complete"
	@echo "  make sync PROFILE=cuda-run INCLUDE_PATHS=phase6/runs/<important-run>"
	@echo "  make sync-delete-preview"
	@echo ""
	@echo "Common variables:"
	@echo "  PROFILE=$(PROFILE) PAIR=$(PAIR) ROLE=$(ROLE) OTHER=$(OTHER)"
	@echo "  REMOTE_MANIFEST=$(REMOTE_MANIFEST)"
	@echo "  INCLUDE_PATHS=$(INCLUDE_PATHS)"
	@echo "  BASE=$(BASE)"
	@echo ""
	@echo "Examples:"
	@echo "  make sync PROFILE=cuda PAIR=dev1-cuda ROLE=dev1 OTHER=cuda"
	@echo "  make sync PROFILE=dev2 PAIR=dev1-dev2 ROLE=dev1 OTHER=dev2"
	@echo "  make sync-pack-to-other ROLE=dev1 OTHER=cuda PAIR=dev1-cuda"
	@echo "  make sync-mark-synced PROFILE=cuda PAIR=dev1-cuda"

sync-show:
	@echo "PYTHON=$(PYTHON)"
	@echo "PROFILE=$(PROFILE)"
	@echo "PAIR=$(PAIR)"
	@echo "ROLE=$(ROLE)"
	@echo "OTHER=$(OTHER)"
	@echo "IGNORE_FILES=$(IGNORE_FILES)"
	@echo "INCLUDE_PATHS=$(INCLUDE_PATHS)"
	@echo "LOCAL_MANIFEST=$(LOCAL_MANIFEST)"
	@echo "REMOTE_MANIFEST=$(REMOTE_MANIFEST)"
	@echo "BASE=$(BASE)"
	@echo "DIFF_DIR=$(DIFF_DIR)"
	@echo "LIST=$(LIST)"
	@echo "PKG=$(PKG)"

sync-manifest:
	@mkdir -p "$(SYNC_DIR)" "$(INBOX_DIR)" "$(STATE_DIR)" "$(DIFF_DIR)" "$(PACKAGE_DIR)"
	$(PYTHON) scripts/offline_sync_manifest.py --root . $(IGNORE_ARGS) $(INCLUDE_ARGS) -o "$(LOCAL_MANIFEST)"
	@echo "wrote $(LOCAL_MANIFEST)"
	@echo "Copy this file to the other machine if it needs to compare against $(ROLE)."

sync sync-diff: sync-manifest
	@if [ ! -f "$(REMOTE_MANIFEST)" ]; then \
		echo "ERROR: missing REMOTE_MANIFEST=$(REMOTE_MANIFEST)" >&2; \
		echo "Put the other machine's manifest there, or override REMOTE_MANIFEST=..." >&2; \
		exit 2; \
	fi
	@base_arg=""; \
	if [ -f "$(BASE)" ]; then \
		base_arg="--base $(BASE)"; \
	else \
		echo "WARNING: BASE not found: $(BASE)"; \
		echo "         comparing without base; direction cannot be inferred reliably."; \
	fi; \
	$(PYTHON) scripts/offline_sync_compare.py \
		--left "$(LOCAL_MANIFEST)" \
		--right "$(REMOTE_MANIFEST)" \
		$$base_arg \
		--left-name "$(ROLE)" \
		--right-name "$(OTHER)" \
		--out "$(DIFF_DIR)"
	@echo ""
	@echo "Next: inspect $(DIFF_DIR)/"
	@echo "  copy_$(ROLE)_to_$(OTHER).txt       package on this machine with: make sync-pack-to-other"
	@echo "  copy_$(OTHER)_to_$(ROLE).txt       send list to $(OTHER), package there, bring package back"
	@echo "  conflicts.txt                      manually resolve before mark-synced"

sync-pack-to-other:
	@mkdir -p "$(PACKAGE_DIR)"
	@if [ ! -f "$(LIST)" ]; then \
		echo "ERROR: missing LIST=$(LIST)" >&2; \
		exit 2; \
	fi
	@if [ ! -s "$(LIST)" ]; then \
		echo "No files to package: $(LIST) is empty"; \
		exit 0; \
	fi
	COPYFILE_DISABLE=1 tar -czf "$(PKG)" -T "$(LIST)"
	@echo "wrote $(PKG)"
	@echo "Manual next step: copy $(PKG) to $(OTHER), then run: make sync-apply-package PKG=<that-package>"

sync-pack-from-list:
	@mkdir -p "$(dir $(PKG))"
	@if [ ! -f "$(LIST)" ]; then \
		echo "ERROR: missing LIST=$(LIST)" >&2; \
		exit 2; \
	fi
	@if [ ! -s "$(LIST)" ]; then \
		echo "No files to package: $(LIST) is empty"; \
		exit 0; \
	fi
	COPYFILE_DISABLE=1 tar -czf "$(PKG)" -T "$(LIST)"
	@echo "wrote $(PKG)"

sync-apply-package:
	@if [ ! -f "$(PKG)" ]; then \
		echo "ERROR: missing PKG=$(PKG)" >&2; \
		echo "Override it: make sync-apply-package PKG=/path/to/package.tgz" >&2; \
		exit 2; \
	fi
	tar -xzf "$(PKG)"
	@echo "applied $(PKG) into repository root"

sync-delete-preview:
	@echo "Delete lists under $(DIFF_DIR):"
	@for f in "$(DIFF_DIR)"/delete_on_*.txt; do \
		[ -e "$$f" ] || continue; \
		echo "--- $$f"; \
		cat "$$f"; \
	done

sync-mark-synced:
	@mkdir -p "$(STATE_DIR)"
	$(PYTHON) scripts/offline_sync_manifest.py --root . $(IGNORE_ARGS) $(INCLUDE_ARGS) -o "$(BASE)"
	@echo "updated $(BASE)"
	@echo "Copy this BASE file to the other machine(s) that participate in pair $(PAIR)."
	@echo "Only run this after packages/deletes/conflicts are fully applied and verified."

sync-clean-generated:
	rm -rf "$(SYNC_DIR)" "$(DIFF_ROOT)" "$(PACKAGE_ROOT)"
	@echo "removed generated manifests/diffs/packages, kept $(STATE_DIR)"
