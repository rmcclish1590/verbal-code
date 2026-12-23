#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Paths, app-file vs user-data split, build and deploy steps shared with
# update.sh and uninstall.sh (MCC-193).
# shellcheck source=scripts/install-lib.sh
source "$SCRIPT_DIR/scripts/install-lib.sh"

check_release

# ── Python version check ──
info "Checking Python version..."
if ! command -v python3 &>/dev/null; then
    fail "python3 not found. Install Python 3.14+ first."
fi

PY_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 14 ]; }; then
    fail "Python 3.14+ required, found $PY_VERSION"
fi
ok "Python $PY_VERSION"

# ── Existing dictionary (MCC-200) ──
# Checked before anything is written. An existing dictionary is left
# exactly as it is and used; install never creates, resets or rewrites
# it. An unreadable one is reported, not repaired, and doesn't stop the
# install (the app then runs without it until it's fixed).
DICT_PATH=$(dictionary_path)
inspect_dictionary "$DICT_PATH"
case "$DICT_STATE" in
    ok)
        DICT_NOTE="$(describe_dictionary "$DICT_PATH")"
        ok "Existing dictionary found: $DICT_NOTE; it will be kept and used"
        ;;
    invalid)
        DICT_NOTE="${DICT_PATH/#$HOME/\~} could not be read ($DICT_PROBLEM)"
        warn "Existing dictionary $DICT_NOTE. It was left untouched;"
        warn "Verbal Code runs without it until you fix or delete the file."
        ;;
    *) DICT_NOTE="" ;;
esac

# ── System dependencies (APT_PACKAGES in scripts/install-lib.sh) ──
add_wayland_packages
install_missing_apt_packages

# ── Python venv ──
# A venv left on the Python an OS upgrade removed (MCC-217) is set aside
# and rebuilt; a failed install puts it back.
check_venv
PREVIOUS_VENV="$VC_DATA_DIR/venv.previous"
VENV_SET_ASIDE=false
INSTALL_DONE=false
restore_previous_venv() {
    local status=$?
    if [ "$status" -ne 0 ] && [ "$VENV_SET_ASIDE" = true ] && [ "$INSTALL_DONE" != true ]; then
        rm -rf "$VENV_DIR"
        mv "$PREVIOUS_VENV" "$VENV_DIR"
        warn "The install failed; the previous venv is back at ${VENV_DIR/#$HOME/\~}, unchanged."
    fi
    exit "$status"
}
case "$VENV_STATE" in
    healthy)
        info "Venv already exists at $VENV_DIR"
        "$PYTHON" -m pip install --upgrade pip --quiet
        ;;
    stale)
        warn "$VENV_STALE_NOTE Rebuilding it for Python $PY_VERSION."
        rm -rf "$PREVIOUS_VENV"
        mv "$VENV_DIR" "$PREVIOUS_VENV"
        VENV_SET_ASIDE=true
        trap restore_previous_venv EXIT
        info "Creating Python venv at $VENV_DIR..."
        create_venv
        ok "Venv created"
        ;;
    *)
        info "Creating Python venv at $VENV_DIR..."
        create_venv
        ok "Venv created"
        ;;
esac

# Older installs pulled in torch (~2 GB) for Silero VAD; nothing uses it now.
if "$PYTHON" -m pip show torch &>/dev/null; then
    info "Removing obsolete torch dependency (~2 GB)..."
    "$PYTHON" -m pip uninstall --quiet -y torch torchaudio 2>/dev/null || true
    ok "torch removed"
fi

# ── Build, then install the verbal-code package ──
# A failed build stops here, before anything is installed (MCC-132).
# Re-running the installer upgrades an existing venv; ./update.sh does the
# same with rollback and without the menus.
build_package "$SCRIPT_DIR"
info "Installing verbal-code and its dependencies in editable mode..."
deploy_package "$SCRIPT_DIR"
ok "verbal-code package installed"

# ── GPU ──
# transcribe.cpp (MCC-231): two wheels, hash-checked.
ensure_transcribe_cpp
# The Vulkan device it opens, recorded in the stamp (MCC-232).
detect_vulkan_device
if [ "$VULKAN_DEVICE" = none ]; then
    info "No Vulkan GPU found: Verbal Code runs on the CPU"
elif [ -n "$VULKAN_DEVICE" ]; then
    ok "Vulkan GPU for Parakeet: $VULKAN_DEVICE"
fi

# ── Config file ──
if [ ! -f "$CONFIG_DIR/config.yaml" ]; then
    info "Copying default config to $CONFIG_DIR/config.yaml"
    mkdir -p "$CONFIG_DIR"
    cp "$SCRIPT_DIR/config.yaml" "$CONFIG_DIR/config.yaml"
    ok "Config file created"
else
    ok "Config file already exists at $CONFIG_DIR/config.yaml"
fi

# ── Speech model ──
# Download the model now so the first dictation doesn't wait on it (MCC-130).
# A skipped or failed download happens on the app's first start instead.
MODEL=$("$PYTHON" -c 'import sys
from verbal_code.app import load_config
from verbal_code.retired import replace_engine
from verbal_code.transcriber import create_transcriber, current_selection
config = load_config(sys.argv[1])
replace_engine(config)
if not create_transcriber(config).is_model_downloaded():
    print(current_selection(config)[1])' "$CONFIG_DIR/config.yaml" 2>/dev/null) || MODEL=""
if [ -z "$MODEL" ]; then
    ok "Speech model already downloaded"
else
    echo ""
    # `|| true`: without a terminal, EOF takes the default.
    read -rp "Download the speech model $MODEL now (about 730 MB)? [Y/n]: " ANSWER || true
    case "${ANSWER:-y}" in
        [nN]*) info "Skipped: Verbal Code downloads the model when it first starts." ;;
        *)
            if "$PYTHON" -m verbal_code --config "$CONFIG_DIR/config.yaml" --download-model; then
                ok "Speech model ready"
            else
                warn "The model download did not finish; Verbal Code retries it on first start."
                warn "To retry now: verbal-code --download-model"
            fi
            ;;
    esac
fi
info "To type while you speak (needs a GPU), set stt.streaming_enabled: true in $CONFIG_DIR/config.yaml"

# ── Launcher, desktop entry and icon ──
info "Installing the launcher, desktop entry and icon..."
install_app_files "$SCRIPT_DIR"
ok "Launcher: $LAUNCHER"
ok "Desktop entry and icon installed"
write_stamp "$(source_version "$SCRIPT_DIR")" "$(source_commit "$SCRIPT_DIR")"
INSTALL_DONE=true
remove_rocm_files
warm_shaders
if [ "$VENV_SET_ASIDE" = true ]; then
    rm -rf "$PREVIOUS_VENV"
    ok "Rebuilt for Python $PY_VERSION; the old venv was removed"
fi

# ── PATH check ──
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *)
        warn "$HOME/.local/bin is not in your PATH"
        warn "Add this to your ~/.bashrc or ~/.profile:"
        warn "  export PATH=\"\$HOME/.local/bin:\$PATH\""
        ;;
esac

# ── Done ──
echo ""
ok "Verbal Code $(read_stamp version) ($(read_stamp commit)) installed successfully!"
VERDICT=$(doctor_verdict)
if [ -n "$VERDICT" ]; then
    info "GPU: $VERDICT (details: verbal-code --doctor)"
fi
echo ""
info "To run:  verbal-code"
info "To test: verbal-code --test-audio"
info "Update:  ./update.sh (keeps your config, dictionary and models)"
info "Config:  $CONFIG_DIR/config.yaml"
if [ "$DICT_STATE" = ok ]; then
    info "Dictionary: $DICT_NOTE (in use)"
elif [ "$DICT_STATE" = invalid ]; then
    warn "Dictionary: $DICT_NOTE; not in use until fixed"
fi
if is_wayland_session; then
    wayland_hints
else
    info "Wayland: log in to a Wayland session and run ./install.sh there once (it adds ydotool)."
fi
echo ""

if app_running; then
    warn "Verbal Code is running; restart it to pick up this update."
    echo ""
fi
