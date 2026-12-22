#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Paths, app-file vs user-data split, build and deploy steps shared with
# update.sh and uninstall.sh (MCC-193).
# shellcheck source=scripts/install-lib.sh
source "$SCRIPT_DIR/scripts/install-lib.sh"

# ── Python version check ──
info "Checking Python version..."
if ! command -v python3 &>/dev/null; then
    fail "python3 not found. Install Python 3.10+ first."
fi

PY_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    fail "Python 3.10+ required, found $PY_VERSION"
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
add_indicator_package
add_wayland_packages
install_missing_apt_packages

# ── Python venv ──
# A venv left on the Python an OS upgrade removed (MCC-217) is set aside
# and rebuilt: its extras become the menu's default below, and a failed
# install puts it back.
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
        PREVIOUS_EXTRAS=$(detect_extras)
        "$PYTHON" -m pip install --upgrade pip --quiet
        ;;
    stale)
        warn "$VENV_STALE_NOTE Rebuilding it for Python $PY_VERSION."
        PREVIOUS_EXTRAS=$(detect_extras)
        rm -rf "$PREVIOUS_VENV"
        mv "$VENV_DIR" "$PREVIOUS_VENV"
        VENV_SET_ASIDE=true
        trap restore_previous_venv EXIT
        info "Creating Python venv at $VENV_DIR..."
        create_venv
        ok "Venv created"
        ;;
    *)
        PREVIOUS_EXTRAS=""
        info "Creating Python venv at $VENV_DIR..."
        create_venv
        ok "Venv created"
        ;;
esac

# ── Optional STT engines ──
# parakeet, sherpa and whisper are core dependencies in pyproject.toml and
# are always installed; only moonshine and vosk are extras.
echo ""
info "Parakeet, sherpa-onnx and faster-whisper engines are always installed."
info "Choose optional extra engine(s):"
echo "  1) none (recommended)"
echo "  2) moonshine (fast English-only, CPU/onnxruntime, no torch)"
echo "  3) vosk (lightweight streaming, ~40MB, lower accuracy)"
echo "  4) both"
echo ""
# Enter keeps the extras already installed.
case "$PREVIOUS_EXTRAS" in
    "[moonshine]") EXTRAS_DEFAULT=2 ;;
    "[vosk]") EXTRAS_DEFAULT=3 ;;
    "[moonshine,vosk]") EXTRAS_DEFAULT=4 ;;
    *) EXTRAS_DEFAULT=1 ;;
esac
# `|| true`: with no terminal, EOF takes the default, as Enter does.
read -rp "Enter choice [$EXTRAS_DEFAULT]: " STT_CHOICE || true
STT_CHOICE="${STT_CHOICE:-$EXTRAS_DEFAULT}"

case "$STT_CHOICE" in
    1) EXTRAS="" ;;
    2) EXTRAS="[moonshine]" ;;
    3) EXTRAS="[vosk]" ;;
    4) EXTRAS="[moonshine,vosk]" ;;
    *)
        warn "Invalid choice, installing no extra engines"
        EXTRAS=""
        ;;
esac
EXTRAS=$(installable_extras "$SCRIPT_DIR" "$EXTRAS")

# Older installs pulled in torch (~2 GB) for Silero VAD; faster-whisper's
# bundled ONNX VAD replaced it, so reclaim the space on upgrade.
if "$PYTHON" -m pip show torch &>/dev/null; then
    info "Removing obsolete torch dependency (~2 GB)..."
    "$PYTHON" -m pip uninstall --quiet -y torch torchaudio 2>/dev/null || true
    ok "torch removed"
fi

# ── Build, then install the verbal-code package ──
# A failed build stops here, before anything is installed (MCC-132).
# Re-running the installer upgrades an existing venv; ./update.sh does the
# same with rollback and without the menus.
build_package "$SCRIPT_DIR" "$EXTRAS"
info "Installing verbal-code and its dependencies in editable mode..."
deploy_package "$SCRIPT_DIR" "$EXTRAS"
ok "verbal-code package installed${EXTRAS:+ with extras $EXTRAS}"

# ── GPU detection ──
# Whisper's GPU backend (MCC-195) is only detected here, for the menu;
# VERBAL_CODE_GPU_BACKEND=rocm|cuda|cpu overrides it. It is installed after
# the model choice, and only when Whisper is the engine (MCC-252): Parakeet
# on Vulkan needs none of it.
detect_gpu_backend
# Parakeet on Vulkan (MCC-231): two wheels, hash-checked; never fatal.
ensure_transcribe_cpp
# The Vulkan device it opens, recorded in the stamp (MCC-232).
detect_vulkan_device
if [ -n "$VULKAN_DEVICE" ]; then
    ok "Vulkan GPU for Parakeet: $VULKAN_DEVICE"
fi

# ── Config file ──
CONFIG_CREATED=false
if [ ! -f "$CONFIG_DIR/config.yaml" ]; then
    info "Copying default config to $CONFIG_DIR/config.yaml"
    mkdir -p "$CONFIG_DIR"
    cp "$SCRIPT_DIR/config.yaml" "$CONFIG_DIR/config.yaml"
    CONFIG_CREATED=true
    ok "Config file created"
else
    ok "Config file already exists at $CONFIG_DIR/config.yaml"
fi

# ── Speech model ──
# Download the model now so the first dictation doesn't wait on it (MCC-130).
# A fresh install defaults to Parakeet on the GPU when a usable Vulkan GPU
# was found (option 8, MCC-252), else to Parakeet v2 on the CPU; on a
# re-run, Enter keeps whatever the config already selects. A skipped or
# failed download happens on the app's first start instead.
CURRENT_MODEL=$("$PYTHON" -c 'import sys
from verbal_code.app import load_config
from verbal_code.transcriber import current_selection
print(*current_selection(load_config(sys.argv[1])))' "$CONFIG_DIR/config.yaml")
HAVE_GPU=false
if [ "$GPU_BACKEND" = rocm ] || [ "$GPU_BACKEND" = cuda ]; then
    HAVE_GPU=true
fi
GPU_WHISPER_MODEL=${GPU_WHISPER_MODEL:-distil-small.en}
if [ "$GPU_WHISPER_MODEL" = large-v3-turbo ]; then
    GPU_MODEL_NOTE="most accurate, multilingual (~1.6 GB)"
else
    GPU_MODEL_NOTE="fast English (~330 MB)"
fi
# Parakeet on the GPU through Vulkan (MCC-231): offered when a Vulkan GPU
# was found with the loader and Mesa's drivers in place (MCC-232). With
# either package missing it is offered on the CPU fallback only (MCC-233):
# the engine runs Parakeet on the CPU until the package is installed.
HAVE_TCPP=false
if [ -n "$VULKAN_MISSING" ]; then
    HAVE_TCPP=cpu
elif [ -n "$VULKAN_DEVICE" ]; then
    HAVE_TCPP=true
fi
if [ "$HAVE_TCPP" = true ]; then
    RECOMMENDED=8
    PARAKEET_NOTE="~660 MB"
else
    RECOMMENDED=1
    PARAKEET_NOTE="~660 MB, recommended"
fi
MODEL_DEFAULT=$RECOMMENDED
if [ "$CONFIG_CREATED" != true ]; then
    MODEL_DEFAULT=5
fi

echo ""
info "Choose the speech-to-text model to download now:"
echo "  1) Parakeet TDT 0.6B v2  - English, most accurate on the CPU ($PARAKEET_NOTE)"
echo "  2) Parakeet TDT 0.6B v3  - English + 24 European languages (~670 MB)"
echo "  3) Parakeet TDT-CTC 110M - English, featherweight for slower CPUs (~140 MB)"
echo "  4) Another engine or model (sherpa-onnx live streaming, whisper, ...)"
echo "  5) Keep the current selection ($CURRENT_MODEL)"
echo "  6) Skip the download (it happens on the app's first start)"
# Appended, so 1-6 keep their meaning for piped installs (MCC-197).
if [ "$HAVE_GPU" = true ]; then
    echo "  7) Whisper $GPU_WHISPER_MODEL on your GPU ($GPU_BACKEND) - $GPU_MODEL_NOTE"
fi
if [ "$HAVE_TCPP" = true ]; then
    echo "  8) Parakeet TDT 0.6B v2 on your GPU (Vulkan) - English, fastest, least RAM (~730 MB, recommended; uses ~180 MB RAM, ~0.7 GB VRAM)"
elif [ "$HAVE_TCPP" = cpu ]; then
    echo "  8) Parakeet TDT 0.6B v2 on the GPU (Vulkan) - runs on the CPU until you install $VULKAN_MISSING (~730 MB)"
fi
echo ""
# `|| true`: a piped install (e.g. `echo 1 | ./install.sh`) hits EOF here
# and takes the default rather than aborting under `set -e`.
read -rp "Enter choice [$MODEL_DEFAULT]: " MODEL_CHOICE || true
MODEL_CHOICE="${MODEL_CHOICE:-$MODEL_DEFAULT}"

MODEL_ARGS=()
DOWNLOAD=true
case "$MODEL_CHOICE" in
    1) MODEL_ARGS=(--set-model parakeet nemo-parakeet-tdt-0.6b-v2) ;;
    2) MODEL_ARGS=(--set-model parakeet nemo-parakeet-tdt-0.6b-v3) ;;
    3) MODEL_ARGS=(--set-model parakeet nemo-parakeet-tdt_ctc-110m) ;;
    4)
        mapfile -t OTHER_MODELS < <("$PYTHON" -m verbal_code --list-models \
            | grep -v -e '^parakeet ' -e '^transcribe_cpp ')
        echo ""
        for i in "${!OTHER_MODELS[@]}"; do
            echo "  $((i + 1))) ${OTHER_MODELS[$i]}"
        done
        read -rp "Enter choice: " OTHER_CHOICE || true
        if [[ "$OTHER_CHOICE" =~ ^[0-9]+$ ]] \
            && [ "$OTHER_CHOICE" -ge 1 ] && [ "$OTHER_CHOICE" -le ${#OTHER_MODELS[@]} ]; then
            read -r OTHER_ENGINE OTHER_MODEL <<< "${OTHER_MODELS[$((OTHER_CHOICE - 1))]}"
            MODEL_ARGS=(--set-model "$OTHER_ENGINE" "$OTHER_MODEL")
            if [ "$OTHER_ENGINE" = sherpa ] || [ "$OTHER_ENGINE" = vosk ]; then
                info "To type while you speak, set stt.streaming_enabled: true in $CONFIG_DIR/config.yaml"
            fi
        else
            warn "Invalid choice, keeping the current selection ($CURRENT_MODEL)"
        fi
        ;;
    5) ;;
    6)
        DOWNLOAD=false
        # Nothing was chosen before: the recommended model downloads later.
        if [ "$CONFIG_CREATED" = true ] && [ "$RECOMMENDED" = 8 ]; then
            MODEL_ARGS=(--set-model transcribe_cpp parakeet-tdt-0.6b-v2)
        fi
        ;;
    7)
        if [ "$HAVE_GPU" = true ]; then
            MODEL_ARGS=(--set-model whisper "$GPU_WHISPER_MODEL" --whisper-gpu)
        else
            warn "Invalid choice, keeping the current selection ($CURRENT_MODEL)"
        fi
        ;;
    8)
        if [ "$HAVE_TCPP" != false ]; then
            MODEL_ARGS=(--set-model transcribe_cpp parakeet-tdt-0.6b-v2)
        else
            warn "Invalid choice, keeping the current selection ($CURRENT_MODEL)"
        fi
        ;;
    *) warn "Invalid choice, keeping the current selection ($CURRENT_MODEL)" ;;
esac

# ── Whisper's GPU backend (MCC-195, MCC-252) ──
# The ROCm downloads (a 277 MB wheel archive, and 1.4 GB of AMD libraries on
# some cards) only when Whisper is the engine, or when an earlier install
# already has them. Everyone else keeps PyPI's CTranslate2.
if [ ${#MODEL_ARGS[@]} -gt 0 ]; then
    SELECTED_ENGINE=${MODEL_ARGS[1]}
else
    SELECTED_ENGINE=${CURRENT_MODEL%% *}
fi
WHISPER_BACKEND=$GPU_BACKEND
if [ "$GPU_BACKEND" = rocm ] && [ "$SELECTED_ENGINE" != whisper ] \
    && [ "$(read_stamp gpu_backend)" != rocm ]; then
    WHISPER_BACKEND=cpu
fi
describe_gpu() {
    cd / || return 0
    "$PYTHON" -m verbal_code.ct2_backend describe 2>/dev/null || true
}
if [ "$SELECTED_ENGINE" = whisper ]; then
    mapfile -t GPU_DESCRIPTION < <(describe_gpu)
    if [ "$GPU_BACKEND" != cpu ]; then
        ok "${GPU_DESCRIPTION[0]:-GPU found}"
    elif [ -n "${GPU_DESCRIPTION[1]:-}" ]; then
        # A GPU without a working runtime: one actionable line.
        warn "${GPU_DESCRIPTION[1]}"
    fi
fi
install_ct2_backend "$WHISPER_BACKEND"
if [ "$CT2_BACKEND" = rocm ]; then
    ensure_rocm_sdk
fi

if [ "$DOWNLOAD" != true ] && [ ${#MODEL_ARGS[@]} -gt 0 ]; then
    "$PYTHON" -m verbal_code "${MODEL_ARGS[@]}" \
        || warn "Could not save the model choice; pick one in the tray's Model menu."
fi
if [ "$DOWNLOAD" = true ]; then
    if "$PYTHON" -m verbal_code "${MODEL_ARGS[@]}" --download-model; then
        ok "Speech model ready"
    else
        warn "The model download did not finish; Verbal Code retries it on first start."
        warn "To retry now: verbal-code --download-model"
    fi
fi

# ── Launcher, desktop entry and icon ──
info "Installing the launcher, desktop entry and icon..."
install_app_files "$SCRIPT_DIR"
ok "Launcher: $LAUNCHER"
ok "Desktop entry and icon installed"
write_stamp "$(source_version "$SCRIPT_DIR")" "$(source_commit "$SCRIPT_DIR")" \
    "$CT2_BACKEND" "$CT2_WHEEL" "$ROCM_LD_PATH"
INSTALL_DONE=true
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
info "Switch models any time from the tray's Model menu (new ones download on first use)."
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
