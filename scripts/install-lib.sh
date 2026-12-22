# shellcheck shell=bash
# Variables set here are read by the scripts that source this file.
# shellcheck disable=SC2034
# Shared by install.sh, update.sh and uninstall.sh (MCC-193). This is the one
# definition of where Verbal Code's files live, which of them are
# application files (built from this repo and safe to replace) and which are
# user data (never touched by install or update), plus the build and deploy
# steps that install and update must not diverge on.
#
# Source it after setting `set -euo pipefail`; it only defines variables and
# functions.

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

info()  { echo -e "${BLUE}[INFO]${NC} $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}   $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
fail()  { echo -e "${RED}[FAIL]${NC} $*" >&2; exit 1; }

# ── Locations ──
VC_DATA_DIR="$HOME/.local/share/verbal-code"
VENV_DIR="$VC_DATA_DIR/venv"
PYTHON="$VENV_DIR/bin/python"
CONFIG_DIR="$HOME/.config/verbal-code"
CACHE_DIR="$HOME/.cache/verbal-code"
HF_HUB_DIR="$HOME/.cache/huggingface/hub"
LAUNCHER="$HOME/.local/bin/verbal-code"
DESKTOP_DIR="$HOME/.local/share/applications"
DESKTOP_FILE="$DESKTOP_DIR/verbal-code.desktop"
ICON_THEME_DIR="$HOME/.local/share/icons/hicolor"
ICON_FILE="$ICON_THEME_DIR/scalable/apps/verbal-code.svg"
# Version and commit of the last install or update, for update's summary.
STAMP_FILE="$VC_DATA_DIR/installed-version"
# update.sh keeps one backup here only while it deploys; it is gone after a
# successful update or a rollback. Its presence at start means an earlier
# update was killed mid-deploy.
UPDATE_BACKUP_DIR="$VC_DATA_DIR/update-backup"
# Application files: install and update (re)write these. The venv is one
# too; the app code itself is the repo, installed editable.
APP_FILES=("$LAUNCHER" "$DESKTOP_FILE" "$ICON_FILE" "$STAMP_FILE")

# User data: install and update never modify these; only uninstall removes
# them (and it keeps the dictionary unless --purge, MCC-128).
#   $CONFIG_DIR   config.yaml (incl. saved hotkeys, MCC-32, and the selected
#                 model, MCC-33), dictionary.json, a log kept there
#   a custom dictionary.path or logging.file set in config.yaml
#   $CACHE_DIR    sherpa-onnx and vosk models, transcribe.cpp GGUF models
#                 (gguf/, MCC-230), tray icons
#   $HF_HUB_DIR   whisper and parakeet models
USER_DATA_DIRS=("$CONFIG_DIR" "$CACHE_DIR" "$HF_HUB_DIR")

# Optional extras (pyproject.toml [project.optional-dependencies]) and the
# distribution that marks each one as installed.
declare -A EXTRA_PACKAGES=([vosk]=vosk)

# ── The one supported release (MCC-259) ──
SUPPORTED_RELEASE="Linux Mint 27"

# Asks before installing on anything else. OS_RELEASE is for the tests.
# Without a terminal the answer is no, unless VERBAL_CODE_ANY_RELEASE=1.
check_release() {
    local name answer=""
    # shellcheck disable=SC1090  # the system's own file
    name=$(. "${OS_RELEASE:-/etc/os-release}" 2>/dev/null \
        && echo "${NAME:-} ${VERSION_ID:-}") || true
    case "$name" in
        "$SUPPORTED_RELEASE" | "$SUPPORTED_RELEASE".*) return 0 ;;  # 27, 27.1, ...
    esac
    warn "${name:-This system} is not supported: Verbal Code is built and tested for $SUPPORTED_RELEASE only."
    if [ "${VERBAL_CODE_ANY_RELEASE:-}" = 1 ]; then
        info "Continuing, because VERBAL_CODE_ANY_RELEASE=1 is set."
        return 0
    fi
    read -rp "Continue anyway? [y/N]: " answer || true
    case "$answer" in
        [yY] | [yY][eE][sS]) ;;
        *) fail "Nothing was installed. To skip this question: VERBAL_CODE_ANY_RELEASE=1 ./install.sh" ;;
    esac
}

# ── System packages (MCC-258) ──
# Everything the app needs from the system. The GPU needs nothing here:
# Mesa's Vulkan driver and the loader come with the desktop. README →
# "System packages" says which of these Linux Mint 27 ships; keep it in step.
APT_PACKAGES=(
    xdotool
    xclip
    libportaudio2
    python3-gi
    gir1.2-ayatanaappindicator3-0.1
    libnotify-bin
    python3-venv
    python3-dev
    gcc
)

# Why each one is needed, for the list shown before sudo asks.
declare -A PACKAGE_REASONS=(
    [xdotool]="types the text into the focused window"
    [xclip]="pastes long dictations through the clipboard"
    [libportaudio2]="records from the microphone"
    [python3-gi]="draws the tray icon"
    [gir1.2-ayatanaappindicator3-0.1]="shows the tray icon in the panel"
    [libnotify-bin]="shows notifications"
    [python3-venv]="creates the app's own Python environment"
    [python3-dev]="compiles evdev, which reads the hotkey"
    [gcc]="compiles evdev, which reads the hotkey"
    [ydotool]="types the text on Wayland"
)

# ── Wayland (MCC-219) ──
# Same test as hotkeys.is_wayland_session().
is_wayland_session() {
    [ "${XDG_SESSION_TYPE:-}" = wayland ] || [ -n "${WAYLAND_DISPLAY:-}" ]
}

# On Wayland, xdotool only reaches XWayland windows: typing needs ydotool
# (its daemon ships as a systemd user service in the same package). It is
# left out on X11, where xdotool works and nothing uses it.
add_wayland_packages() {
    if is_wayland_session; then
        APT_PACKAGES+=(ydotool)
    fi
}

# Prints, on Wayland, one line per thing still missing for the hotkey and
# typing: the 'input' group (evdev hotkeys and ydotoold's /dev/uinput) and
# the running ydotool daemon. Changes nothing: joining a group and enabling
# a service are the user's call.
wayland_hints() {
    if ! is_wayland_session; then
        return 0
    fi
    if ! id -nG | tr ' ' '\n' | grep -qx input; then
        warn "Wayland: the hotkey and typing need the 'input' group. Run: sudo usermod -aG input \$USER, then log out and back in."
    fi
    if command -v ydotool >/dev/null 2>&1 \
        && ! systemctl --user is-active --quiet ydotool 2>/dev/null; then
        warn "Wayland: dictation types through the ydotool daemon, which isn't running. Run: systemctl --user enable --now ydotool"
    fi
}

# Prints the APT_PACKAGES that aren't installed, one per line. A package
# removed but not purged still has a dpkg entry, so its status is checked.
missing_apt_packages() {
    local pkg
    for pkg in "${APT_PACKAGES[@]}"; do
        [ "$(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null)" = installed ] \
            || echo "$pkg"
    done
}

# Lists what is missing and why, then runs sudo once, for that list only.
# With nothing missing, sudo never runs. The package lists are refreshed in
# the same call: a new system has none, or stale ones that point at files
# the archive no longer has.
install_missing_apt_packages() {
    local missing pkg
    mapfile -t missing < <(missing_apt_packages)
    if [ ${#missing[@]} -eq 0 ]; then
        ok "All system packages already installed"
        return 0
    fi
    info "Verbal Code needs these system packages, which are not installed:"
    for pkg in "${missing[@]}"; do
        printf '  %-33s %s\n' "$pkg" "${PACKAGE_REASONS[$pkg]:-}"
    done
    info "Installing them needs sudo, once, for this list only."
    # shellcheck disable=SC2016  # $@ belongs to the inner shell
    sudo sh -c 'apt-get update -q || true; exec apt-get install -y "$@"' sh "${missing[@]}" \
        || fail "The system packages were not installed. Run: sudo apt install ${missing[*]}, then run this script again."
    ok "System packages installed"
}

# ── The running app ──
# Match only this HOME's launcher invocation. A broad pattern like
# "python.*verbal_code" would also match unrelated processes whose command
# line merely mentions the repo (an editor's language server, a pytest run),
# and anchoring on $VENV_DIR keeps a scratch-HOME test run away from the
# real instance.
APP_PATTERN="$(printf '%s' "$VENV_DIR/bin/python -m verbal_code" | sed 's/[][\.*^$+?(){}|]/\\&/g')"

app_running() {
    pgrep -f "$APP_PATTERN" &>/dev/null
}

# SIGTERM first (the app shuts down cleanly on it), SIGKILL after 5 s.
stop_app() {
    local _
    pkill -TERM -f "$APP_PATTERN" 2>/dev/null || true
    for _ in $(seq 50); do
        app_running || return 0
        sleep 0.1
    done
    pkill -KILL -f "$APP_PATTERN" 2>/dev/null || true
    sleep 0.5
    ! app_running
}

# Starts the app detached from this terminal, from $HOME like a desktop
# launch (a checkout as the working directory would shadow the install).
# Fails without a graphical session to attach the tray to.
start_app() {
    if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
        return 1
    fi
    (cd "$HOME" && setsid -f "$LAUNCHER" >/dev/null 2>&1 </dev/null)
}

# ── Versions ──
# The version of the source tree in $1.
source_version() {
    sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$1/verbal_code/__init__.py"
}

# The short commit of $1, "-dirty" with uncommitted tracked changes (they
# are live too: the install is editable), or "unknown" outside git.
source_commit() {
    local commit
    if ! commit=$(git -C "$1" rev-parse --short HEAD 2>/dev/null); then
        echo unknown
        return
    fi
    if [ -n "$(git -C "$1" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
        commit="$commit-dirty"
    fi
    echo "$commit"
}

# repo= is the checkout it was installed from ($SCRIPT_DIR, MCC-220). Fields
# an earlier version wrote and this one doesn't know are dropped.
write_stamp() {  # version commit
    local engine_move
    engine_move=$(read_stamp engine_move)
    mkdir -p "$VC_DATA_DIR"
    {
        printf 'version=%s\ncommit=%s\ninstalled=%s\n' "$1" "$2" "$(date -Is)"
        if [ -n "${SCRIPT_DIR:-}" ]; then
            printf 'repo=%s\n' "$SCRIPT_DIR"
        fi
        # The Vulkan device transcribe_cpp opens (MCC-232), by UUID.
        if [ -n "${VULKAN_DEVICE:-}" ]; then
            printf 'vulkan_device=%s\n' "$VULKAN_DEVICE"
        fi
        # The Mesa version the shaders were last warmed with (MCC-238).
        if [ -n "${MESA_VERSION:-}" ]; then
            printf 'mesa_version=%s\n' "$MESA_VERSION"
        fi
        # The answer to the engine move offer (MCC-255), from the old stamp.
        if [ -n "$engine_move" ]; then
            printf 'engine_move=%s\n' "$engine_move"
        fi
    } > "$STAMP_FILE.new"
    mv -f "$STAMP_FILE.new" "$STAMP_FILE"
}

read_stamp() {  # key
    [ -f "$STAMP_FILE" ] && sed -n "s/^$1=//p" "$STAMP_FILE"
    return 0
}

# ── The venv's Python (MCC-217) ──
# An OS upgrade replaces the system Python (Linux Mint 27 has 3.14), and
# the venv stays bound to the old one: its interpreter
# symlink dangles, or it now starts the new python3, which can't see the
# packages under the venv's old lib/python3.X. Either way nothing in it
# imports, and the venv can only be rebuilt.

# Prints "3.14" for interpreter $1, or nothing when it doesn't run.
python_minor() {
    "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true
}

# Prints the Python version the venv was built for, from its pyvenv.cfg.
venv_built_python() {
    sed -n -E 's/^version(_info)?[[:space:]]*=[[:space:]]*([0-9]+\.[0-9]+).*/\2/p' \
        "$VENV_DIR/pyvenv.cfg" 2>/dev/null | head -n 1
}

# Sets VENV_STATE: missing (no venv directory), healthy, or stale (the
# directory is there, but its interpreter doesn't run, or runs another
# Python than the one its pyvenv.cfg says it was built for). For stale,
# VENV_STALE_NOTE says why in one sentence. SYSTEM_PYTHON is the version a
# rebuild would use (system_python3).
check_venv() {
    local built runs
    VENV_STATE=healthy
    VENV_STALE_NOTE=""
    SYSTEM_PYTHON=$(python_minor "$(system_python3)")
    if [ ! -d "$VENV_DIR" ]; then
        VENV_STATE=missing
        return 0
    fi
    built=$(venv_built_python)
    runs=$(python_minor "$PYTHON")
    if [ -z "$runs" ]; then
        VENV_STATE=stale
        VENV_STALE_NOTE="The existing install's Python${built:+ $built} is gone (${PYTHON/#$HOME/\~} does not run)."
    elif [ -n "$built" ] && [ "$built" != "$runs" ]; then
        # e.g. venv/bin/python -> /usr/bin/python3, now a newer Python than
        # the one whose site-packages the venv holds.
        VENV_STATE=stale
        VENV_STALE_NOTE="The existing install was built for Python $built, which this system no longer has."
    fi
    # A venv whose interpreter runs the Python it was built for works,
    # whatever python3 is first on PATH (pyenv, conda): never rebuild it.
    return 0
}

# The distribution's Python, which python3-gi (the tray) is built for; not
# whatever python3 a pyenv or conda shell puts first on PATH.
# VC_SYSTEM_PYTHON3 overrides it (the script tests use a fake).
system_python3() {
    if [ -n "${VC_SYSTEM_PYTHON3:-}" ]; then
        echo "$VC_SYSTEM_PYTHON3"
    elif [ -x /usr/bin/python3 ]; then
        echo /usr/bin/python3
    else
        echo python3
    fi
}

# A new venv on the system's Python, with an up-to-date pip.
create_venv() {
    mkdir -p "$(dirname "$VENV_DIR")"
    "$(system_python3)" -m venv --system-site-packages "$VENV_DIR"
    "$PYTHON" -m pip install --upgrade pip --quiet
}

# ── Python package ──
# Prints the extras spec ("[vosk]" or nothing) matching
# the optional engines already in the venv, so an update keeps them. A
# stale venv (check_venv) can't run pip, so for it the answer comes from
# the distribution directories under its old site-packages.
detect_extras() {
    local found=() extra dist
    for extra in $(printf '%s\n' "${!EXTRA_PACKAGES[@]}" | sort); do
        if [ "${VENV_STATE:-healthy}" = stale ]; then
            dist=${EXTRA_PACKAGES[$extra]//-/_}
            if compgen -G "$VENV_DIR/lib/python*/site-packages/${dist}-*.dist-info" \
                >/dev/null; then
                found+=("$extra")
            fi
        elif "$PYTHON" -m pip show --quiet "${EXTRA_PACKAGES[$extra]}" &>/dev/null; then
            found+=("$extra")
        fi
    done
    if [ ${#found[@]} -gt 0 ]; then
        local IFS=,
        echo "[${found[*]}]"
    fi
}

# An optional engine can lag a new Python release (MCC-216): an extra in
# spec $2 whose dependencies don't resolve for the venv's Python is named
# in one warning and left out, so it can't fail the install or update.
# Prints the extras spec that remains ("" when none do).
installable_extras() {  # repo extras
    local repo=$1 spec=$2 extra py kept=() wanted=()
    [ -n "$spec" ] || return 0
    py=$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null) \
        || py="?"
    IFS=, read -ra wanted <<< "${spec//[][]/}"
    for extra in "${wanted[@]}"; do
        if "$PYTHON" -m pip install --dry-run --quiet -e "${repo}[$extra]" &>/dev/null; then
            kept+=("$extra")
        else
            warn "Skipping the optional $extra engine: its packages don't install on Python $py (yet). The other engines are unaffected." >&2
        fi
    done
    if [ ${#kept[@]} -gt 0 ]; then
        local IFS=,
        echo "[${kept[*]}]"
    fi
}

# Resolves the dependencies of repo $1 with extras $2 without installing
# anything, and prints pip's "Would install ..." package list.
resolve_package() {
    local out
    if ! out=$("$PYTHON" -m pip install --dry-run -e "$1$2" 2>&1); then
        echo "$out" | tail -n 20 >&2
        return 1
    fi
    echo "$out" | sed -n 's/^Would install //p'
}

# The build step (MCC-132): a fresh wheel from the current source, with
# stale build artifacts removed first, then a dependency resolve. Nothing in
# the venv changes, so a failure here leaves the existing install intact.
# The deploy installs editable from the same source; the wheel proves that
# source builds before anything is replaced. Sets PLANNED_PACKAGES.
build_package() {  # repo extras
    local repo=$1 extras=$2 wheel_dir
    info "Building verbal-code from $repo..."
    rm -rf "$repo/build" "$repo"/*.egg-info
    wheel_dir=$(mktemp -d)
    if ! "$PYTHON" -m pip wheel --quiet --no-deps --wheel-dir "$wheel_dir" "$repo"; then
        rm -rf "$wheel_dir"
        fail "Build failed: see the pip output above. Nothing was installed or replaced."
    fi
    rm -rf "$wheel_dir"
    if ! PLANNED_PACKAGES=$(resolve_package "$repo" "$extras"); then
        fail "Dependencies did not resolve: see the pip output above. Nothing was installed or replaced."
    fi
    ok "Build succeeded"
}

# Installs repo $1 with extras $2 into the venv. Installing through the
# package applies the version pins in pyproject.toml, and pip only replaces
# distributions whose version changes.
deploy_package() {  # repo extras
    pip_install --quiet -e "$1$2"
    pip_install --quiet pytest ruff
    remove_retired_packages \
        || fail "Could not remove the packages of engines Verbal Code no longer has (see above)."
    check_dependencies \
        || fail "Verbal Code's Python dependencies conflict (listed above). Re-run the installer; if that doesn't fix it, report it."
}

# Uninstalls the packages of engines Verbal Code no longer has, with those
# only they needed (MCC-260). What the user added to the venv stays.
remove_retired_packages() {
    local packages=() list
    list=$(cd / && "$PYTHON" -m verbal_code.retired packages) || return 1
    [ -n "$list" ] || return 0
    mapfile -t packages <<< "$list"
    "$PYTHON" -m pip uninstall --quiet -y "${packages[@]}" || return 1
    info "Python packages no longer used, removed: ${packages[*]}"
}

# ── Dependency conflicts (MCC-202) ──
# The venv uses --system-site-packages (the tray needs the system's GTK
# bindings), so pip also sees every distro Python package, and those can
# have unmet requirements: Linux Mint 27's proto-plus wants protobuf<7, and
# the venv holds a newer one. pip then prints "ERROR: pip's dependency
# resolver does not currently take into account ..." after an install that
# touches protobuf. That is not Verbal Code's problem and must not fail a
# step. verbal_code.depcheck counts only conflicts inside Verbal Code's own dependency tree.

# Removes pip's resolver-conflict block from pip's stderr on stdin;
# check_dependencies reports what matters instead.
strip_resolver_conflicts() {
    awk '
        /^ERROR: pip.s dependency resolver does not currently take into account/ { skip = 1; next }
        skip && / (requires|has requirement|is not supported)/ { next }
        { skip = 0; print }
    '
}

# pip install "$@" in the venv, without the resolver-conflict block. When
# pip itself fails, its whole output is shown.
pip_install() {
    local err rc=0
    err=$(mktemp)
    "$PYTHON" -m pip install "$@" 2>"$err" || rc=$?
    if [ "$rc" -ne 0 ]; then
        cat "$err" >&2
    else
        strip_resolver_conflicts < "$err" >&2
    fi
    rm -f "$err"
    return "$rc"
}

# Returns 1 when Verbal Code's own dependency tree has a conflict (each is
# printed). A conflict among unrelated packages prints one note, unless
# --quiet is given, and passes.
check_dependencies() {  # [--quiet]
    local note rc=0 args=()
    if [ "${1:-}" = --quiet ]; then
        args=(--no-note)
    fi
    note=$(cd / && "$PYTHON" -m verbal_code.depcheck "${args[@]}") || rc=$?
    case "$rc" in
        0)
            if [ -n "$note" ]; then
                info "$note"
            fi
            ;;
        1) return 1 ;;
        *) warn "Could not check the Python dependencies (see above); continuing." ;;
    esac
}

# The installed app starts, its model catalog loads, and its dependencies
# are consistent. Runs from /
# because `python -m` puts the working directory on sys.path, and from a
# checkout that would import ./verbal_code instead of what was just
# installed.
health_check() {
    (cd / && "$PYTHON" -m verbal_code --version >/dev/null \
        && "$PYTHON" -m verbal_code --list-models >/dev/null) \
        && check_dependencies --quiet
}

# ── Leftovers of the ROCm path (MCC-257) ──
# Until Parakeet on Vulkan replaced it, Whisper ran on AMD GPUs through a
# ROCm build of CTranslate2 and, on some cards, 4.6 GB of AMD libraries.
# This takes both off an install that still has them. It is the only ROCm
# code left, finds nothing the second time, and touches nothing outside the
# venv and $VC_DATA_DIR (its launcher line and stamp fields go because
# install_app_files and write_stamp no longer write them).
ROCM_LEFTOVERS=("$VC_DATA_DIR/rocm-sdk" "$VC_DATA_DIR/wheels")

rocm_ct2_installed() {
    grep -rqs --include='libctranslate2*' libamdhip64 \
        "$VENV_DIR"/lib/python*/site-packages/ctranslate2*
}

# Puts PyPI's CTranslate2 of the same version back. Returns 1 when it can't
# (update.sh then rolls back): the ROCm build doesn't import without the
# libraries remove_rocm_files deletes.
replace_rocm_ct2() {
    local version
    rocm_ct2_installed || return 0
    version=$("$PYTHON" -m pip show ctranslate2 2>/dev/null \
        | sed -n 's/^Version: //p') || true
    info "Replacing the ROCm build of CTranslate2 with PyPI's..."
    pip_install --quiet --force-reinstall --no-deps \
        "ctranslate2${version:+==$version}" || return 1
    ! rocm_ct2_installed
}

# Prints the size in MB of the directories remove_rocm_files deletes, or
# nothing when there are none.
rocm_files_mb() {
    local dir found=()
    for dir in "${ROCM_LEFTOVERS[@]}"; do
        if [ -d "$dir" ]; then
            found+=("$dir")
        fi
    done
    if [ ${#found[@]} -gt 0 ]; then
        du -smc "${found[@]}" | sed -n 's/[[:space:]]*total$//p'
    fi
}

# Deletes them and says what that freed. Run once nothing can roll back.
remove_rocm_files() {
    local mb
    mb=$(rocm_files_mb)
    [ -n "$mb" ] || return 0
    rm -rf "${ROCM_LEFTOVERS[@]}"
    ok "Removed the ROCm files Verbal Code no longer uses: $mb MB of disk space freed"
}

# The transcribe.cpp wheels (MCC-231): installed by file name and SHA-256
# (pip --require-hashes), never through pip install -e. Never fatal: a
# failure leaves the rest of the install or update working, and only the
# transcribe_cpp engine stays unavailable.
ensure_transcribe_cpp() {
    local message
    if message=$(cd / && "$PYTHON" -m verbal_code.tcpp_wheels ensure 2>&1); then
        ok "$message"
    else
        warn "${message:-transcribe.cpp was not installed}"
    fi
}

# Warm Mesa's Vulkan shader cache for transcribe_cpp (MCC-238): one
# warm-up with the installed model, after the deploy and write_stamp, so the
# first dictation doesn't compile shaders. It records the Mesa version in
# the stamp, which the app compares at start to warm again after a Mesa
# update. Skipped with a note without a Vulkan GPU or the model; never fatal.
warm_shaders() {
    local line
    info "Warming the GPU's shaders for Parakeet on Vulkan..."
    line=$(cd / && timeout 180 "$PYTHON" -m verbal_code.shader_warmup --record 2>/dev/null) \
        || line="failed: the warm-up did not finish"
    case "$line" in
        warmed*)  ok "Shaders $line" ;;
        skipped*) info "Shader warm-up $line" ;;
        *)        warn "Shader warm-up ${line:-failed}; the first dictation compiles them instead" ;;
    esac
    return 0
}

# The Vulkan device transcribe_cpp should open (MCC-232), chosen by
# verbal_code.vulkan in a child process with a timeout: a discrete GPU
# first, never the CPU or a software renderer. Sets VULKAN_DEVICE (a UUID,
# or empty) and VULKAN_MISSING (the Debian packages it lacks, or empty).
# Needs the transcribe.cpp wheels, so it runs after ensure_transcribe_cpp.
detect_vulkan_device() {
    local line
    line=$(cd / && "$PYTHON" -m verbal_code.vulkan 2>/dev/null) || line=""
    VULKAN_DEVICE=$(sed -n 's/.*vulkan_device=\([^ ]*\).*/\1/p' <<< "$line")
    [ "$VULKAN_DEVICE" = none ] && VULKAN_DEVICE=""
    VULKAN_MISSING=$(sed -n 's/.*missing=\([^ ]*\).*/\1/p' <<< "$line")
    [ "$VULKAN_MISSING" = none ] && VULKAN_MISSING=""
    VULKAN_MISSING=${VULKAN_MISSING//,/ }
    if [ -n "$VULKAN_MISSING" ]; then
        warn "Parakeet on the GPU needs $VULKAN_MISSING: sudo apt install $VULKAN_MISSING"
    fi
    return 0
}

# Re-detects the Vulkan device and records it in the stamp (update.sh,
# after the deploy). A device that isn't found leaves the recorded one: the
# engine then reports it missing instead of moving to another card.
record_vulkan_device() {
    detect_vulkan_device
    [ -n "$VULKAN_DEVICE" ] && [ -f "$STAMP_FILE" ] || return 0
    if [ "$(read_stamp vulkan_device)" != "$VULKAN_DEVICE" ]; then
        { grep -v '^vulkan_device=' "$STAMP_FILE"
          printf 'vulkan_device=%s\n' "$VULKAN_DEVICE"; } > "$STAMP_FILE.new"
        mv -f "$STAMP_FILE.new" "$STAMP_FILE"
        ok "Vulkan device recorded: $VULKAN_DEVICE"
    fi
}

# Offers an install on Whisper, Parakeet on the CPU or sherpa the move to
# Parakeet on the GPU, once (MCC-255). Runs after the update is complete, so
# neither a no, a failed download nor Ctrl-C can undo it: the trap keeps
# this shell alive while the child gets the signal. Never fatal.
offer_engine_move() {
    trap ':' INT
    (cd / && "$PYTHON" -m verbal_code.engine_move --update \
        --config "$CONFIG_DIR/config.yaml") || true
    trap 'exit 130' INT
}

# Fetches the model of the engine that replaces a retired one now, not at a
# start that would look stuck (MCC-260). The app changes the config itself,
# with a notice. Never fatal.
settle_retired_engine() {
    local note
    note=$(cd / && "$PYTHON" -m verbal_code.retired engine \
        --config "$CONFIG_DIR/config.yaml" 2>/dev/null) || return 0
    [ -n "$note" ] || return 0
    warn "$note"
    (cd / && "$PYTHON" -m verbal_code --config "$CONFIG_DIR/config.yaml" \
        --download-model) \
        || warn "Its model was not downloaded; Verbal Code tries again when it starts."
}

# Lists the models no engine can use any more and deletes them on a yes
# (MCC-260). The trap: see offer_engine_move.
offer_unused_models() {
    trap ':' INT
    (cd / && "$PYTHON" -m verbal_code.retired caches) || true
    trap 'exit 130' INT
}

# What ensure_transcribe_cpp would do, for update.sh --dry-run.
transcribe_cpp_plan() {
    if (cd / && "$PYTHON" -m verbal_code.tcpp_wheels status >/dev/null 2>&1); then
        echo "up to date"
    else
        echo "install the pinned wheels (about 23 MB, SHA-256 checked)"
    fi
}

# The doctor's one-line verdict (R9.6), or nothing if it can't run.
doctor_verdict() {
    (cd / && "$PYTHON" -m verbal_code --doctor 2>/dev/null) \
        | sed -n 's/^Verdict: //p' || true
}

# ── Launcher, desktop entry and icon ──
# Before it starts the app, the launcher checks in plain bash (no Python:
# every Python in the venv may be broken) that the venv can run. A venv an
# OS upgrade left on a removed Python otherwise fails where nobody sees it,
# since the desktop entry discards stderr. It then prints what is wrong and
# the command that repairs it, also as a desktop notification when there is
# no terminal, and exits 1 (MCC-220). The healthy path adds one readlink.
# shellcheck disable=SC2016  # the $-expressions belong to the launcher
render_launcher() {  # repo
    echo '#!/usr/bin/env bash'
    echo 'VENV="$HOME/.local/share/verbal-code/venv"'
    echo '# The checkout this was installed from: ./update.sh there repairs it.'
    printf 'REPO=%q\n' "$1"
    cat << 'LAUNCHER_EOF'
cannot_start() {  # problem fix-script
    local message
    if [ -d "$REPO" ]; then
        message="$1 To repair it, run: cd $(printf %q "$REPO") && $2"
    else
        message="$1 The Verbal Code checkout it was installed from ($REPO) is gone: clone the repository again and run $2 there."
    fi
    echo "verbal-code: $message" >&2
    if [ ! -t 2 ] && command -v notify-send >/dev/null 2>&1; then
        notify-send --app-name="Verbal Code" --icon=verbal-code \
            "Verbal Code can't start" "$message" 2>/dev/null || true
    fi
    exit 1
}
built_python() {  # the version in pyvenv.cfg, for the message
    sed -n 's/^version[_a-z]* *= *\([0-9]*\.[0-9]*\).*/\1/p' "$VENV/pyvenv.cfg" 2>/dev/null
}
if [ ! -d "$VENV" ]; then
    cannot_start "Verbal Code is not installed ($VENV is missing)." ./install.sh
fi
if [ ! -x "$VENV/bin/python" ]; then
    built=$(built_python)
    cannot_start "Verbal Code can't start: the Python${built:+ $built} it was installed with is gone, probably after an OS upgrade." ./update.sh
fi
# The interpreter the venv's python resolves to must have its packages:
# after an upgrade, python3 can be a newer Python the venv wasn't built for.
python_path=$(readlink -f "$VENV/bin/python")
python_version=${python_path##*/python}
if [[ "$python_version" =~ ^[0-9]+\.[0-9]+$ ]] && [ ! -d "$VENV/lib/python$python_version" ]; then
    built=$(built_python)
    cannot_start "Verbal Code can't start: it was installed for Python${built:+ $built}, and this system now runs Python $python_version, probably after an OS upgrade." ./update.sh
fi
LAUNCHER_EOF
    echo 'exec "$VENV/bin/python" -m verbal_code "$@"'
}

render_desktop_entry() {
    cat << 'DESKTOP_EOF'
[Desktop Entry]
Type=Application
Name=Verbal Code
Comment=Voice-to-text for coding — speak and type
Exec=bash -c '"$HOME/.local/bin/verbal-code"'
Icon=verbal-code
Terminal=false
Categories=Utility;Accessibility;
Keywords=voice;speech;dictation;transcription;microphone;
StartupNotify=false
DESKTOP_EOF
}

# Writes the launcher, desktop entry and icon from repo $1, replacing only
# files whose content changed (each atomically). With "check" as $2 it only
# reports. Sets APP_FILES_CHANGED and APP_FILES_UNCHANGED to labels.
install_app_files() {  # repo [check]
    local repo=$1 mode=${2:-write} staging
    APP_FILES_CHANGED=()
    APP_FILES_UNCHANGED=()
    staging=$(mktemp -d)
    render_launcher "$repo" > "$staging/launcher"
    render_desktop_entry > "$staging/desktop"
    _place_file "$staging/launcher" "$LAUNCHER" launcher 755 "$mode"
    _place_file "$staging/desktop" "$DESKTOP_FILE" "desktop entry" 644 "$mode"
    _place_file "$repo/assets/verbal-code.svg" "$ICON_FILE" icon 644 "$mode"
    rm -rf "$staging"
    if [ "$mode" = write ] && [ ${#APP_FILES_CHANGED[@]} -gt 0 ]; then
        gtk-update-icon-cache -f -t "$ICON_THEME_DIR" 2>/dev/null || true
        update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true
    fi
}

_place_file() {  # src dest label mode write|check
    if [ -f "$2" ] && cmp -s "$1" "$2"; then
        APP_FILES_UNCHANGED+=("$3")
        return
    fi
    APP_FILES_CHANGED+=("$3")
    if [ "$5" = write ]; then
        mkdir -p "$(dirname "$2")"
        cp "$1" "$2.new"
        chmod "$4" "$2.new"
        mv -f "$2.new" "$2"
    fi
}

# ── User data ──
# Prints the custom dictionary.path and logging.file from config.yaml, one
# per line. Uses the system python3 so it works without the venv.
config_user_files() {
    python3 - "$CONFIG_DIR/config.yaml" 2>/dev/null <<'PY' || true
import os, sys, yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f) or {}
for section, key in (("dictionary", "path"), ("logging", "file")):
    value = (cfg.get(section) or {}).get(key)
    if value:
        print(os.path.expanduser(str(value)))
PY
}

# ── The dictionary (MCC-128, MCC-200) ──
# The user's curated corrections: the one piece of user data that can't be
# regenerated, so install reports it and uninstall asks before deleting it.

# Prints where the dictionary lives: a custom dictionary.path from
# config.yaml, else ~/.config/verbal-code/dictionary.json. Uses the system
# python3, so it works before the venv exists and after it is removed.
dictionary_path() {
    local custom
    custom=$(python3 - "$CONFIG_DIR/config.yaml" 2>/dev/null <<'PY' || true
import os, sys, yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f) or {}
path = (cfg.get("dictionary") or {}).get("path")
if path:
    print(os.path.expanduser(str(path)))
PY
)
    echo "${custom:-$CONFIG_DIR/dictionary.json}"
}

# Reads the dictionary at $1 the way the app does, without changing it.
# Sets DICT_STATE (missing | ok | invalid), DICT_ENTRIES (ok only),
# DICT_MODIFIED (last-modified date) and DICT_PROBLEM (invalid only).
inspect_dictionary() {  # path
    local result
    DICT_STATE=missing
    DICT_ENTRIES=0
    DICT_MODIFIED=""
    DICT_PROBLEM=""
    [ -e "$1" ] || return 0
    result=$(python3 - "$1" 2>/dev/null <<'PY'
import datetime, json, os, sys
path = sys.argv[1]
try:
    modified = datetime.datetime.fromtimestamp(os.path.getmtime(path))
    stamp = modified.strftime("%Y-%m-%d %H:%M")
except OSError:
    stamp = "unknown"
try:
    with open(path) as f:
        raw = json.load(f) or {}
    entries = raw.get("entries", [])
    if not isinstance(entries, list) or not all(
        isinstance(e, dict) and isinstance(e.get("term"), str) for e in entries
    ):
        raise ValueError("unexpected structure")
except (OSError, ValueError, AttributeError) as exc:
    problem = "not valid JSON" if isinstance(exc, json.JSONDecodeError) else (
        str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
    print(f"invalid\t{stamp}\t{problem}")
else:
    print(f"ok\t{stamp}\t{len(entries)}")
PY
) || result=$'invalid\tunknown\tcould not be read'
    IFS=$'\t' read -r DICT_STATE DICT_MODIFIED DICT_ENTRIES <<< "$result"
    if [ "$DICT_STATE" = invalid ]; then
        DICT_PROBLEM=$DICT_ENTRIES
        DICT_ENTRIES=0
    fi
}

# "~/.config/verbal-code/dictionary.json (12 entries, last changed ...)"
describe_dictionary() {  # path  (after inspect_dictionary)
    local entries="$DICT_ENTRIES entries"
    [ "$DICT_ENTRIES" = 1 ] && entries="1 entry"
    echo "${1/#$HOME/\~} ($entries, last changed $DICT_MODIFIED)"
}

# Prints a fingerprint of the user data: a checksum of every file in the
# config directory and of a custom dictionary or log file, plus the model
# entries in the caches (listed, not hashed: they are gigabytes).
snapshot_user_data() {
    local extra
    if [ -d "$CONFIG_DIR" ]; then
        find "$CONFIG_DIR" -type f -print0 | sort -z | xargs -0 -r sha256sum
    fi
    while IFS= read -r extra; do
        if [ -f "$extra" ] && [[ "$extra" != "$CONFIG_DIR"/* ]]; then
            sha256sum "$extra"
        fi
    done < <(config_user_files)
    local dir
    for dir in "$CACHE_DIR" "$HF_HUB_DIR"; do
        if [ -d "$dir" ]; then
            find "$dir" -mindepth 1 -maxdepth 2 | sort
        fi
    done
}
