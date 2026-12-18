#!/usr/bin/env bash
# Foreground Studio 3.10.3 model service. Run as the normal desktop user.
# The only host-facing endpoint is the worker's same-user filesystem socket.
set -euo pipefail
umask 077

die() { echo "Studio: $*" >&2; exit 1; }
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ ${1:-} != --inside-studio ]]; then
    case ${1:-} in
        --help|-h)
            echo "Usage: scripts/studio_model.sh [-- command ...]"
            echo "Start the isolated Rizon 4s model service or run a test command in its place."
            echo "Optional paths: DFC_STUDIO_HOME, DFC_STUDIO_TOOLS, DFC_STUDIO_SOCKET"
            exit 0 ;;
        --) shift; (( $# )) || die "missing command after --" ;;
        '') set -- "$root/.venv/bin/python" -m dual_flexiv_control.interfaces.flexiv.studio_service ;;
        *) die "unexpected argument (use --help)" ;;
    esac
    (( UID != 0 )) || die "run as a non-root user"
    export DFC_STUDIO_HOME=${DFC_STUDIO_HOME:-$HOME/FlexivElementsStudio}
    export DFC_STUDIO_TOOLS=${DFC_STUDIO_TOOLS:-$HOME/.local/share/dfc/studio-tools}
    export DFC_STUDIO_SOCKET=${DFC_STUDIO_SOCKET:-$HOME/.cache/dfc/studio/model.sock}
    export DFC_STUDIO_HOST_UID=$UID
    export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
    export PATH="$DFC_STUDIO_TOOLS/usr/bin:$PATH:/usr/sbin"
    [[ $DFC_STUDIO_SOCKET == /* ]] || die "DFC_STUDIO_SOCKET must be an absolute path"
    [[ -x $DFC_STUDIO_HOME/FlexivElementsStudio ]] || die "check DFC_STUDIO_HOME"
    for util in unshare ip mount Xvfb xdpyinfo xauth mcookie xdotool gocryptfs; do
        command -v "$util" >/dev/null || die "missing dependency: $util"
    done
    [[ -c /dev/fuse && -d /tmp/.X11-unix ]] || die "requires /dev/fuse and /tmp/.X11-unix"
    work=$(mktemp -d /tmp/dfc-studio.XXXXXXXX)
    trap 'rm -rf --one-file-system -- "$work"' EXIT
    # Keep host signals out of the UI. A marker lets the worker close its
    # socket before the namespace ends. --kill-child handles abnormal exit.
    stop() {
        trap '' INT TERM HUP
        touch "$work/stop"
        for _ in {1..70}; do
            kill -0 "$launcher" 2>/dev/null || break
            sleep .1
        done
        kill -TERM "$launcher" 2>/dev/null || :
        wait "$launcher" || :
        exit 0
    }
    unshare --user --map-root-user --mount --net --ipc --pid --fork --mount-proc \
        --kill-child bash "$root/scripts/studio_model.sh" --inside-studio "$work" "$@" &
    launcher=$!
    trap stop INT TERM HUP
    wait "$launcher"
    exit 0
fi

# Do not start Studio (which runs its own process-management commands) until
# both PID and network isolation are verified. All mounts below are private.
read -r inside outside count < /proc/self/uid_map
[[ $$ == 1 && $UID == 0 && $inside == 0 && $outside != 0 && $count == 1 &&
   $outside == "${DFC_STUDIO_HOST_UID:-}" ]] || die "missing private namespaces"
[[ $(ip -o link show | cut -d: -f2) == ' lo' ]] || die "expected loopback only"
work=$2
shift 2
mount -t tmpfs -o mode=1777,size=256M tmpfs /dev/shm
mount -t tmpfs -o mode=1777,size=8M tmpfs /tmp/.X11-unix
ip link set lo up
ip link add studio0 type dummy
ip addr add 192.0.2.10/24 dev studio0
ip link set studio0 up multicast on
ip route add 224.0.0.0/4 dev studio0

# Avoid the installation's launcher, saved connections and existing profiles.
studio=$work/studio
export HOME=$work/home XDG_RUNTIME_DIR=$work/run DISPLAY=:157 XAUTHORITY=$work/auth
export DFC_STUDIO_LOG=$work/studio.log
export LD_LIBRARY_PATH="$DFC_STUDIO_TOOLS/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME
unset QT_AUTO_SCREEN_SCALE_FACTOR QT_SCREEN_SCALE_FACTORS QT_SCALE_FACTOR QT_QPA_PLATFORM
mkdir -p "$HOME" "$XDG_RUNTIME_DIR" "$studio/user_data_ui/settings"
echo "Studio: starting isolated Rizon 4s simulation" >&2
cp -a --reflink=auto "$DFC_STUDIO_HOME"/{FlexivElementsStudio,RobotControlApp,QtWebEngineProcess,lib,platforminputcontexts,plugins,product_license,qt.conf,flexivicon_512.png,specs_enc,specs_ui,userDataTemplate} "$studio/"
cp "$DFC_STUDIO_HOME/bin/FlexivSimulation_builtin" "$studio/FlexivSimulation"
cp "$DFC_STUDIO_HOME/user_data_ui/settings/commCfg.prototxt" "$studio/user_data_ui/settings/"
touch "$XAUTHORITY"
xauth add "$DISPLAY" . "$(mcookie)"
Xvfb "$DISPLAY" -screen 0 1920x1080x24 -auth "$XAUTHORITY" -nolock -nolisten tcp -noreset +extension GLX &
for _ in {1..50}; do
    xdpyinfo >/dev/null 2>&1 && break
    sleep .1
done
xdpyinfo >/dev/null || die "private display unavailable"
(
    cd "$studio"
    export LD_LIBRARY_PATH="$studio/lib:$LD_LIBRARY_PATH" QT_QPA_PLATFORM_PLUGIN_PATH="$studio/plugins"
    export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 QTWEBENGINE_DISABLE_SANDBOX=1
    exec ./FlexivElementsStudio -p ubuntu_pc
) >"$DFC_STUDIO_LOG" 2>&1 &
ui=$!
wait_log() {
    local deadline=$((SECONDS + 35))
    until grep -Fq -- "$1" "$DFC_STUDIO_LOG"; do
        [[ ! -e $work/stop ]] || exit 0
        if (( SECONDS >= deadline )) || ! kill -0 "$ui" 2>/dev/null; then
            tail -6 "$DFC_STUDIO_LOG" >&2
            die "Studio startup failed waiting for '$1'"
        fi
        sleep .2
    done
}
click() {
    while (( $# )); do
        xdotool mousemove "$1" "$2" click 1
        shift 2
        sleep .4
    done
}

# Version-specific controls on a fixed-size private display. Require the
# expected simulator identity at each step and never use a host display.
wait_log 'sw ver    : v3.10.3'
wait_log 'MainWindow size = [1920, 1080]'
wait_log 'getAvailableRobots info.size = 0'
sleep .5
click 394 265 243 335 607 620 845 641 680 765 1250 721  # Simulator > Create > Rizon 4s
wait_log 'sim dir = simulator0'
click 908 486  # Connect simulator0
wait_log "isRemoteMode = false"
suffix=$(sed -nE "s/.*robot\[\[SIM\]A02LS-05-M1-([a-zA-Z0-9]{6})\]'s isRemoteMode = false.*/\1/p" "$DFC_STUDIO_LOG")
[[ $suffix =~ ^[A-Za-z0-9]{6}$ ]] || die "missing Rizon 4s SIM identifier"
wait_log 'Update workcoord in state tab:'
sleep .5
click 849 1033 160 824 641 149 335 305  # Settings > Remote Mode > Ethernet
wait_log 'Change mode into = 2'
click 1792 38 1113 627 1575 952  # Save, confirm and restart only the simulated controller
wait_log "robot[[SIM]A02LS-05-M1-$suffix]'s isRemoteMode = true"
wait_log '[External Interface] Validated license: RDK-Professional'
wait_log "rt/flexiv_rdk/RPC/Rizon4s_${suffix}_request"
wait_log '[RDK] External control mode changed to: IDLE'
export DFC_STUDIO_SERIAL="Rizon4s-$suffix"
echo "Studio: SIM $DFC_STUDIO_SERIAL ready for RDK" >&2
window=$(xdotool search --onlyvisible --pid "$ui" --name '^Flexiv Elements$' | head -1 || :)
[[ -z $window ]] || xdotool windowunmap "$window"
"$@" &
worker=$!
while kill -0 "$worker" 2>/dev/null; do
    kill -0 "$ui" 2>/dev/null || die "Studio exited unexpectedly"
    if [[ -e $work/stop ]]; then
        kill -TERM "$worker" 2>/dev/null || :
        break
    fi
    sleep .2
done
wait "$worker"
