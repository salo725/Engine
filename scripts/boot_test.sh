#!/usr/bin/env bash
# Boots the Android-x86 live image with the engine and fails unless the guest
# reaches a fixed point of its boot. Continuous integration runs it on a machine
# with /dev/kvm; it needs no window and prints what the guest said on its
# serial port.
#
# Usage: scripts/boot_test.sh <engine binary> [stop text] [seconds]
#
# A diagnostic round sets two environment variables. BOOT_BREAK_AFTER hands the
# guest a debug break after that many seconds, and BOOT_APPEND adds options to
# the kernel command line; a kernel told to dump its trace on an oops
# (ftrace_dump_on_oops) then prints what it was doing when the break arrived.
#
# The image is downloaded once into work/iso (965 MB) and checked against its
# SHA-256. It is untrusted data: the engine only ever reads it.
set -euo pipefail
cd "$(dirname "$0")/.."

ENGINE=${1:?usage: scripts/boot_test.sh <engine binary> [stop text] [seconds]}
# The kernel prints this when it hands control to the first user program; the
# boot test passes once the guest has got that far. An empty stop text lets the
# guest run until the time limit instead (a run that explores how far it gets).
UNTIL=${2-"Run /init as init process"}
SECONDS_LIMIT=${3:-240}
NAME=android-x86_64-9.0-r2.iso
SUM=f7eb8fc56f29ad5432335dc054183acf086c539f3990f0b6e9ff58bd6df4604e
URL="https://downloads.sourceforge.net/project/android-x86/Release%209.0/$NAME"
DIR=work/iso

if [ ! -e /dev/kvm ]; then
  echo "boot test: /dev/kvm is missing on this machine" >&2
  exit 3
fi
if [ ! -r /dev/kvm ] || [ ! -w /dev/kvm ]; then
  echo "boot test: /dev/kvm exists but this user may not use it (sudo chmod 666 /dev/kvm)" >&2
  exit 3
fi
[ -x "$ENGINE" ] || { echo "boot test: $ENGINE is not an executable" >&2; exit 3; }

mkdir -p "$DIR"
if [ -f "$DIR/$NAME" ] && echo "$SUM  $DIR/$NAME" | sha256sum -c - >/dev/null 2>&1; then
  echo "boot test: the image is already present"
else
  echo "boot test: downloading $NAME"
  curl -sS -L --retry 5 --retry-delay 5 -o "$DIR/$NAME.part" "$URL"
  echo "$SUM  $DIR/$NAME.part" | sha256sum -c -
  mv "$DIR/$NAME.part" "$DIR/$NAME"
fi
rm -f "$DIR/serial.log" "$DIR/screen.png"

if [ -n "$UNTIL" ]; then
  echo "boot test: starting the guest; it passes when the serial port says: $UNTIL"
else
  echo "boot test: starting the guest; it runs for $SECONDS_LIMIT seconds"
fi
status=0
# The engine stops itself at the time limit; the outer limit only catches an
# engine that no longer answers. initcall_debug makes the kernel name every
# driver probe it starts; those lines carry the debug severity, which a
# console log level of 7 still hides (a message needs a severity NUMBER lower
# than the level), so ignore_loglevel turns every filter off.
APPEND="initcall_debug ignore_loglevel"
EXTRA=()
if [ -n "$UNTIL" ]; then
  EXTRA+=(--until "$UNTIL")
fi
if [ -n "${BOOT_BREAK_AFTER:-}" ]; then
  EXTRA+=(--break-after "$BOOT_BREAK_AFTER")
fi
if [ -n "${BOOT_APPEND:-}" ]; then
  APPEND+=" $BOOT_APPEND"
fi
timeout --kill-after=30 "$((SECONDS_LIMIT + 120))" "$ENGINE" run "$DIR/$NAME" \
  --timeout "$SECONDS_LIMIT" \
  --append "$APPEND" ${EXTRA[@]+"${EXTRA[@]}"} \
  --serial-log "$DIR/serial.log" --screenshot "$DIR/screen.png" || status=$?

echo "boot test: the engine exited with status $status; the serial port said:"
if [ -f "$DIR/serial.log" ]; then
  tr -d '\r\000' < "$DIR/serial.log"
  echo
  echo "boot test: $(wc -c < "$DIR/serial.log") bytes on the serial port"
else
  echo "boot test: nothing was written to the serial port"
fi
case $status in
  0) echo "boot test: passed" ;;
  124)
    if [ -z "$UNTIL" ]; then
      # Without a stop text the time limit is the expected end of the run.
      echo "boot test: ran until the time limit"
      status=0
    else
      echo "boot test: the guest did not reach the stop text within $SECONDS_LIMIT seconds" >&2
    fi ;;
  *) echo "boot test: the run failed" >&2 ;;
esac
exit "$status"
