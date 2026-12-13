#!/bin/bash
# Build (once) and run the live test tool. Usage in live/main.swift.
here="$(cd "$(dirname "$0")" && pwd)"
src=("$here/live/main.swift" "$here/Sources/CleanMyMic/Enhancer.swift" "$here/Sources/CleanMyMic/StudioPolish.swift" "$here"/Sources/CleanMyMic/Recovery/*.swift)
for file in "${src[@]}"; do
  if [[ ! "$here/.live" -nt "$file" ]]; then
    swiftc -O -suppress-warnings "${src[@]}" -o "$here/.live" || exit 1
    break
  fi
done
exec "$here/.live" "$@"
