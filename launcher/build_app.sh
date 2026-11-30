#!/bin/bash
# Rebuilds "Ablation Investigator.app" as a native (Apple Silicon) applet and puts it on the Desktop.
# The app only runs launcher/start.sh, so you rarely need to rebuild: edit start.sh instead.
# Rebuild after changing the icon (launcher/AppIcon.icns).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$DIR/Ablation Investigator.app"
rm -rf "$APP"
osacompile -o "$APP" -e "do shell script quoted form of \"$DIR/start.sh\" & \" > /dev/null 2>&1 &\""
PL="$APP/Contents/Info.plist"
# Newer osacompile uses an asset catalog icon that overrides applet.icns; remove it so our icon is used.
/usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$PL" 2>/dev/null || true
rm -f "$APP/Contents/Resources/Assets.car"
cp "$DIR/AppIcon.icns" "$APP/Contents/Resources/applet.icns"
/usr/libexec/PlistBuddy -c "Set :CFBundleIconFile applet" "$PL" 2>/dev/null || /usr/libexec/PlistBuddy -c "Add :CFBundleIconFile string applet" "$PL"
codesign --force --deep -s - "$APP" 2>/dev/null || true
rm -rf "$HOME/Desktop/Ablation Investigator.app"
cp -R "$APP" "$HOME/Desktop/"
touch "$HOME/Desktop/Ablation Investigator.app"
killall Dock 2>/dev/null || true   # refresh the Dock icon
echo "Built: $HOME/Desktop/Ablation Investigator.app"
