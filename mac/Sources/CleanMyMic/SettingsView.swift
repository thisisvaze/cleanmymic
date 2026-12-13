import SwiftUI

/// The Settings window: a sidebar of panes, like System Settings.
struct SettingsView: View {
    @Bindable var controller: Controller
    @State private var pane: Pane? = .cleanup

    private enum Pane: String, CaseIterable, Identifiable {
        case cleanup = "Cleanup", model = "Model", about = "About"
        var id: Self { self }
        var icon: String {
            switch self {
            case .cleanup: "slider.horizontal.3"
            case .model: "cpu"
            case .about: "info.circle"
            }
        }
    }

    private var visiblePanes: [Pane] {
        controller.models.count > 1 ? Pane.allCases : [.cleanup, .about]
    }

    var body: some View {
        NavigationSplitView {
            List(visiblePanes, selection: $pane) { Label($0.rawValue, systemImage: $0.icon) }
                .navigationSplitViewColumnWidth(170)
                .toolbar(removing: .sidebarToggle)
        } detail: {
            Form {
                switch pane ?? .cleanup {
                case .cleanup: cleanup
                case .model: model
                case .about: about
                }
            }
            .formStyle(.grouped)
            .navigationTitle((pane ?? .cleanup).rawValue)
        }
        .frame(width: 600, height: 520)
    }

    @ViewBuilder private var cleanup: some View {
        Section {
            Toggle("Use CleanMyMic as Mac input", isOn: Binding(
                get: { controller.systemRouting.enabled }, set: { controller.systemRouting.setEnabled($0) }))
                .disabled(controller.systemRouting.switching || (!controller.systemRouting.enabled && controller.needsAttention))
            if let message = controller.systemRouting.error { Text(message).foregroundStyle(.orange) }
        } footer: {
            Text("For apps set to System Default. The menu switch changes cleanup without switching mics. Quitting returns the Mac to its previous input.")
        }
        Section {
            Toggle("Prefer non-Bluetooth mics in Automatic", isOn: $controller.avoidBluetoothInput)
        } footer: {
            Text("Helps keep headphone audio in stereo. Only affects CleanMyMic’s next automatic mic choice. You can still pick a Bluetooth mic in the menu.")
        }
        Section {
            LabeledContent("Strength") {
                HStack {
                    Slider(value: $controller.strength, in: 0...1)
                        .labelsHidden()
                        .accessibilityLabel("Cleanup strength")
                    Text(controller.strength, format: .percent.precision(.fractionLength(0)))
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .frame(width: 40, alignment: .trailing)
                }
            }
        } footer: {
            Text("How much background noise to remove when CleanMyMic is on. Lower keeps more of your voice's character.")
        }
#if RECOVERY
        Section {
            Toggle("Keep quiet words audible (beta)", isOn: $controller.quietWords)
        } footer: {
            Text(controller.recoveryWarning ?? "Checks the last few seconds of speech on this Mac to help when your voice fades. It can also make nearby voices louder.")
        }
#endif
        Section {
            Toggle("Studio polish", isOn: $controller.studioPolish)
        } footer: {
            Text("Adds gentle broadcast EQ, speech-gated leveling, and low-rumble filtering after cleanup. Peak protection always stays on.")
        }
        Section {
            Toggle("Cancel speaker echo", isOn: $controller.echoCancellation)
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text("Removes audio playing from your Mac or display speakers so calls hear only your voice. macOS asks once for System Audio Recording permission.")
                if let warning = controller.echoWarning {
                    Text(warning)
                        .foregroundStyle(.orange)
                }
            }
        }
    }

    @ViewBuilder private var model: some View {
        Section {
            Picker("Model", selection: $controller.model) {
                ForEach(controller.models, id: \.self) { Text(modelDisplayName($0)).tag($0) }
            }
            .pickerStyle(.inline)
            .labelsHidden()
        } footer: {
            Text("Runs on this Mac with Core ML. Switching restarts the microphone for a moment.")
        }
    }

    @ViewBuilder private var about: some View {
        Section {
            LabeledContent("Version",
                           value: Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "–")
            LabeledContent("Model", value: modelDisplayName(controller.model))
            LabeledContent("Processing", value: "On-device, no account or cloud")
            LabeledContent("Diagnostics") {
                Button("Show Log in Finder") {
                    let url = AppLog.defaultFileURL
                    if FileManager.default.fileExists(atPath: url.path) {
                        NSWorkspace.shared.activateFileViewerSelecting([url])
                    } else {
                        NSWorkspace.shared.open(AppLog.defaultDirectory)
                    }
                }
            }
            Link("CleanMyMic on GitHub", destination: URL(string: "https://github.com/thisisvaze/cleanmymic")!)
        }
    }
}
