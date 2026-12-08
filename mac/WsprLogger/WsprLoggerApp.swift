import SwiftUI

@main
struct WsprLoggerApp: App {
    @StateObject private var model = LoggerModel()

    var body: some Scene {
        WindowGroup("wspr logger") {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 900, minHeight: 600)
        }
    }
}
