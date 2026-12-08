// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "WsprCore",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "WsprCore", targets: ["WsprCore"]),
    ],
    targets: [
        .target(name: "WsprCore", path: "Sources/WsprCore"),
        .testTarget(name: "WsprCoreTests", dependencies: ["WsprCore"], path: "Tests/WsprCoreTests"),
    ]
)
