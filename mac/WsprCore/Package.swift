// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "WsprCore",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "WsprCore", targets: ["WsprCore"]),
        .library(name: "WsprASR", targets: ["WsprASR"]),
        .executable(name: "wspr-asr-eval", targets: ["wspr-asr-eval"]),
    ],
    dependencies: [
        .package(url: "https://github.com/argmaxinc/WhisperKit.git", exact: "1.1.1"),
    ],
    targets: [
        .target(name: "WsprCore", path: "Sources/WsprCore"),
        .target(name: "WsprASR", dependencies: [
            "WsprCore", .product(name: "WhisperKit", package: "WhisperKit"),
        ], path: "Sources/WsprASR", resources: [.copy("Resources/models.json")]),
        .executableTarget(name: "wspr-asr-eval", dependencies: ["WsprASR"], path: "Sources/wspr-asr-eval"),
        .testTarget(name: "WsprCoreTests", dependencies: ["WsprCore", "WsprASR"], path: "Tests/WsprCoreTests",
                    resources: [.copy("Fixtures")]),
    ]
)
