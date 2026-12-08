// Renders the app icon set and the DMG background. Run: swift release/make_art.swift
import AppKit

let ink = NSColor(srgbRed: 0.078, green: 0.078, blue: 0.078, alpha: 1)
let paper = NSColor(srgbRed: 0.961, green: 0.949, blue: 0.922, alpha: 1)
let accent = NSColor(srgbRed: 0.898, green: 0.325, blue: 0.176, alpha: 1)

func png(_ size: NSSize, scale: CGFloat = 1, _ draw: (CGRect) -> Void) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width * scale), pixelsHigh: Int(size.height * scale),
                               bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                               colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = size
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    draw(CGRect(origin: .zero, size: size))
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

func wave(in r: CGRect, amplitude: CGFloat, width: CGFloat, color: NSColor) {
    let p = NSBezierPath()
    let n = 240
    for i in 0...n {
        let f = CGFloat(i) / CGFloat(n)
        let env = sin(.pi * f)
        let y = r.midY + amplitude * pow(env, 1.5) * sin(f * .pi * 2 * 2.5)
        let pt = CGPoint(x: r.minX + f * r.width, y: y)
        i == 0 ? p.move(to: pt) : p.line(to: pt)
    }
    p.lineWidth = width
    p.lineCapStyle = .round
    p.lineJoinStyle = .round
    color.setStroke()
    p.stroke()
}

func icon(_ r: CGRect) {
    let s = r.width
    let inset = s * 0.098  // macOS icon grid: 824/1024 body
    let body = r.insetBy(dx: inset, dy: inset)
    let shadow = NSShadow()
    shadow.shadowColor = NSColor.black.withAlphaComponent(0.3)
    shadow.shadowOffset = NSSize(width: 0, height: -s * 0.01)
    shadow.shadowBlurRadius = s * 0.02
    NSGraphicsContext.saveGraphicsState()
    shadow.set()
    ink.setFill()
    NSBezierPath(roundedRect: body, xRadius: body.width * 0.225, yRadius: body.width * 0.225).fill()
    NSGraphicsContext.restoreGraphicsState()
    let waveRect = body.insetBy(dx: body.width * 0.17, dy: body.height * 0.3)
    wave(in: waveRect, amplitude: body.height * 0.2, width: max(1.2, s * 0.038), color: paper)
    let d = body.width * 0.075
    accent.setFill()
    NSBezierPath(ovalIn: CGRect(x: body.maxX - body.width * 0.2 - d / 2, y: body.maxY - body.height * 0.2 - d / 2, width: d, height: d)).fill()
}

let root = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".")
let iconset = root.appendingPathComponent("mac/Wspr/Assets.xcassets/AppIcon.appiconset")
try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)
var images: [[String: String]] = []
for pt in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let name = "icon_\(pt)x\(pt)\(scale == 2 ? "@2x" : "").png"
        try png(NSSize(width: pt, height: pt), scale: CGFloat(scale), icon).write(to: iconset.appendingPathComponent(name))
        images.append(["idiom": "mac", "size": "\(pt)x\(pt)", "scale": "\(scale)x", "filename": name])
    }
}
let contents: [String: Any] = ["images": images, "info": ["author": "xcode", "version": 1]]
try JSONSerialization.data(withJSONObject: contents, options: [.prettyPrinted, .sortedKeys])
    .write(to: iconset.appendingPathComponent("Contents.json"))
try #"{"info":{"author":"xcode","version":1}}"#.write(to: iconset.deletingLastPathComponent().appendingPathComponent("Contents.json"),
                                                       atomically: true, encoding: .utf8)

// DMG background: 660×400 window, app at (180, 200), Applications at (480, 200).
func background(_ r: CGRect) {
    paper.setFill(); r.fill()
    let title = NSAttributedString(string: "Drag wspr to Applications", attributes: [
        .font: NSFont(name: "New York", size: 22) ?? NSFont.systemFont(ofSize: 22, weight: .regular),
        .foregroundColor: ink])
    title.draw(at: CGPoint(x: r.midX - title.size().width / 2, y: r.height - 70))
    let a = NSBezierPath()
    a.move(to: CGPoint(x: 260, y: 200)); a.line(to: CGPoint(x: 400, y: 200))
    a.move(to: CGPoint(x: 388, y: 210)); a.line(to: CGPoint(x: 400, y: 200)); a.line(to: CGPoint(x: 388, y: 190))
    a.lineWidth = 2; a.lineCapStyle = .round; a.lineJoinStyle = .round
    accent.setStroke(); a.stroke()
}
let bgSize = NSSize(width: 660, height: 400)
try png(bgSize, scale: 1, background).write(to: root.appendingPathComponent("release/dmg_background.png"))
try png(bgSize, scale: 2, background).write(to: root.appendingPathComponent("release/dmg_background@2x.png"))
print("art written")
